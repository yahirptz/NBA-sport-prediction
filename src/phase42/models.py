"""Point-in-time team score models and coherent research forecasts."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.phase1.features import EASTERN, LEGACY_FINAL_HOUR
from src.phase1.pipeline import regular_history
from src.phase1.storage import atomic_bytes, timestamp
from src.phase2.targets import OPERATORS
from src.phase3.distribution import _stamp_series

SCORE_COLUMNS = ("pts", "fga", "fgm", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf")
BASIC_FEATURES = ("home_points_for", "away_points_for", "home_points_against", "away_points_against", "neutral_site")
TEAM_FEATURES = (*BASIC_FEATURES, "home_pace", "away_pace", "home_offense", "away_offense", "home_defense", "away_defense",
                 "home_rest", "away_rest", "home_net", "away_net", "home_efg", "away_efg", "home_fta_rate", "away_fta_rate")
TEAM_RECIPE = "team-joint-ridge-v1"
TEAM_STATUS = "experimental"
HOME = 0
AWAY = 1


def _date_key(value):
    return pd.Timestamp(value).date()


def _game_day(game, cutoff):
    day = _date_key(game["game_date"]) if game.get("game_date") else cutoff.tz_convert(EASTERN).date()
    return day


def _side_key(row, side):
    value = row.get(f"{side}_team_id")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) and not str(value).isdigit():
        raise ValueError("The game requires verified positive team IDs")
    value = int(value)
    if value <= 0:
        raise ValueError("The game requires verified positive team IDs")
    return value


def team_history(view, cutoff):
    """Read paired verified team rows and preserve the first observable result per game.

    Original season seed revisions become usable the following morning. Later
    revisions keep real publication/retrieval clocks. Target values are sourced
    from the first valid revision, which avoids backfilling corrected scores into
    training features that precede the publication of those corrections.
    """
    cutoff = timestamp(cutoff)
    teams, versions = regular_history(view.read("teams")), view.read("box_versions")
    if teams.empty or versions.empty:
        return pd.DataFrame()
    identity = ["game_id", "revision"]
    fields = [*identity, "game_date", "team_id", "opponent_id", "home", "neutral_site", *SCORE_COLUMNS]
    teams = teams.reindex(columns=[*fields, "retrieved_at", "observed_at", "published_at", "completed_at"])
    records = teams[fields].copy()
    clocks = [name for name in ("retrieved_at", "observed_at", "published_at", "completed_at") if name in teams]
    parsed = pd.DataFrame({name: _stamp_series(teams[name]) for name in clocks})
    bad_clock = teams[clocks].notna() & parsed.isna()
    records["available_at"] = parsed.max(axis=1)
    records["row_clock_invalid"] = bad_clock.any(axis=1)
    records["game_date"] = pd.to_datetime(records.game_date.astype("string").str[:10], format="%Y-%m-%d", errors="coerce")
    proven = versions[identity].copy()
    # A repeated box revision may have several observations. Its first
    # recorded receipt is sufficient evidence the identical revision existed.
    proven["version_clock"] = _stamp_series(versions.retrieved_at)
    proven = proven.sort_values("version_clock", kind="stable").drop_duplicates(identity, keep="first")
    records = records.merge(proven, on=identity, how="inner", validate="many_to_one")
    seeded = records.revision.eq("seed")
    seed_clock = (records.game_date + pd.Timedelta(days=1, hours=LEGACY_FINAL_HOUR)).dt.tz_localize(EASTERN).dt.tz_convert("UTC")
    records["available_at"] = records[["available_at", "version_clock"]].max(axis=1).where(~seeded, seed_clock)
    eligible = records.available_at.le(cutoff) & (seeded | (records.version_clock.notna() & ~records.row_clock_invalid))
    records = records.loc[eligible & records.game_id.notna() & records.game_date.notna()].copy()
    records["side"] = records.home.astype("string").str.casefold().map({"true": "home", "false": "away", "1": "home", "0": "away",
                                                                          "1.0": "home", "0.0": "away"})
    numeric = ["team_id", "opponent_id", *SCORE_COLUMNS]
    records[numeric] = records[numeric].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = (records.team_id.gt(0) & records.team_id.mod(1).eq(0) & records.opponent_id.gt(0) & records.opponent_id.mod(1).eq(0)
             & records.team_id.ne(records.opponent_id) & records.pts.gt(0) & records.pts.mod(1).eq(0) & records.side.notna())
    invalid = records.loc[~valid, identity].drop_duplicates()
    records = records.loc[valid].merge(invalid.assign(invalid_pair=True), on=identity, how="left")
    records = records.loc[records.invalid_pair.isna() & ~records.duplicated([*identity, "side"], keep=False)]
    common = [*identity, "game_date"]
    available_fields = ["team_id", "opponent_id", "neutral_site", "available_at", *SCORE_COLUMNS]
    sides = []
    for side in ("home", "away"):
        frame = records.loc[records.side.eq(side), [*common, *available_fields]]
        sides.append(frame.rename(columns={name: f"{side}_{name}" for name in available_fields}))
    pairs = sides[HOME].merge(sides[AWAY], on=common, how="inner", validate="one_to_one")
    good = (pairs.home_team_id.eq(pairs.away_opponent_id) & pairs.away_team_id.eq(pairs.home_opponent_id)
            & pairs.home_pts.ne(pairs.away_pts))
    pairs = pairs.loc[good].copy()
    if pairs.empty:
        return pairs
    pairs["available_at"] = pairs[["home_available_at", "away_available_at"]].max(axis=1)
    pairs["neutral_site"] = pairs.home_neutral_site.eq(True) | pairs.away_neutral_site.eq(True)
    return pairs.sort_values(["available_at", "game_id", "revision"], kind="stable").drop_duplicates("game_id", keep="first").reset_index(drop=True)


def _box_rates(rows):
    """Estimate possessions and per-100 ratings from the observed box counts."""
    result = rows.copy()
    for side in ("home", "away"):
        shot, free_throws, offensive, turnover = (rows[f"{side}_{name}"] for name in ("fga", "fta", "oreb", "tov"))
        result[f"{side}_poss"] = (shot + .44 * free_throws - offensive + turnover).where(
            shot.gt(0) & free_throws.ge(0) & offensive.ge(0) & turnover.ge(0))
        result[f"{side}_efg"] = ((rows[f"{side}_fgm"] + .5 * rows[f"{side}_fg3m"]) / shot).where(shot.gt(0))
        result[f"{side}_fta_rate"] = (free_throws / shot).where(shot.gt(0))
    pace = (result.home_poss + result.away_poss) / 2
    result["pace"] = pace.where(pace.between(50, 175))
    return result


def _observations(history):
    data = _box_rates(history)
    observations = []
    for side, other in (("home", "away"), ("away", "home")):
        team = data[["game_id", "game_date", "available_at", "pace"]].copy()
        team["team_id"] = data[f"{side}_team_id"].astype("int64")
        team["points_for"], team["points_against"] = data[f"{side}_pts"], data[f"{other}_pts"]
        team["offense"], team["defense"] = 100 * team.points_for / data.pace, 100 * team.points_against / data.pace
        team["net"] = team.offense - team.defense
        team["efg"], team["fta_rate"] = data[f"{side}_efg"], data[f"{side}_fta_rate"]
        observations.append(team)
    return pd.concat(observations, ignore_index=True).sort_values(["game_date", "game_id", "team_id"], kind="stable")


OBSERVATION_FIELDS = ("points_for", "points_against", "pace", "offense", "defense", "net", "efg", "fta_rate")


def _recent_features(observations, team_id, day, cutoff, recent=15):
    observed = observations[team_id] if team_id in observations else None
    if observed is None:
        return {}, 0
    days, available, values = observed
    stop = int(np.searchsorted(days, np.datetime64(day), side="left"))
    known = np.flatnonzero(available[:stop] <= cutoff.value)[-recent:]
    if not len(known):
        return {}, 0
    window = values[known]
    counts = np.isfinite(window).sum(axis=0)
    totals = np.nansum(window, axis=0)
    weight = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
    summary = dict(zip(OBSERVATION_FIELDS, weight, strict=True))
    summary["rest"] = float(np.clip((np.datetime64(day) - days[known[-1]]).astype(int) - 1, 0, 8))
    return summary, len(known)


def _build_context(observations):
    return {team: (frame.game_date.to_numpy(dtype="datetime64[D]"), pd.DatetimeIndex(frame.available_at).as_unit("ns").asi8,
                   frame.loc[:, OBSERVATION_FIELDS].to_numpy(dtype=float)) for team, frame in observations.groupby("team_id", sort=False)}


def _game_features(context, game, cutoff):
    home, away = (_side_key(game, side) for side in ("home", "away"))
    if home == away:
        raise ValueError("The home and away team IDs must differ")
    day = _game_day(game, cutoff)
    design = {"neutral_site": float(game.get("neutral_site") is True)}
    home_values, home_n = _recent_features(context, home, day, cutoff)
    away_values, away_n = _recent_features(context, away, day, cutoff)
    for side, values in (("home", home_values), ("away", away_values)):
        design.update({f"{side}_{name}": value for name, value in values.items()})
    return design, min(home_n, away_n)


def team_design(history, *, minimum_games=5):
    """Create as-of rows, excluding same-day and unobserved publications.

    Training and historical evaluation timestamp each fixture at 8 a.m. Eastern,
    when earlier dated seed results are conservatively deemed observable.
    Future actual score, postgame pace and same-day clocks never become inputs.
    """
    if history.empty:
        return pd.DataFrame()
    observations = _build_context(_observations(history))
    formatted = []
    scores = history[["game_id", "game_date", "home_team_id", "away_team_id", "neutral_site", "home_pts", "away_pts", "available_at"]]
    for game in scores.sort_values(["game_date", "game_id"], kind="stable").to_dict("records"):
        cutoff = (pd.Timestamp(game["game_date"]) + pd.Timedelta(hours=8)).tz_localize(EASTERN).tz_convert("UTC")
        design, observations_n = _game_features(observations, game, cutoff)
        if observations_n >= minimum_games:
            formatted.append(game | design | {"feature_cutoff": cutoff, "minimum_team_games": observations_n})
    return pd.DataFrame.from_records(formatted)


def _samples(mean, residuals, samples, seed):
    if type(samples) is not int or not 1 <= samples <= 100_000:
        raise ValueError("The score simulation needs from 1 through 100,000 draws")
    random = np.random.default_rng(seed)
    result = np.maximum(0, np.rint(mean + residuals[random.integers(len(residuals), size=samples)])).astype("int16")
    tied = np.flatnonzero(result[:, HOME] == result[:, AWAY])
    result[tied, random.integers(2, size=len(tied))] += 1
    return result


@dataclass(frozen=True)
class TeamForecast:
    """Persist the actual projections and the paired historical residual vectors."""

    game_id: str
    team_ids: tuple
    cutoff_at: str
    version: str
    training_through: str
    mean_scores: tuple
    residuals: np.ndarray
    features: dict
    support: int
    validation_status: str = TEAM_STATUS

    def __post_init__(self):
        delta = np.array(self.residuals, dtype=float, copy=True)
        mean = np.asarray(self.mean_scores, dtype=float)
        if (mean.shape != (2,) or not np.isfinite(mean).all() or delta.ndim != 2 or delta.shape[1] != 2 or
                not len(delta) or not np.isfinite(delta).all() or len(self.team_ids) != 2 or
                self.team_ids[0] == self.team_ids[1]):
            raise ValueError("Unsupported score density for this matchup")
        delta.setflags(write=False)
        object.__setattr__(self, "residuals", delta)

    def simulate(self, samples=10_000, seed=42):
        return _samples(np.asarray(self.mean_scores), self.residuals, samples, seed)

    def summary(self, *, samples=10_000, seed=42):
        score = self.simulate(samples, seed)
        home, away = score[:, HOME], score[:, AWAY]
        outcomes = {"home_score": home, "away_score": away, "margin": home - away, "total": home + away}
        home_win = float(np.mean(home > away))
        projections = {}
        for name, data in outcomes.items():
            lower, upper = np.quantile(data, [.10, .90])
            projections[name] = {"mean": float(data.mean()), "lower": float(lower), "upper": float(upper), "coverage_target": .8}
        return {"home_win": home_win, "away_win": 1 - home_win, "projections": projections,
                **{name: projection["mean"] for name, projection in projections.items()},
                "home_team_id": self.team_ids[HOME], "away_team_id": self.team_ids[AWAY], "version": self.version,
                "cutoff_at": self.cutoff_at, "training_through": self.training_through, "samples": samples,
                "validation_status": self.validation_status, "support_games": self.support, "residual_support": len(self.residuals)}

    def snapshot(self):
        return {"game_id": self.game_id, "team_ids": list(self.team_ids), "cutoff_at": self.cutoff_at,
                "version": self.version, "training_through": self.training_through, "mean_scores": list(self.mean_scores),
                "residuals": self.residuals.tolist(), "features": self.features, "support": self.support,
                "validation_status": self.validation_status}

    @classmethod
    def from_snapshot(cls, record):
        return cls(**(record | {"team_ids": tuple(record["team_ids"]), "mean_scores": tuple(record["mean_scores"])}))


def team_threshold(scores, condition, line=0, *, team="home", operator=">"):
    """Score a side, signed spread, combined total or team total on shared scores."""
    values = np.asarray(scores)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("Expected aligned home and away scores")
    if (team not in {"home", "away"} or operator not in OPERATORS or isinstance(line, bool) or not isfinite(line)
            or condition not in {"moneyline", "spread", "total", "team_total"}
            or condition in {"total", "team_total"} and line < 0):
        raise ValueError("Invalid team threshold")
    side, other = (HOME, AWAY) if team == "home" else (AWAY, HOME)
    if condition == "moneyline":
        wins, pushes = values[:, side] > values[:, other], np.zeros(len(values), dtype=bool)
    elif condition == "spread":
        margin = values[:, side] - values[:, other] + line
        wins, pushes = margin > 0, margin == 0
    else:
        points = values.sum(axis=1) if condition == "total" else values[:, side]
        wins = OPERATORS[operator](points, line)
        pushes = points == line if operator in {">", "<"} else np.zeros(len(values), dtype=bool)
    win, push = float(wins.mean()), float(pushes.mean())
    return {"win": win, "loss": float((~(wins | pushes)).mean()), "push": push}


def _matrix(frame, columns, fill):
    return frame.reindex(columns=columns).astype(float).replace([np.inf, -np.inf], np.nan).fillna(fill)


def _fit_density(design, train_end, columns):
    train = design.loc[design.game_date.lt(train_end)]
    calib = design.loc[design.game_date.ge(train_end)]
    if len(train) < 20 or len(calib) < 10:
        raise ValueError("Insufficient earlier observed team games for score training and residual validation")
    fill = train.reindex(columns=columns).median().fillna(0)
    X_fit, X_calib = (_matrix(frame, columns, fill) for frame in (train, calib))
    y_fit, y_calib = (frame[["home_pts", "away_pts"]].to_numpy(dtype=float) for frame in (train, calib))
    model = make_pipeline(StandardScaler(), Ridge(alpha=30))
    with threadpool_limits(limits=2):
        model.fit(X_fit, y_fit)
        residuals = y_calib - model.predict(X_calib)
    return model, fill, residuals, train.game_date.max().date().isoformat()


class TeamScoreModel:
    """Fit team-only point forecasts and draw both scores from one density."""

    def __init__(self, model, fill, residuals, columns, training_through, context, cutoff, version):
        self.model, self.fill, self.residuals, self.columns = model, fill, residuals, columns
        self.training_through, self.context, self.cutoff, self.version = training_through, context, cutoff, version

    @classmethod
    def fit(cls, history, *, cutoff, features=TEAM_FEATURES, design=None):
        cutoff = timestamp(cutoff)
        if history.empty:
            raise ValueError("No verified complete team box scores at this cutoff")
        eligible = history.loc[history.available_at.le(cutoff) & history.game_date.lt(pd.Timestamp(cutoff.tz_convert(EASTERN).date()))]
        if eligible.empty:
            raise ValueError("No verified complete team box scores at this cutoff")
        if design is None:
            design = team_design(eligible)
        else:
            design = design.loc[design.feature_cutoff.le(cutoff) & design.game_id.isin(eligible.game_id)]
        if len(design) < 40:
            raise ValueError("At least 40 usable earlier team fixtures are required")
        dates = sorted(design.game_date.unique())
        train_end = dates[max(1, int(len(dates) * .8))]
        model, fill, residuals, training_through = _fit_density(design, train_end, features)
        version = sha256(pd.util.hash_pandas_object(design.reindex(columns=[*features, "home_pts", "away_pts"]), index=False)
                         .to_numpy().tobytes()).hexdigest()[:12]
        return cls(model, fill, residuals[-1200:], features, training_through, _build_context(_observations(eligible)), cutoff,
                   f"{TEAM_RECIPE}-{version}")

    def predict(self, game, *, cutoff):
        cutoff = timestamp(cutoff)
        # A fitted model may only serve later queries. This prevents using an
        # artifact trained on newer labels to replay an earlier saved forecast.
        if cutoff < self.cutoff or game.get("tipoff_at") and cutoff >= timestamp(game["tipoff_at"]):
            raise ValueError("The score model is unavailable for this pregame cutoff")
        design, support = _game_features(self.context, game, cutoff)
        if support < 5:
            raise ValueError("Both teams need five verified recent score observations")
        matrix = _matrix(pd.DataFrame([design]), self.columns, self.fill)
        point = self.model.predict(matrix)[0]
        finite = {name: float(value) if isfinite(value) else None for name, value in design.items()}
        return TeamForecast(str(game["game_id"]), tuple(_side_key(game, side) for side in ("home", "away")), cutoff.isoformat(),
                            self.version, self.training_through, tuple(map(float, point)), self.residuals,
                            finite, support)


def train_team_candidate(view, cutoff, directory):
    """Persist a local nightly score candidate without changing deployment pointers."""
    cutoff = timestamp(cutoff)
    history = team_history(view, cutoff)
    model = TeamScoreModel.fit(history, cutoff=cutoff)
    directory = Path(directory)
    artifact = directory / f"{model.version}.joblib"
    manifest = directory / f"{model.version}.json"
    if not artifact.is_file():
        contents = BytesIO()
        joblib.dump(model, contents, compress=3)
        atomic_bytes(artifact, contents.getvalue())
    report = {"status": "fit", "validation_status": TEAM_STATUS, "version": model.version,
              "trained_through": model.training_through, "observed_through": cutoff.isoformat(), "history_games": len(history),
              "residual_support": len(model.residuals), "artifact": str(artifact), "features": list(model.columns),
              "approval": "A prospective team-model comparison is required before deployment"}
    if not manifest.is_file():
        atomic_bytes(manifest, json.dumps(report, allow_nan=False, sort_keys=True, indent=2).encode())
    return report
