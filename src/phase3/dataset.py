"""Build repeatable, point-in-time candidate training and inference matrices."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import ROLL, feature_names
from src.nba_data import CENTRAL
from src.phase1.features import EASTERN, LEGACY_FINAL_HOUR
from src.phase1.pipeline import regular_history
from src.phase1.storage import atomic_bytes, latest, timestamp
from src.phase2.targets import SPECIALIZED_CLASSIFICATION_THRESHOLDS
from src.preprocess import PROCESSED, STATS, TARGETS

FEATURE_SCHEMA = "performance-1"
WINDOWS = (3, 5, 10, 15, 20, 30)
KEY = ["game_id", "player_id"]
IDENTITY = ["game_id", "player_id", "game_date", "season", "team", "opponent", "home"]
ADVANCED = ("usage_pct", "ts_pct", "started")
COMBINED = {
    "pts_reb": ("pts", "reb"), "pts_ast": ("pts", "ast"), "reb_ast": ("reb", "ast"),
    "pts_reb_ast": ("pts", "reb", "ast"), "stl_blk": ("stl", "blk"),
}
LABELS = (*STATS, *COMBINED, "double_double", "triple_double", "ft_pct")
HIT_TARGETS = TARGETS | SPECIALIZED_CLASSIFICATION_THRESHOLDS
ROLL_STATS = tuple(dict.fromkeys((*ROLL, "fg3m", "stl", "blk", *ADVANCED)))
BASELINE_STATS = (
    "pts", "reb", "ast", "minutes", "fg3m", "stl", "blk", "tov", "fga", "fta",
    "oreb", "dreb", "fg3a", "fgm", "ftm", "ft_pct",
    *COMBINED, "double_double", "triple_double",
)
CONTEXT_FEATURES = ("injury_available", "injury_uncertain", "injury_unavailable", "expected_starter",
                    "teammates_unavailable", "missing_teammate_minutes", "missing_teammate_fga",
                    "missing_teammate_pts", "missing_teammate_ast", "missing_teammate_reb",
                    "missing_teammate_usage", "recent_roster_change")
MATCHUP_FEATURES = ("opponent_points_allowed_10", "opponent_rebounds_allowed_10", "opponent_assists_allowed_10")
WORKLOAD_FEATURES = ("days_rest", "back_to_back", "team_days_rest", "changed_team", "prior_team_minutes_5",
                     "prior_team_games", "workload_minutes_7d", "prior_games_7d")
LOOKBACK_FEATURES = tuple(f"mean_{stat}_{window}" for window in WINDOWS for stat in ROLL_STATS)
PLAYER_FEATURES = (
    "games_prior", *(f"last_{stat}" for stat in BASELINE_STATS), *(f"season_{stat}" for stat in BASELINE_STATS),
    *(f"prev_season_{stat}" for stat in BASELINE_STATS), *(f"ewm_{stat}_10" for stat in BASELINE_STATS),
    *(f"std_{stat}_{window}" for stat in TARGETS for window in WINDOWS),
    *(f"hit_{stat}_{window}" for stat in HIT_TARGETS for window in WINDOWS),
)
FEATURE_COLUMNS = ("home", "opponent", *PLAYER_FEATURES, *LOOKBACK_FEATURES, *MATCHUP_FEATURES,
                   *WORKLOAD_FEATURES, *CONTEXT_FEATURES,
                   *(f"mean_{stat}_10" for stat in BASELINE_STATS if stat not in ROLL_STATS))


@dataclass(frozen=True)
class TrainingDataset:
    frame: pd.DataFrame
    version: str
    features: tuple = FEATURE_COLUMNS
    cutoff: str | None = None
    historical_games: int = 0
    prospective_games: int = 0
    latest_games: int = 0


def _date(values):
    return pd.to_datetime(values.astype("string").str.slice(0, 10), format="%Y-%m-%d", errors="coerce")


def _utc(frame, column):
    return pd.to_datetime(frame.get(column, pd.Series(index=frame.index, dtype="string")),
                          format="mixed", utc=True, errors="coerce")


def _numeric(frame, names):
    return frame.reindex(columns=names).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _labels(history):
    values = _numeric(history, [*STATS, *ADVANCED])
    for name, components in COMBINED.items():
        values[name] = values[list(components)].sum(axis=1, min_count=len(components))
    basic = values[["pts", "reb", "ast", "stl", "blk"]]
    count, missing = basic.ge(10).sum(axis=1), basic.isna().sum(axis=1)
    for name, required in (("double_double", 2), ("triple_double", 3)):
        values[name] = np.where(count.ge(required), 1.0, np.where(count + missing < required, 0.0, np.nan))
    values["fg_pct"] = values.fgm / values.fga.where(values.fga.gt(0))
    values["ft_pct"] = values.ftm / values.fta.where(values.fta.gt(0) & values.ftm.ge(0) & values.ftm.le(values.fta))
    return values


def _normalized(history):
    frame = history.reindex(columns=IDENTITY).copy()
    frame["game_date"] = _date(frame["game_date"])
    frame["player_id"] = pd.to_numeric(frame["player_id"], errors="coerce")
    frame = frame.dropna(subset=IDENTITY[:-1])
    frame["player_id"] = frame.player_id.astype("int64")
    frame["home"] = frame.home.astype("string").str.lower().map({"true": 1., "false": 0., "1": 1., "0": 0.,
                                                                   "1.0": 1., "0.0": 0.})
    for field in ("game_id", "team", "opponent", "season"):
        frame[field] = frame[field].astype("string")
    return frame


def _rolling(values, groups, window, method):
    roll = values.groupby(groups, sort=False).rolling(window, min_periods=2 if method == "std" else 1)
    return getattr(roll, method)().droplevel(0).reindex(values.index)


def _states(history):
    """Reduce each appearance to an after-game state usable only by later dates."""
    identity = _normalized(history)
    if identity.empty:
        return identity
    data = identity.join(_labels(history).loc[identity.index]).sort_values(["player_id", "game_date", "game_id"])
    if data.duplicated(KEY).any():
        raise ValueError("History contains multiple versions of the same player-game")
    data = data.reset_index(drop=True)
    pid = data.player_id
    values = data[list(ROLL_STATS)]
    total = data[list(BASELINE_STATS)]
    base = data[["player_id", "game_date", "team", "season"]].rename(columns={"team": "_previous_team"})
    base["games_prior"] = data.groupby(pid, sort=False).cumcount() + 1
    season_values = total.groupby([pid, data.season], sort=False).expanding().mean().droplevel([0, 1]).reindex(data.index)
    decay = total.groupby(pid, sort=False).ewm(span=10, adjust=False).mean().droplevel(0).reindex(data.index)
    changes = data.team.ne(data.team.shift()).fillna(True) | pid.ne(pid.shift())
    stint = changes.astype('int64').cumsum()
    base["prior_team_minutes_5"] = _rolling(data[["minutes"]], stint, 5, "mean").minutes
    base["prior_team_games"] = data.groupby(stint, sort=False).cumcount() + 1
    base["_minutes_total"] = data.minutes.fillna(0).groupby(pid, sort=False).cumsum()
    hits = pd.DataFrame({field: data[field].ge(line).astype(float).where(data[field].notna())
                         for field, line in HIT_TARGETS.items()})
    pieces = [base, total.add_prefix("last_"), season_values.add_prefix("season_"),
              decay.add_prefix("ewm_").add_suffix("_10")]
    for window in WINDOWS:
        pieces.extend((
            _rolling(values, pid, window, "mean").add_prefix("mean_").add_suffix(f"_{window}"),
            _rolling(values[list(TARGETS)], pid, window, "std").add_prefix("std_").add_suffix(f"_{window}"),
            _rolling(hits, pid, window, "mean").add_prefix("hit_").add_suffix(f"_{window}"),
        ))
    extra = [stat for stat in BASELINE_STATS if stat not in ROLL_STATS]
    pieces.append(_rolling(total[extra], pid, 10, "mean").add_prefix("mean_").add_suffix("_10"))
    return pd.concat(pieces, axis=1)


def _joins(history, queries, states):
    """Join only earlier dates, excluding every result from the query day."""
    if states.empty:
        return queries
    states = states.rename(columns={"game_date": "_previous_date", "season": "_prior_season"})
    result = pd.merge_asof(queries.sort_values("game_date"), states.sort_values("_previous_date"),
                           left_on="game_date", right_on="_previous_date", by="player_id", allow_exact_matches=False)
    result["days_rest"] = (result.game_date - result["_previous_date"]).dt.days.sub(1)
    result["back_to_back"] = result.days_rest.eq(0).astype(float).where(result.days_rest.notna())
    result["changed_team"] = result.team.ne(result["_previous_team"]).astype(float).where(result["_previous_team"].notna())
    result["prior_team_minutes_5"] = result.prior_team_minutes_5.where(result.changed_team.eq(0))
    result["prior_team_games"] = result.prior_team_games.where(result.changed_team.eq(0), 0.)
    old = states[["player_id", "_previous_date", "games_prior", "_minutes_total"]].rename(columns={
        "_previous_date": "_previous_week_date", "games_prior": "_old_games", "_minutes_total": "_old_minutes"
    })
    result["_week_cutoff"] = result.game_date - pd.Timedelta(days=7)
    result = pd.merge_asof(result, old.sort_values("_previous_week_date"),
                           left_on="_week_cutoff", right_on="_previous_week_date", by="player_id",
                           allow_exact_matches=False)
    result["prior_games_7d"] = result.games_prior - result["_old_games"].fillna(0)
    result["workload_minutes_7d"] = result["_minutes_total"] - result["_old_minutes"].fillna(0)
    season_features = [f"season_{stat}" for stat in BASELINE_STATS]
    result.loc[~result.season.eq(result["_prior_season"]).fillna(False), season_features] = np.nan
    prior = states.drop_duplicates(["player_id", "_prior_season"], keep="last")
    prior = prior[["player_id", "_prior_season", *season_features]].rename(columns={
        "_prior_season": "_previous_season_key", **{name: f"prev_{name}" for name in season_features}
    })
    result["_previous_season_key"] = result.season.map(
        lambda value: f"{int(value[:4]) - 1}-{int(value[:4]) % 100:02d}").astype("string")
    result = result.merge(prior, on=["player_id", "_previous_season_key"], how="left", validate="many_to_one")
    identity = _normalized(history)
    league = identity.join(_numeric(history, ["pts", "reb", "ast"]).loc[identity.index])
    conceded = league.groupby(["game_id", "game_date", "opponent"], as_index=False)[["pts", "reb", "ast"]].sum()
    conceded = conceded.groupby(["game_date", "opponent"], as_index=False)[["pts", "reb", "ast"]].mean()
    conceded = conceded.sort_values("game_date").reset_index(drop=True)
    conceded[list(MATCHUP_FEATURES)] = _rolling(conceded[["pts", "reb", "ast"]], conceded.opponent, 10, "mean").to_numpy()
    result = pd.merge_asof(result.sort_values("game_date"), conceded[["game_date", "opponent", *MATCHUP_FEATURES]],
                           on="game_date", by="opponent", allow_exact_matches=False)
    team_dates = identity[["game_date", "team"]].drop_duplicates().sort_values("game_date")
    team_dates["_team_date"] = team_dates.game_date
    result = pd.merge_asof(result, team_dates, on="game_date", by="team", allow_exact_matches=False)
    result["team_days_rest"] = (result.game_date - result["_team_date"]).dt.days.sub(1)
    return result


def prepare_history(history):
    """Retain reusable normalized history and rolling states for a forecast slate."""
    history = history.reset_index(drop=True)
    if "played" in history:
        history = history.loc[history.played.eq(True)].reset_index(drop=True)
    return history, _states(history)


def build_features(history, query=None, *, prepared=None):
    """Build as-of features from actual prior results. Query outcomes are ignored."""
    history, states = prepare_history(history) if prepared is None else prepared
    queries = _normalized(history if query is None else query.reset_index(drop=True))
    ordered = list(dict.fromkeys((*IDENTITY, *FEATURE_COLUMNS)))
    if queries.empty:
        return queries.reindex(columns=ordered)
    if queries.duplicated(KEY).any():
        raise ValueError("Query contains duplicate game/player keys")
    result = _joins(history, queries.assign(_order=np.arange(len(queries))), states)
    selected = result.sort_values("_order").reindex(columns=ordered)
    numeric = [name for name in FEATURE_COLUMNS if name != "opponent"]
    selected = selected.astype(dict.fromkeys(numeric, "float32"))
    return selected.reset_index(drop=True)


def _context_feature(value):
    # Format compatibility across pandas' floating feature columns and saved JSON booleans.
    if value is None:
        return np.nan
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def context_values(player):
    """Convert verified pregame decisions to features while preserving unknowns."""
    evidence = player.get("context_features") or {}
    availability = player.get("availability")
    known = availability in {"confirmed_available", "uncertain", "confirmed_unavailable"}
    unavailable = evidence.get("confirmed_unavailable_teammate_ids")
    lineup = evidence.get("lineup_status")
    return {
        "injury_available": float(availability == "confirmed_available") if known else np.nan,
        "injury_uncertain": float(availability == "uncertain") if known else np.nan,
        "injury_unavailable": float(availability == "confirmed_unavailable") if known else np.nan,
        "expected_starter": evidence.get("expected_starter") if lineup in {"projected", "confirmed"} else np.nan,
        "teammates_unavailable": len(unavailable or []) if unavailable or evidence.get("reported_availability_count") else np.nan,
        "recent_roster_change": evidence.get("recent_roster_change"),
        **{name: evidence.get(name) for name in CONTEXT_FEATURES if name.startswith("missing_teammate_")},
    }


def forecast_features(history, game, side, players, now, *, prepared=None):
    """Generate candidate schema for already vetted roster and history records."""
    tip = timestamp(game.get("tipoff_at") or game.get("tipoff"))
    cutoff = timestamp(now)
    if cutoff >= tip:
        raise ValueError("Model features must be computed before tipoff")
    if side not in {"home", "away"}:
        raise ValueError("Specify a matchup side")
    if not players:
        return pd.DataFrame(columns=IDENTITY)
    other = "home" if side == "away" else "away"
    date = tip.tz_convert(CENTRAL).date()
    query = pd.DataFrame([{
        "game_id": game["game_id"], "player_id": row["player_id"], "game_date": date, "season": game["season"],
        "team": game.get(f"{side}_team") or game[side]["code"],
        "opponent": game.get(f"{other}_team") or game[other]["code"], "home": side == "home",
    } for row in players])
    if prepared is None and not history.empty:
        history = history.loc[_date(history.game_date).lt(pd.Timestamp(date))]
    result = build_features(history, query, prepared=prepared)
    for row in players:
        index = result.player_id.eq(row["player_id"])
        for column, value in context_values(row).items():
            if value is not None:
                result.loc[index, column] = _context_feature(value)
    return result


def _seed(history):
    if "revision" not in history:
        return history.copy()
    return history.loc[history.revision.eq("seed")].copy()


def nonregular_game_ids(view):
    """Recognize competition metadata on the latest schedule revision."""
    try:
        schedule = view.read("games")
    except KeyError:
        return set()  # Standalone box history may not have a schedule table.
    games = latest(schedule, ["game_id"])
    return set(games.game_id) - set(regular_history(games).game_id) if not games.empty else set()


def regular_box_coordinates(view):
    """Select regular-season boxes and matching revisions for existing models."""
    excluded = nonregular_game_ids(view)
    coordinates = tuple(regular_history(view.read(table)) for table in ("players", "box_versions"))
    return tuple(frame.loc[~frame.game_id.isin(excluded)] if excluded and not frame.empty else frame
                 for frame in coordinates)


def published_history(view, cutoff, *, coordinates=None):
    """Resolve complete box revisions observable at the cutoff.

    The immutable academic seed is date-granular and may enter at 6 a.m. Eastern
    the following day. Later archive enrichments keep their true observation dates.
    """
    cutoff = timestamp(cutoff)
    rows, versions = regular_box_coordinates(view) if coordinates is None else coordinates
    if rows.empty:
        return rows
    if versions.empty or "revision" not in rows:
        historical = _seed(rows)
        buffer = (_date(historical.game_date) + pd.Timedelta(days=1, hours=LEGACY_FINAL_HOUR))
        return historical.loc[buffer.dt.tz_localize(EASTERN).dt.tz_convert("UTC").le(cutoff)].copy()
    known = _utc(versions, "retrieved_at")
    proven = latest(versions.loc[versions.revision.eq("seed") | known.le(cutoff)], ["game_id"])
    if proven.empty:
        return rows.iloc[:0]
    chosen = rows.merge(proven[["game_id", "revision"]], on=["game_id", "revision"], how="inner")
    date = _date(chosen.game_date)
    seed_known = (date + pd.Timedelta(days=1, hours=LEGACY_FINAL_HOUR)).dt.tz_localize(EASTERN).dt.tz_convert("UTC")
    published = pd.concat([_utc(chosen, column) for column in ("retrieved_at", "published_at", "completed_at", "observed_at")],
                          axis=1).max(axis=1)
    visible = (chosen.revision.eq("seed") & seed_known.le(cutoff)) | (chosen.revision.ne("seed") & published.le(cutoff))
    return chosen.loc[visible & date.lt(pd.Timestamp(cutoff.tz_convert(CENTRAL).date()))].copy()


def _forward_labels(frame, labels, kind):
    stats = _labels(labels).reindex(columns=LABELS).copy()
    stats = labels[KEY].reset_index(drop=True).join(stats.reset_index(drop=True).add_prefix("actual_"))
    stats["data_kind"] = kind
    return frame.merge(stats, on=KEY, how="inner", validate="one_to_one")


def _captured(prospective, cutoff):
    if prospective is None:
        return {}
    frame = pd.read_parquet(prospective) if isinstance(prospective, (str, Path)) else pd.DataFrame(prospective)
    if frame.empty:
        return {}
    if "environment" in frame and frame.environment.nunique() > 1:
        raise ValueError("Simulation and production labels cannot be combined")
    evaluated, saved = _utc(frame, "evaluated_at"), _utc(frame, "cutoff_at")
    mask = evaluated.le(cutoff) & saved.lt(evaluated)
    if "scheduled_tipoff_at" in frame:
        mask &= saved.lt(_utc(frame, "scheduled_tipoff_at"))
    frame = (frame.assign(_as_of=saved, _evaluated=evaluated).loc[mask]
             .sort_values(["_as_of", "_evaluated"]).drop_duplicates(KEY, keep="last"))
    return {(row["game_id"], int(row["player_id"])): row for row in frame.to_dict("records")}


def _decode(value):
    return json.loads(value) if isinstance(value, str) else value if isinstance(value, dict) else {}


def _current_rows(view, players, versions, known, seed, captures, cutoff, recent_days, feature_cache):
    days = _date(known.game_date)
    latest_start = pd.Timestamp(cutoff.tz_convert(CENTRAL).date())
    seeds = set(seed.game_id) if not seed.empty else set()
    captured_games = {ident[0] for ident in captures}
    eligible = ~known.game_id.isin(seeds)
    if recent_days is not None:
        eligible &= days.ge(latest_start - pd.Timedelta(days=recent_days))
    current = known.loc[eligible | known.game_id.isin(captured_games)]
    schedule = view.read("games")
    if not schedule.empty:
        finals = latest(schedule.loc[_utc(schedule, "retrieved_at").le(cutoff)], ["game_id"])
        finals = finals.loc[finals.status.eq("final")]
        current = current.loc[current.game_id.isin(finals.game_id)]
        tipoffs = dict(zip(finals.game_id, _utc(finals, "tipoff_at"), strict=True))
    else:
        tipoffs = {}
    queries_by_time = {}
    for gid, match in current.groupby("game_id", sort=False):
        tip = tipoffs.get(gid)
        date = _date(match.game_date).iloc[0]
        morning = (date + pd.Timedelta(hours=LEGACY_FINAL_HOUR)).tz_localize(EASTERN).tz_convert("UTC")
        for row in match.to_dict("records"):
            capture = captures.get((gid, int(row["player_id"])))
            if capture and (pd.isna(tip) or capture["_as_of"] >= tip):
                capture = None
            as_of = capture["_as_of"] if capture else morning
            if as_of < cutoff:
                queries_by_time.setdefault(as_of, []).append(row | {"_capture": capture})
    pieces = []
    for as_of, requested in queries_by_time.items():
        labels = pd.DataFrame([{key: value for key, value in row.items() if key != "_capture"} for row in requested])
        captured_players = {(row["game_id"], int(row["player_id"])) for row in requested if row["_capture"]}
        cached = None
        if feature_cache is not None:
            # Complete revisions and the prediction-time inputs are immutable once observed.
            # Revisions that arrived later change labels without rewriting the original features.
            version_times = _utc(versions, "retrieved_at")
            coordinates = (versions.loc[versions.revision.eq("seed") | version_times.le(as_of), ["game_id", "revision"]]
                           if not versions.empty else players[KEY])
            signature = pd.util.hash_pandas_object(coordinates, index=False).to_numpy().tobytes()
            questions = [{name: row.get(name) for name in IDENTITY} | {
                "context": {name: row["_capture"].get(name) for name in
                            ("availability", "context_features", "feature_schema", "features")}
                if row["_capture"] else None,
            } for row in requested]
            key = sha256(signature + json.dumps([FEATURE_SCHEMA, FEATURE_COLUMNS, as_of.isoformat(), questions],
                                                 sort_keys=True, default=str).encode()).hexdigest()
            cached = Path(feature_cache) / f"{key}.parquet"
        if cached is not None and cached.is_file():
            features = pd.read_parquet(cached)
        else:
            history = published_history(view, as_of, coordinates=(players, versions))
            features = build_features(history, labels)
            for row in requested:
                capture = row["_capture"]
                if not capture:
                    continue
                mask = features.game_id.eq(row["game_id"]) & features.player_id.eq(row["player_id"])
                if capture.get("feature_schema") == FEATURE_SCHEMA:
                    for column, value in _decode(capture.get("features")).items():
                        if column in FEATURE_COLUMNS:
                            features.loc[mask, column] = value if column == "opponent" else _context_feature(value)
                observed_context = capture | {"context_features": _decode(capture.get("context_features"))}
                for column, value in context_values(observed_context).items():
                    if value is not None:
                        features.loc[mask, column] = _context_feature(value)
            if cached is not None:
                atomic_bytes(cached, features.to_parquet(index=False))
        labeled = _forward_labels(features, labels, "reconstructed")
        labeled["data_kind"] = ["prospective" if (row.game_id, row.player_id) in captured_players else "reconstructed"
                                for row in labeled.itertuples()]
        pieces.append(labeled)
    return pieces


def build_dataset(view, cutoff, *, prospective=None, include_historical=True, historical_paths=None,
                  recent_days=None, feature_cache=None, include_operational=True):
    """Merge verified postgame labels with reconstructed or captured pregame rows."""
    cutoff = timestamp(cutoff)
    players, versions = regular_box_coordinates(view) if include_operational else (pd.DataFrame(), pd.DataFrame())
    if players.empty:
        path = Path(historical_paths or PROCESSED)
        players = regular_history(pd.read_parquet(path)) if path.is_file() else pd.DataFrame()
    if players.empty:
        return TrainingDataset(pd.DataFrame(), sha256(b"empty").hexdigest(), cutoff=cutoff.isoformat())
    known = published_history(view, cutoff, coordinates=(players, versions))
    seed = _seed(players)
    if "played" in players:
        seed = seed.loc[seed.played.eq(True)]
        known = known.loc[known.played.eq(True)]
    date = pd.Timestamp(cutoff.tz_convert(CENTRAL).date())
    seed = seed.loc[_date(seed.game_date).lt(date)].reset_index(drop=True)
    pieces = [_forward_labels(build_features(seed), seed, "historical")] if include_historical and not seed.empty else []
    if include_operational and not known.empty:
        pieces.extend(_current_rows(view, players, versions, known, seed, _captured(prospective, cutoff),
                                   cutoff, recent_days, feature_cache))
    if not pieces:
        return TrainingDataset(pd.DataFrame(), sha256(b"empty").hexdigest(), cutoff=cutoff.isoformat())
    frame = pd.concat(pieces, ignore_index=True).drop_duplicates(KEY, keep="last")
    frame = frame.sort_values(["game_date", *KEY]).reset_index(drop=True)
    digest = sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()
    counts = frame.groupby("data_kind").game_id.nunique()
    return TrainingDataset(frame, digest, cutoff=cutoff.isoformat(), historical_games=int(counts.get("historical", 0)),
                           prospective_games=int(counts.get("prospective", 0)), latest_games=int(frame.game_id.nunique()))


def select_features(group="combined", lookbacks=(5, 10, 20), *, target=None, include_context=False):
    """Select named ablation groups from the predeclared feature registry."""
    if group == "academic":
        if target not in TARGETS:
            return ("home", "opponent", f"last_{target}", f"season_{target}", f"ewm_{target}_10")
        window = next((item for item in lookbacks if item in {3, 5, 10}), 10)
        return tuple(feature_names(target, window, "context"))
    if group not in {"player", "matchup", "workload", "advanced", "projected_minutes", "injury",
                     "teammate", "lineup", "combined"}:
        raise ValueError(f"Unknown feature group {group!r}")
    advanced = set(ADVANCED)
    selected = [name for name in PLAYER_FEATURES if not name.startswith(("std_", "hit_"))
                or int(name.rsplit("_", 1)[-1]) in lookbacks]
    columns = ["home", "opponent", *selected]
    columns.extend(f"mean_{stat}_{window}" for window in lookbacks for stat in ROLL_STATS
                   if stat not in advanced or group in {"advanced", "combined"})
    if group in {"matchup", "combined", "projected_minutes"}:
        columns.extend(MATCHUP_FEATURES)
    if group in {"workload", "combined", "projected_minutes"}:
        columns.extend(WORKLOAD_FEATURES)
    if group in {"injury", "teammate", "lineup"} or (group == "combined" and include_context):
        additions = {
            "injury": [name for name in CONTEXT_FEATURES if name.startswith("injury_")],
            "teammate": [name for name in CONTEXT_FEATURES if "teammate" in name or name == "recent_roster_change"],
            "lineup": ["expected_starter"],
            "combined": CONTEXT_FEATURES,
        }
        columns.extend(additions[group])
    if group == "projected_minutes":
        columns.append("projected_minutes")
    return tuple(dict.fromkeys(columns))
