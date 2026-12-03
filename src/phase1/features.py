"""Point-in-time features for local NBA histories. The academic model schema is unchanged."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import asin, cos, radians, sin, sqrt
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from src.preprocess import STATS


FEATURE_VERSION = "1"
EASTERN = ZoneInfo("America/New_York")
LEGACY_FINAL_HOUR = 6
WINDOWS = (3, 5, 10, 15, 20)
DEFAULT_THRESHOLDS = {
    "pts": (5, 10, 15, 20, 25, 30, 35, 40),
    "reb": (2, 4, 5, 6, 8, 10, 12),
    "ast": (2, 3, 4, 5, 6, 8, 10),
    "fg3m": (1, 2, 3, 4, 5),
}
ADVANCED = ("usage_pct", "off_rating", "def_rating", "net_rating", "ast_pct", "reb_pct",
            "tov_pct", "pace", "possessions")
SHOOTING = ("fg_pct", "fg3_pct", "ft_pct", "efg_pct", "ts_pct")
COMBINED = {
    "pts_reb": ("pts", "reb"),
    "pts_ast": ("pts", "ast"),
    "reb_ast": ("reb", "ast"),
    "pts_reb_ast": ("pts", "reb", "ast"),
}
PLAYER_METRICS = (*STATS, *SHOOTING, *ADVANCED, *COMBINED, "offensive_involvement", "double_double", "triple_double")
SPLIT_METRICS = ("pts", "reb", "ast", "fg3m", "minutes", "fga", "usage_pct", *COMBINED)
TEAM_COUNT_METRICS = ("pts", "reb", "ast", "fg3m", "stl", "blk", "oreb", "dreb", "tov")
TEAM_ALLOWED = {
    "pts": "points_allowed", "reb": "rebounds_allowed", "ast": "assists_allowed",
    "fg3m": "three_pointers_allowed", "oreb": "offensive_rebounds_allowed", "tov": "turnovers_forced",
}
TEAM_METRICS = ("off_rating", "def_rating", "net_rating", "pace", "stl", "blk", "dreb", "win", "point_margin")
TEAM_SHOOTING_ALLOWED = {
    "field_goal_pct_allowed": ("__fgm_allowed", "__fga_allowed"),
    "three_point_pct_allowed": ("three_pointers_allowed", "__fg3a_allowed"),
}
IMPACT_METRICS = ("minutes", "pts", "reb", "ast", "fga", "usage_pct", "offensive_involvement")
CHRONOLOGY_COLUMNS = ("game_id", "season", "game_date", "completed_at", "published_at", "observed_at",
                      "retrieved_at", "team_id", "opponent_id", "home", "tipoff_at", "deleted", "status", "neutral_site")
INJURY_CATEGORIES = {"confirmed_available", "confirmed_unavailable", "uncertain", "missing"}
QUERY_COLUMNS = ("game_id", "game_date", "season", "tipoff_at", "cutoff_at", "player_id", "team_id",
                 "opponent_id", "home")


def _frame(records) -> pd.DataFrame:
    return pd.DataFrame(records).copy()


def _required(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Keep unreported fields null and ensure empty histories still expose their schema."""
    return frame.reindex(columns=list(dict.fromkeys([*frame.columns, *columns])))


def _utc(values: pd.Series) -> pd.Series:
    """Reject ambiguous naive timestamps instead of guessing an offset."""
    explicit_zone = values.astype("string").str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    return pd.to_datetime(values.where(explicit_zone), utc=True, errors="coerce", format="mixed")


def _day(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values.astype("string").str.slice(0, 10), format="%Y-%m-%d", errors="coerce")


def _known_time(frame: pd.DataFrame, time_columns: Sequence[str]) -> tuple[pd.Series, pd.Series]:
    frame = _required(frame, time_columns)
    parsed = pd.DataFrame({column: _utc(frame[column]) for column in time_columns}, index=frame.index)
    invalid = (frame[list(time_columns)].notna() & parsed.isna()).any(axis=1)
    return parsed.max(axis=1).where(~invalid), invalid


def _counts(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    columns = list(dict.fromkeys(columns))
    frame = _required(frame, columns)
    frame[columns] = frame[columns].apply(pd.to_numeric, errors="coerce")
    return frame


def _shooting(frame: pd.DataFrame) -> None:
    fga, fg3a, fta = (frame[stat].where(frame[stat].gt(0)) for stat in ("fga", "fg3a", "fta"))
    shooting_attempts = frame["fga"] + 0.44 * frame["fta"]
    denominator = 2 * shooting_attempts.where(shooting_attempts.gt(0))
    computed = {
        "fg_pct": (frame["fgm"].div(fga), fga),
        "fg3_pct": (frame["fg3m"].div(fg3a), fg3a),
        "ft_pct": (frame["ftm"].div(fta), fta),
        "efg_pct": ((frame["fgm"] + 0.5 * frame["fg3m"]).div(fga), fga),
        "ts_pct": (frame["pts"].div(denominator), denominator),
    }
    for column, (ratio, attempts) in computed.items():
        frame[column] = frame[column].combine_first(ratio).where(attempts.notna())


def derive_player_statistics(records) -> pd.DataFrame:
    """Calculate box-score ratios and joint outcomes on intact player-game rows."""
    frame = _counts(_frame(records), (*STATS, *ADVANCED, *SHOOTING))
    _shooting(frame)
    for name, columns in COMBINED.items():
        frame[name] = frame[list(columns)].sum(axis=1, min_count=len(columns))
    categories = frame[["pts", "reb", "ast", "stl", "blk"]]
    hits = categories.ge(10).sum(axis=1)
    possible_hits = hits + categories.isna().sum(axis=1)
    for name, required in [("double_double", 2), ("triple_double", 3)]:
        frame[name] = hits.ge(required).astype(float).where(hits.ge(required) | possible_hits.lt(required))
    frame["offensive_involvement"] = frame["fga"] + 0.44 * frame["fta"] + frame["tov"]
    return frame


def _history(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    frame = _required(frame, (*CHRONOLOGY_COLUMNS, key))
    frame["game_id"] = frame["game_id"].astype("string")
    frame[key] = pd.to_numeric(frame[key], errors="coerce")
    frame["opponent_id"] = pd.to_numeric(frame["opponent_id"], errors="coerce")
    frame["__day"] = _day(frame["game_date"])
    frame["__season_start"] = pd.to_numeric(frame["season"].astype("string").str.slice(0, 4), errors="coerce")
    frame["__tipoff"] = _utc(frame["tipoff_at"])
    known, invalid = _known_time(frame, ("completed_at", "published_at", "observed_at"))
    frame["__known_at"] = known
    frame["__precise_completion"] = _utc(frame["completed_at"])
    # An overnight buffer covers late West Coast tips when only the game date is known.
    next_morning = (frame["__day"] + pd.Timedelta(days=1, hours=LEGACY_FINAL_HOUR))
    next_morning = next_morning.dt.tz_localize(EASTERN).dt.tz_convert("UTC")
    known_final = frame["__precise_completion"].notna() | _utc(frame["observed_at"]).notna()
    frame["__available_at"] = known.where(known_final, pd.concat([known, next_morning], axis=1).max(axis=1))
    invalid_tipoff = frame["tipoff_at"].notna() & frame["__tipoff"].isna()
    inconsistent_date = (frame["__tipoff"].notna()
                         & frame["__tipoff"].dt.tz_convert(EASTERN).dt.tz_localize(None).dt.normalize().ne(frame["__day"]))
    bad_final = frame["__known_at"].lt(frame["__tipoff"]) | frame["__precise_completion"].lt(frame["__tipoff"])
    final = frame["status"].isna() | frame["status"].eq("final")
    valid = final & ~(invalid | invalid_tipoff | inconsistent_date | bad_final)
    return frame.loc[valid].dropna(subset=["game_id", key, "__day", "__available_at"])


def _eligible(frame: pd.DataFrame, context: "Context") -> pd.DataFrame:
    mask = (frame["game_id"].ne(context.game_id) & frame["__day"].le(context.cutoff_day)
            & frame["__season_start"].le(_season_start(context.season))
            & frame["__available_at"].le(context.cutoff)
            & (frame["__known_at"].isna() | frame["__known_at"].lt(context.cutoff))
            & (frame["__tipoff"].isna() | frame["__tipoff"].lt(context.cutoff)))
    result = (frame.loc[mask]
              .sort_values("__available_at", kind="stable")
              .drop_duplicates("game_id", keep="last")
              .sort_values(["__day", "__tipoff", "game_id"], na_position="first", kind="stable"))
    return result.loc[~result["deleted"].eq(True).fillna(False)]


def _snapshots(records, ids, time_columns) -> pd.DataFrame:
    frame = _required(_frame(records), [*ids, *time_columns])
    for name in ids:
        if name == "game_id":
            frame[name] = frame[name].astype("string")
        else:
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame["__known_at"], _ = _known_time(frame, time_columns)
    return frame.dropna(subset=["__known_at"])


@dataclass(frozen=True)
class Context:
    game_id: str
    season: str
    game_day: pd.Timestamp
    tipoff: pd.Timestamp
    cutoff: pd.Timestamp
    cutoff_day: pd.Timestamp
    home: bool

    @classmethod
    def from_query(cls, query: dict) -> "Context":
        stamp = _utc(pd.Series([query["tipoff_at"], query["cutoff_at"]]))
        tipoff, cutoff = stamp
        day = _day(pd.Series([query["game_date"]])).iat[0]
        if pd.isna(cutoff) or pd.isna(tipoff) or cutoff >= tipoff:
            raise ValueError("Prediction cutoff must have a time zone and precede scheduled tipoff.")
        if pd.isna(day) or day != tipoff.tz_convert(EASTERN).tz_localize(None).normalize():
            raise ValueError("Prediction game date must match the Eastern date of scheduled tipoff.")
        season = str(query["season"])
        if not re.fullmatch(r"\d{4}-\d{2}", season) or pd.isna(query["home"]) or query["home"] not in (True, False):
            raise ValueError("Prediction season and home or away designation are required.")
        if pd.isna(query["game_id"]) or not str(query["game_id"]).strip():
            raise ValueError("Prediction game ID is required.")
        return cls(str(query["game_id"]), season, day, tipoff, cutoff,
                   cutoff.tz_convert(EASTERN).tz_localize(None).normalize(), bool(query["home"]))


def _summary(result: dict, stats: Sequence[str], values: np.ndarray, window: str,
             thresholds: Mapping[str, Sequence[float]]) -> None:
    """Compute finite-sample summaries in one pass across every selected statistic."""
    present = np.isfinite(values)
    n_obs = present.sum(axis=0)
    values = np.where(present, values, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = values.sum(axis=0) / n_obs
        time = np.arange(len(values))[:, None]
        time_centered = np.where(present, time - np.where(present, time, 0).sum(axis=0) / n_obs, 0)
        centered = np.where(present, values - means, 0)
        spread = np.sqrt((centered ** 2).sum(axis=0) / np.where(n_obs > 1, n_obs - 1, np.nan))
        trend = (time_centered * centered).sum(axis=0) / (time_centered ** 2).sum(axis=0)
        weights = np.exp2((time - len(values) + 1) / 5)
        ewma = (weights * values).sum(axis=0) / np.where(present, weights, 0).sum(axis=0)
        minimum = np.where(present, values, np.inf).min(axis=0, initial=np.inf)
        maximum = np.where(present, values, -np.inf).max(axis=0, initial=-np.inf)
        sorted_values = np.where(present, values, np.inf)
        sorted_values.sort(axis=0)
        columns = np.flatnonzero(n_obs)
        median = np.full(len(stats), np.nan)
        median[columns] = (sorted_values[(n_obs[columns]-1)//2, columns]
                           + sorted_values[n_obs[columns]//2, columns]) / 2
    measures = {
        "n": n_obs, "mean": means, "median": median, "std": spread, "min": minimum,
        "max": maximum, "trend": trend, "ewma": ewma,
    }
    for name, series in measures.items():
        for stat, value in zip(stats, series, strict=True):
            result[f"{name}_{stat}_{window}"] = (int(value) if name == "n" else
                                                 float(value) if np.isfinite(value) else None)
    for column, stat in enumerate(stats):
        for threshold in thresholds.get(stat, ()):
            label = str(float(threshold)).removesuffix(".0").replace("-", "neg_").replace(".", "p")
            hits = (present[:, column] & (values[:, column] >= threshold)).sum()
            result[f"hit_{stat}_{label}_{window}"] = float(hits / n_obs[column]) if n_obs[column] else None


def _season_start(season: str) -> int:
    return int(season[:4])


def _player_features(history: pd.DataFrame, context: Context, team_id: int, opponent_id: int,
                     thresholds: Mapping[str, Sequence[float]]) -> dict:
    result = {}
    stats = tuple(dict.fromkeys([*PLAYER_METRICS, *thresholds]))
    values = _required(history, stats)[list(stats)].to_numpy(dtype=float, na_value=np.nan)
    starts = history["started"]
    season = history["season"].eq(context.season).to_numpy(dtype=bool, na_value=False)
    previous = history["season"].astype("string").str.slice(0, 4).eq(str(_season_start(context.season) - 1))
    windows = {str(window): values[-window:] for window in WINDOWS}
    windows.update(season=values[season], previous_season=values[previous.to_numpy(dtype=bool, na_value=False)],
                   career=values)
    for window, sample in windows.items():
        _summary(result, stats, sample, window, thresholds)
    splits = {
        "home": _side(history, True), "away": _side(history, False),
        "vs_opponent": history["opponent_id"].eq(opponent_id), "starter": starts.eq(True), "bench": starts.eq(False),
    }
    columns = [stats.index(stat) for stat in SPLIT_METRICS]
    for name, mask in splits.items():
        sample = values[np.asarray(mask.fillna(False), dtype=bool)][:, columns]
        _summary(result, SPLIT_METRICS, sample, name, thresholds)
    sources = history["advanced_source"]
    source_windows = {str(window): sources.tail(window) for window in WINDOWS}
    source_windows.update(season=sources.loc[season], previous_season=sources.loc[previous.fillna(False)],
                          career=sources)
    for window, sample in source_windows.items():
        for source in ("official", "estimated"):
            result[f"player_{source}_advanced_samples_{window}"] = int(sample.eq(source).sum())
    team_history = history.loc[history["team_id"].eq(team_id)]
    prior_starts = team_history["started"].tail(10).dropna()
    played_for_current_team = history["team_id"].eq(team_id).fillna(False).to_numpy(dtype=bool)
    result.update({
        "player_games_prior": len(history),
        "player_games_since_last_team_switch": _trailing_count(played_for_current_team),
        "recent_start_rate_10": _number(prior_starts.mean()),
        "recent_start_samples_10": len(prior_starts),
    })
    for stat in ("minutes", "fga", "usage_pct", "started"):
        recent = team_history[stat].tail(5).dropna()
        prior = team_history[stat].iloc[-10:-5].dropna()
        result[f"current_team_change_{stat}_5_vs_prior_5"] = (
            float(recent.mean() - prior.mean()) if len(recent) >= 3 and len(prior) >= 3 else None)
    return result


def _number(value) -> float | None:
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def _trailing_count(matches: np.ndarray) -> int:
    different = np.flatnonzero(~matches)
    return len(matches) - int(different[-1]) - 1 if len(different) else len(matches)


def _side(frame: pd.DataFrame, home: bool) -> pd.Series:
    return frame["home"].eq(home).fillna(False) & ~frame["neutral_site"].eq(True).fillna(False)


def _team_features(opponent: pd.DataFrame, context: Context, neutral: bool) -> dict:
    result = {}
    metrics = (*TEAM_METRICS, *TEAM_ALLOWED.values(), *TEAM_SHOOTING_ALLOWED)
    windows = {str(window): opponent.tail(window) for window in WINDOWS}
    windows["season"] = opponent.loc[opponent["season"].eq(context.season)]
    windows["season_home"] = windows["season"].loc[_side(windows["season"], True)]
    windows["season_away"] = windows["season"].loc[_side(windows["season"], False)]
    for name, rows in windows.items():
        result[f"opponent_game_samples_{name}"] = len(rows)
        for stat in metrics:
            if stat in TEAM_SHOOTING_ALLOWED:
                made, attempted = TEAM_SHOOTING_ALLOWED[stat]
                sample = rows.loc[rows[made].notna() & rows[attempted].gt(0)]
                value = sample[made].sum() / sample[attempted].sum() if not sample.empty else None
            else:
                sample = rows[stat].dropna()
                value = sample.mean()
            result[f"opponent_{stat}_{name}"] = _number(value)
            result[f"opponent_{stat}_samples_{name}"] = len(sample)
        for source in ("official", "estimated"):
            result[f"opponent_{source}_advanced_samples_{name}"] = int(rows["advanced_source"].eq(source).sum())
    for stat in metrics:
        split = "season_away" if context.home else "season_home"
        result[f"opponent_{stat}_same_venue_season"] = result[f"opponent_{stat}_{split}"] if not neutral else None
    return result


def _workload(history: pd.DataFrame, context: Context, prefix: str) -> dict:
    result = {}
    elapsed = (context.game_day - history["__day"]).dt.days
    last_elapsed = int(elapsed.iat[-1]) if not elapsed.empty else None
    result[f"{prefix}_days_since_previous_game"] = last_elapsed
    result[f"{prefix}_back_to_back"] = last_elapsed == 1 if last_elapsed is not None else None
    for days in (3, 7, 14):
        mask = elapsed.between(0, days)
        result[f"{prefix}_games_past_{days}d"] = int(mask.sum())
        if prefix == "player":
            sample = history.loc[mask, "minutes"]
            result[f"player_minutes_past_{days}d"] = _number(sample.sum(min_count=len(sample) or 1))
    for name, side in [("home", True), ("away", False)]:
        matches = _side(history, side).to_numpy(dtype=bool, na_value=False)
        result[f"{prefix}_consecutive_{name}_games_prior"] = _trailing_count(matches)
    if prefix == "player":
        result["player_previous_minutes"] = _number(history["minutes"].iat[-1]) if not history.empty else None
        for games in (3, 5, 10):
            sample = history["minutes"].tail(games)
            result[f"player_minutes_previous_{games}_games"] = _number(sample.sum(min_count=len(sample) or 1))
    else:
        durations = _required(history, ["game_minutes", "overtime_periods"])
        periods = pd.to_numeric(durations["overtime_periods"], errors="coerce")
        game_minutes = pd.to_numeric(durations["game_minutes"], errors="coerce")
        overtime = (periods * 5).where(periods.notna(), (game_minutes - 48).clip(lower=0))
        result["team_previous_overtime_minutes"] = _number(overtime.iat[-1]) if not overtime.empty else None
        for games in (3, 5, 10):
            sample = overtime.tail(games)
            result[f"team_overtime_minutes_previous_{games}_games"] = _number(sample.sum(min_count=len(sample) or 1))
    return result


def _travel(history: pd.DataFrame, query: dict, context: Context) -> dict:
    result = {"estimated_venue_distance_km": None, "venue_time_zone_change_hours": None}
    if history.empty:
        return result
    prior = history.iloc[-1]
    old_zone, new_zone = prior.get("venue_timezone"), query.get("venue_timezone")
    if isinstance(old_zone, str) and isinstance(new_zone, str):
        try:
            old_offset = context.tipoff.tz_convert(ZoneInfo(old_zone)).utcoffset().total_seconds()
            new_offset = context.tipoff.tz_convert(ZoneInfo(new_zone)).utcoffset().total_seconds()
            result["venue_time_zone_change_hours"] = float((new_offset - old_offset) / 3600)
        except (ZoneInfoNotFoundError, ValueError):
            pass
    degrees = pd.to_numeric(pd.Series([prior.get("venue_latitude"), prior.get("venue_longitude"),
                                       query.get("venue_latitude"), query.get("venue_longitude")]), errors="coerce")
    ranges = [90, 180, 90, 180]
    if all(abs(degree) <= limit for degree, limit in zip(degrees, ranges, strict=True)):
        latitude1, longitude1, latitude2, longitude2 = map(radians, degrees)
        arc = sin((latitude2 - latitude1) / 2) ** 2
        arc += cos(latitude1) * cos(latitude2) * sin((longitude2 - longitude1) / 2) ** 2
        result["estimated_venue_distance_km"] = 2 * 6371.0088 * asin(sqrt(min(1, max(0, arc))))
    return result


class FeatureBuilder:
    """Build flat, versioned pregame feature rows from source snapshots and final games.

    Supply earlier revisions alongside current final box scores. For live finals, and for
    corrected records, observed_at is when that specific version was first seen. Legacy
    final records without observation or completion timestamps use prior-date eligibility.
    """

    def __init__(self, players, teams, rosters=None, injuries=None, lineups=None, *,
                 thresholds: Mapping[str, Sequence[float]] | None = None) -> None:
        self.thresholds = dict(DEFAULT_THRESHOLDS if thresholds is None else thresholds)
        for stat, values in self.thresholds.items():
            if stat not in PLAYER_METRICS:
                raise ValueError(f"No player outcome column for threshold statistic {stat}")
            if any(not np.isfinite(value) for value in values) or len(set(values)) != len(values):
                raise ValueError(f"Thresholds for {stat} must be finite and unique.")

        players = _required(derive_player_statistics(players), ["player_id", "played", "started", "advanced_source"])
        players = _history(players, "player_id")
        teams = _counts(_frame(teams), (*TEAM_COUNT_METRICS, *TEAM_METRICS, *ADVANCED, "fgm", "fga", "fg3a"))
        teams = _required(teams, ["advanced_source", "venue_latitude", "venue_longitude", "venue_timezone"])
        teams = _history(teams, "team_id")
        self.players = self._by_id(players, "player_id")
        self.teams = self._by_id(teams, "team_id")
        self.opposing_teams = self._by_id(teams, "opponent_id")
        self.no_players, self.no_teams = players.iloc[:0], teams.iloc[:0]

        roster_rows = _snapshots(rosters, ("team_id", "player_id"), ("published_at", "retrieved_at", "observed_at"))
        self.rosters = self._by_id(roster_rows, "team_id")
        self.injuries = _snapshots(
            injuries, ("game_id", "team_id", "player_id"), ("published_at", "last_updated_at")
        ).groupby(["game_id", "team_id"], sort=False)
        self.lineups = _snapshots(
            lineups, ("game_id", "team_id", "player_id"), ("published_at", "observed_at", "available_at")
        ).groupby(["game_id", "team_id"], sort=False)

    @staticmethod
    def _by_id(frame: pd.DataFrame, column: str) -> dict:
        return dict(tuple(frame.groupby(column, sort=False)))

    def _player_history(self, player_id: int, context: Context) -> pd.DataFrame:
        history = _eligible(self.players.get(player_id, self.no_players), context)
        played = history["played"].eq(True).fillna(False) | (history["played"].isna() & history["minutes"].gt(0))
        return history.loc[played]

    def _team_history(self, team_id: int, context: Context) -> pd.DataFrame:
        own = _eligible(self.teams.get(team_id, self.no_teams), context)
        other = _eligible(self.opposing_teams.get(team_id, self.no_teams), context)
        allowed_columns = TEAM_ALLOWED | {"fgm": "__fgm_allowed", "fga": "__fga_allowed", "fg3a": "__fg3a_allowed"}
        allowed = other.set_index("game_id")[list(allowed_columns)].rename(columns=allowed_columns)
        paired = own.join(allowed, on="game_id")
        score, opponent_score = paired["pts"], paired["points_allowed"]
        paired["point_margin"] = score - opponent_score
        known_score = score.notna() & opponent_score.notna()
        paired["win"] = score.gt(opponent_score).astype(float).where(known_score)
        return paired

    @staticmethod
    def _game_snapshot(groups, context: Context, team_id: int) -> pd.DataFrame:
        key = (context.game_id, team_id)
        if key not in groups.indices:
            return pd.DataFrame()
        snapshots = groups.get_group(key)
        return snapshots.loc[snapshots["__known_at"].lt(context.cutoff)]

    def _injury_statuses(self, team_id: int, context: Context) -> tuple[dict[int, str], pd.Timestamp | None]:
        known = self._game_snapshot(self.injuries, context, team_id)
        if known.empty or "availability" not in known:
            return {}, None
        report_at = known["__known_at"].max()
        is_marker = known["player_id"].isna()
        if "player_name" in known:
            is_marker &= known["player_name"].isna()
        markers = known.loc[is_marker]
        if not markers.empty:
            marker = markers.sort_values("__known_at", kind="stable").iloc[-1]
            report_at = marker["__known_at"]
            if marker.get("submission_status") in {"not_yet_submitted", "no_players_to_report"}:
                return {}, report_at
            if pd.notna(marker.get("report_id")):
                known = known.loc[known["report_id"].eq(marker["report_id"])]
            else:
                known = known.loc[known["__known_at"].le(marker["__known_at"])]
                known = known.loc[known["__known_at"].eq(known["__known_at"].max())]
        current = (known.dropna(subset=["player_id"])
                   .sort_values("__known_at", kind="stable").drop_duplicates("player_id", keep="last"))
        statuses = {int(player): status if status in INJURY_CATEGORIES else "missing"
                    for player, status in zip(current["player_id"], current["availability"], strict=True)}
        return statuses, report_at

    def _lineup(self, team_id: int, context: Context) -> tuple[str, set[int], set[int], bool, pd.Timestamp | None]:
        known = self._game_snapshot(self.lineups, context, team_id)
        if known.empty or "status" not in known:
            return "unknown", set(), set(), False, None
        status = known["status"].astype("string").str.lower()
        confirmed = known.loc[status.eq("confirmed") & _utc(known["published_at"]).notna()]
        selected = known.loc[status.eq("projected")] if confirmed.empty else confirmed
        if selected.empty:
            return "unknown", set(), set(), False, None
        lineup_at = selected["__known_at"].max()
        selected = selected.loc[selected["__known_at"].eq(lineup_at)].dropna(subset=["player_id"])
        is_start = selected["started"].eq(True).fillna(False) if "started" in selected else selected["player_id"].notna()
        starters = set(selected.loc[is_start, "player_id"].astype(int))
        known_bench = (set(selected.loc[selected["started"].eq(False).fillna(False), "player_id"].astype(int))
                       if "started" in selected else set())
        if (not starters and not known_bench) or len(starters) > 5 or starters.intersection(known_bench):
            return "unknown", set(), set(), False, lineup_at
        return ("projected" if confirmed.empty else "confirmed", starters, known_bench, len(starters) == 5, lineup_at)

    def _roster_history(self, team_id: int, context: Context) -> pd.DataFrame:
        roster = self.rosters.get(team_id, pd.DataFrame())
        if roster.empty:
            return roster
        return roster.loc[roster["__known_at"].lt(context.cutoff)]

    @staticmethod
    def _roster_member_ids(roster: pd.DataFrame) -> set[int] | None:
        if roster.empty:
            return None
        latest = roster.loc[roster["__known_at"].eq(roster["__known_at"].max())]
        if "active" in latest:
            latest = latest.loc[~latest["active"].eq(False).fillna(False)]
        return set(latest["player_id"].dropna().astype(int))

    @staticmethod
    def _observed_roster_join(roster: pd.DataFrame, player_id: int) -> pd.Timestamp | None:
        if roster.empty:
            return None
        latest_dates = roster["__known_at"].drop_duplicates().sort_values()
        eligible = roster["player_id"].eq(player_id)
        if "active" in roster:
            eligible &= ~roster["active"].eq(False).fillna(False)
        appearances = set(roster.loc[eligible, "__known_at"])
        matches = np.asarray(latest_dates.isin(appearances))
        since_join = _trailing_count(matches)
        if 0 < since_join < len(latest_dates):
            return latest_dates.iloc[-since_join]
        return None

    def _teammate_features(self, player_id: int, team_id: int, context: Context,
                           statuses: dict[int, str], roster_members: set[int] | None) -> dict:
        teammates = roster_members - {player_id} if roster_members is not None else None
        status_sample = {player: status for player, status in statuses.items()
                         if player != player_id and (teammates is None or player in teammates)}
        reported = {player: status for player, status in status_sample.items() if status != "missing"}
        unavailable = [player for player, status in reported.items() if status == "confirmed_unavailable"]
        known = bool(reported)
        result = {
            "player_availability": statuses.get(player_id, "missing"),
            "teammate_roster_count": len(teammates) if teammates is not None else None,
            "teammates_with_reported_availability": len(reported),
            "teammates_with_missing_availability": len(teammates) - len(reported) if teammates is not None else None,
            "confirmed_unavailable_teammates_observed": len(unavailable) if known else None,
        }
        rows = []
        for teammate in unavailable:
            history = self._player_history(teammate, context)
            current_team = history.loc[history["team_id"].eq(team_id)].tail(10)
            sample = {stat: _number(current_team[stat].mean()) for stat in IMPACT_METRICS}
            starts = current_team["started"].dropna()
            sample["regular_starter"] = float(starts.mean() >= 0.5) if len(starts) >= 3 else None
            rows.append(sample)
        impact = pd.DataFrame(rows, columns=[*IMPACT_METRICS, "regular_starter"], dtype=float)
        for stat in impact:
            values = impact[stat].dropna()
            count = len(values)
            result[f"missing_teammate_{stat}_samples"] = count
            result[f"missing_teammate_{stat}_observed"] = (float(values.sum()) if known and count == len(unavailable)
                                                           else None)
        return result

    def _game_side_features(self, team_id: int, opponent_id: int, context: Context, query: dict) -> tuple:
        team = self._team_history(team_id, context)
        opponent = self._team_history(opponent_id, context)
        roster = self._roster_history(team_id, context)
        members = self._roster_member_ids(roster)
        statuses, report_at = self._injury_statuses(team_id, context)
        lineup = self._lineup(team_id, context)
        neutral = pd.notna(query.get("neutral_site")) and bool(query["neutral_site"])
        shared = _team_features(opponent, context, neutral) | _workload(team, context, "team") | _travel(team, query, context)
        roster_at = roster["__known_at"].max() if not roster.empty else None
        shared["roster_as_of"] = roster_at.isoformat() if roster_at is not None else None
        shared["roster_upstream_date"] = (roster.loc[roster["__known_at"].eq(roster_at), "as_of_date"].dropna().max()
                                          if roster_at is not None and "as_of_date" in roster else None)
        shared["injury_snapshot_at"] = report_at.isoformat() if report_at is not None else None
        return shared, team, roster, members, statuses, lineup

    def build(self, queries) -> pd.DataFrame:
        """Return features for query rows without accessing current-game or future outcomes."""
        requests = _frame(queries)
        if requests.empty:
            return requests
        missing = set(QUERY_COLUMNS) - set(requests)
        if missing:
            raise ValueError(f"Prediction query is missing {', '.join(sorted(missing))}")

        rows = []
        previous_key = None
        for query in requests.to_dict("records"):
            context = Context.from_query(query)
            player_id, team_id, opponent_id = (int(query[name]) for name in ("player_id", "team_id", "opponent_id"))
            if not player_id > 0 or not team_id > 0 or not opponent_id > 0 or team_id == opponent_id:
                raise ValueError("Query needs distinct positive team IDs and a positive player ID.")
            venue = tuple(query.get(key) if pd.notna(query.get(key)) else None
                          for key in ("venue_latitude", "venue_longitude", "venue_timezone", "neutral_site"))
            key = (context, team_id, opponent_id, venue)
            if key != previous_key:
                game_side = self._game_side_features(team_id, opponent_id, context, query)
                previous_key = key
            shared, team, roster, members, statuses, lineup = game_side
            player = self._player_history(player_id, context)
            joined = self._observed_roster_join(roster, player_id)
            status, starters, bench, complete, lineup_at = lineup
            player_started = (True if player_id in starters else
                              False if player_id in bench or (complete and members is not None and player_id in members)
                              else None)
            values = (shared | _player_features(player, context, team_id, opponent_id, self.thresholds)
                      | _workload(player, context, "player")
                      | self._teammate_features(player_id, team_id, context, statuses, members))
            values["team_games_since_roster_join_observed"] = (
                int(team["__tipoff"].ge(joined).sum()) if joined is not None else None)
            values["pregame_lineup_status"] = status if player_started is not None else "unknown"
            values["pregame_expected_starter"] = player_started
            values["pregame_lineup_snapshot_at"] = lineup_at.isoformat() if lineup_at is not None else None
            metadata = {column: query[column] for column in (*QUERY_COLUMNS, "player_name", "neutral_site") if column in query}
            metadata.update(game_id=context.game_id, tipoff_at=context.tipoff.isoformat(),
                            cutoff_at=context.cutoff.isoformat(), feature_version=FEATURE_VERSION)
            rows.append(metadata | values)
        return pd.DataFrame(rows)

    def teammate_absence_history(self, query: dict, teammate_ids: Sequence[int]) -> pd.DataFrame:
        """Return aligned prior outcomes with confirmed teammate status from each original pregame cutoff."""
        cutoff = Context.from_query(query)
        team_id = int(query["team_id"])
        focal = int(query["player_id"])
        columns = ["game_id", "season", "game_date", "player_id", "team_id", "teammate_id",
                   "teammate_availability", "availability_cutoff_at", *PLAYER_METRICS]
        outcomes = []
        prior = self._player_history(focal, cutoff)
        for game in prior.loc[prior["team_id"].eq(team_id) & prior["__tipoff"].notna()].to_dict("records"):
            tipoff = game["__tipoff"]
            earlier = Context(str(game["game_id"]), game["season"], game["__day"], tipoff, tipoff, game["__day"],
                              bool(game["home"]))
            statuses, _ = self._injury_statuses(team_id, earlier)
            for teammate_id in dict.fromkeys(teammate_ids):
                status = statuses.get(teammate_id)
                if teammate_id != focal and status in {"confirmed_available", "confirmed_unavailable"}:
                    outcome = {column: game[column] for column in
                               ["game_id", "season", "game_date", "player_id", "team_id", *PLAYER_METRICS]}
                    outcomes.append(outcome | {"teammate_id": teammate_id, "teammate_availability": status,
                                               "availability_cutoff_at": tipoff.isoformat()})
        return pd.DataFrame(outcomes, columns=columns)
