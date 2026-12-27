"""Generate local prospective forecasts using the frozen academic models."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline import baselines
from src.feature_engineering import engineer
from src.nba_data import CENTRAL
from src.phase1.features import EASTERN, LEGACY_FINAL_HOUR
from src.phase1.pipeline import regular_history
from src.phase1.pregame import PROJECTED_SOURCE
from src.phase1.storage import ParquetView, timestamp
from src.phase2.targets import target_registry
from src.preprocess import IDENTITY, PROCESSED, STATS, TARGETS
from src.upcoming import forecasts, load_options

FEATURE_SCHEMA = "academic-1"
PROBABILITY_CUTOFF = 0.5
_HISTORY_FIELDS = [*IDENTITY, *STATS, "revision", "played", "started", "event_time",
                   "tipoff_at", "completed_at", "published_at", "observed_at", "retrieved_at"]
_AVAILABILITY = {
    "available": "confirmed_available",
    "out": "confirmed_unavailable",
    "probable": "uncertain",
    "questionable": "uncertain",
    "doubtful": "uncertain",
}


@dataclass(frozen=True)
class ForecastBatch:
    """Evaluable predictions and an accounting of every discovered roster player."""

    players: list[dict]
    input_hash: str
    context: dict

    @property
    def predictions(self):
        return [prediction | {"player_id": row["player_id"], "team_id": row["team_id"],
                              "opponent_id": row["opponent_id"]}
                for row in self.players for prediction in row["predictions"]]


def _digest(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def _utc(frame, column):
    raw = frame.get(column, pd.Series(index=frame.index, dtype="string")).astype("string")
    with_zone = raw.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    return pd.to_datetime(raw.where(with_zone), utc=True, format="mixed", errors="coerce")


def _known(frame, cutoff, columns, required=()):
    """Accept only timestamped data known by the forecast's as-of time."""
    if frame.empty:
        return frame
    parsed = pd.DataFrame({column: _utc(frame, column) for column in columns})
    valid = pd.Series(True, index=frame.index)
    for column in columns:
        if column in frame:
            valid &= frame[column].isna() | parsed[column].notna()
        if column in required:
            valid &= parsed[column].notna()
    known = parsed.max(axis=1)
    return frame.loc[valid & known.le(cutoff)].assign(_known=known)


def _optional(frame, column, default=None):
    return frame.get(column, pd.Series(default, index=frame.index))


def _iso(value):
    return value.isoformat() if pd.notna(value) else None


def _records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def _scalar(value):
    if pd.isna(value) or isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def _game_rows(view, table, game_id, team_id):
    frame = view.read(table)
    if frame.empty:
        return frame
    return frame.loc[frame.game_id.eq(game_id) & frame.team_id.eq(team_id)]


def _matching_game_day(frame, tipoff):
    """Old reports on a rescheduled date cannot describe the new matchup."""
    if frame.empty or "event_time" not in frame:
        return frame
    dated = _utc(frame, "event_time").dt.tz_convert(EASTERN).dt.date
    return frame.loc[dated.isna() | dated.eq(tipoff.tz_convert(EASTERN).date())]


def _roster(view, team, season, cutoff):
    rows = view.read("rosters")
    if rows.empty:
        return rows
    rows = rows.loc[rows.team_id.eq(team)]
    if "season" in rows:
        rows = rows.loc[rows.season.isna() | rows.season.eq(season)]
    known = _known(rows, cutoff, ("retrieved_at", "published_at", "observed_at", "available_at"),
                  required=("retrieved_at",))
    if known.empty:
        return known
    latest = known.sort_values("_known", kind="stable").iloc[-1]
    snapshot_id = latest.get("snapshot_id")
    selected = known.loc[known.snapshot_id.eq(snapshot_id)] if pd.notna(snapshot_id) else known.loc[
        known["_known"].eq(latest["_known"])]
    return selected.drop_duplicates("player_id", keep="last")


def _injuries(view, game_id, team_id, cutoff, tipoff):
    frame = _matching_game_day(_game_rows(view, "injuries", game_id, team_id), tipoff)
    known = _known(frame, cutoff, ("published_at", "retrieved_at", "last_updated_at"),
                  required=("published_at", "retrieved_at"))
    if known.empty:
        return {}, None, None
    known = known.assign(_published=_utc(known, "published_at"))
    latest = known.sort_values(["_published", "_known"], kind="stable").iloc[-1]
    report = latest.get("report_id")
    selected = known.loc[known.report_id.eq(report)] if pd.notna(report) else known.loc[
        known["_published"].eq(latest["_published"])]
    markers = selected.loc[selected.player_id.isna()]
    marker = _scalar(markers.iloc[-1].get("submission_status")) if not markers.empty else None
    as_of = latest["_published"]
    if marker in ("not_yet_submitted", "no_players_to_report"):
        return {}, as_of, marker
    reports = {}
    for row in _records(selected.dropna(subset=["player_id"]).drop_duplicates("player_id", keep="last")):
        raw = (row.get("status") or row.get("raw_status") or "unknown").casefold()
        normalized = _AVAILABILITY.get(raw, row.get("availability") or "missing")
        reports[int(row["player_id"])] = {"availability": normalized, "injury_status": raw,
                                           "injury_report_source": row.get("source"),
                                           "injury_report_published_at": row.get("published_at"),
                                           "injury_report_retrieved_at": row.get("retrieved_at"),
                                           "injury_report_description": row.get("description")}
    return reports, as_of, marker


def _lineup(view, game_id, team_id, cutoff, tipoff, *, max_hours=3, later_out=None):
    frame = _matching_game_day(_game_rows(view, "lineups", game_id, team_id), tipoff)
    if frame.empty:
        return {}, None
    frame = frame.loc[frame.status.isin(["projected", "confirmed"])]
    known = _known(frame, cutoff, ("published_at", "observed_at", "available_at", "retrieved_at"),
                  required=("retrieved_at",))
    if known.empty:
        return {}, None
    known = known.assign(_published=_utc(known, "published_at"), _source=_optional(known, "source"))
    known = known.loc[known.status.ne("confirmed") | (known["_published"].notna() & known["_source"].notna())]
    complete = []
    for (kind, observed, published, source), group in known.groupby(["status", "_known", "_published", "_source"],
                                                                      dropna=False, sort=False):
        ids = group.player_id.dropna()
        if len(ids) != ids.nunique() or len(ids) != 5 or not _optional(group, "started", True).eq(True).all():
            continue
        old = cutoff - (published if pd.notna(published) else observed) > pd.Timedelta(hours=max_hours)
        superseded = bool(later_out and later_out[0] > (published if pd.notna(published) else observed)
                          and set(ids).intersection(later_out[1]))
        from_bulletin = isinstance(source, str) and source != PROJECTED_SOURCE
        complete.append(((not old and not superseded, kind == "confirmed", from_bulletin, observed), group))
    if not complete:
        return {}, None
    (fresh, _, _, observed), selected = max(complete, key=lambda candidate: candidate[0])
    statuses = {int(row["player_id"]): {"lineup_status": row["status"] if fresh else "stale",
                                         "expected_starter": True if fresh else None,
                                         "lineup_reported_status": row["status"], "lineup_source": row.get("source"),
                                         "lineup_observed_at": _iso(observed), "lineup_published_at": row.get("published_at"),
                                         "projection_team_games": row.get("projection_team_games"),
                                         "projection_player_starts": row.get("projection_player_starts")}
                for row in _records(selected)}
    return statuses, observed


def _workload(view, game_id, team_id, cutoff, tipoff, *, max_hours):
    frame = _matching_game_day(_game_rows(view, "pregame_workload", game_id, team_id), tipoff)
    known = _known(frame, cutoff, ("published_at", "retrieved_at", "available_at"),
                  required=("published_at", "retrieved_at"))
    if known.empty:
        return {}
    known = known.assign(_published=_utc(known, "published_at")).sort_values(["_published", "_known"], kind="stable")
    return {int(row["player_id"]): {key: row.get(key) for key in
                                    ("minutes_cap", "returning_from_injury", "source", "published_at", "retrieved_at")}
            | {"status": "stale" if cutoff - row["_published"] > pd.Timedelta(hours=max_hours) else row["status"]}
            for row in _records(known.drop_duplicates("player_id", keep="last"))}


def _feature_run(view, game_id, cutoff):
    runs = view.read("feature_runs")
    if runs.empty:
        return None
    match = runs.loc[runs.game_id.eq(game_id)]
    times = _utc(match, "cutoff_at")
    usable = match.loc[times.le(cutoff)].assign(_as_of=times).sort_values("_as_of")
    if usable.empty:
        return None
    row = usable.iloc[-1]
    return {"game_id": game_id, "inputs": row.get("inputs"), "cutoff_at": _iso(row["_as_of"])}


def _table_key(view, *tables):
    if not isinstance(view, ParquetView):
        return None
    return tuple((name, tuple(commit for commit in view.commits if (commit / f"{name}.parquet").is_file()))
                 for name in tables)


class Predictor:
    """Reuse local model artifacts and as-of snapshots across pregame refreshes."""

    def __init__(self, model_directory=Path("models"), *, training_path=PROCESSED,
                 min_appearances=1, stale_history_days=14, roster_max_hours=48, injury_max_hours=24,
                 schedule_max_hours=24, lineup_max_hours=3, targets=None):
        self.active_targets = {target.statistic: target for target in target_registry(targets)
                               if target.trained_model_available}
        self.model_directory = Path(model_directory)
        self.training_path = Path(training_path)
        self.min_appearances = min_appearances
        self.stale_history_days = stale_history_days
        self.roster_max_hours = roster_max_hours
        self.injury_max_hours = injury_max_hours
        self.schedule_max_hours = schedule_max_hours
        self.lineup_max_hours = lineup_max_hours
        self._model_bundle = None
        self._training = None
        self._player_table = pd.DataFrame()
        self._version_table = pd.DataFrame()
        self._table_key = None
        self._history_key = None
        self._history = pd.DataFrame()
        self._scores = {}

    def _models(self):
        if self._model_bundle is None:
            options, unavailable = load_options(self.model_directory, names=("selected",))
            if "selected" not in options:
                raise ValueError(unavailable.get("selected", "No compatible frozen model bundle"))
            self._model_bundle = {stat: bundle for stat, bundle in options["selected"].items()
                                  if stat in self.active_targets}
        return self._model_bundle

    def _baseline_inputs(self):
        if self._training is None:
            try:
                columns = ["game_date", *TARGETS, *(f"target_{key}" for key in TARGETS)]
                self._training = pd.read_parquet(self.training_path, columns=columns)
            except (OSError, ValueError):
                self._training = pd.DataFrame()
        return self._training

    def _history_as_of(self, view, cutoff, date):
        table_key = _table_key(view, "players", "box_versions")
        if table_key is None or table_key != self._table_key:
            self._table_key = table_key
            self._history_key = None
            players = regular_history(view.read("players"))
            self._player_table = players.reindex(columns=_HISTORY_FIELDS) if not players.empty else players
            versions = view.read("box_versions")
            self._version_table = (versions.assign(_retrieved=_utc(versions, "retrieved_at"))
                                   if not versions.empty else versions)
        if self._player_table.empty:
            return pd.DataFrame(columns=_HISTORY_FIELDS)
        versions = self._version_table
        if not versions.empty:
            # The seed has date-granular publication evidence. Later replacements become known when collected.
            selected = versions.loc[versions.revision.eq("seed") | versions["_retrieved"].le(cutoff)]
            selected = selected.drop_duplicates("game_id", keep="last")[["game_id", "revision"]]
            revision_key = sha256(pd.util.hash_pandas_object(selected, index=False).values.tobytes()).hexdigest()
        else:
            selected, revision_key = None, None
        central_day = min(date, cutoff.tz_convert(CENTRAL).tz_localize(None).normalize())
        eastern_legacy_day = (cutoff.tz_convert(EASTERN).tz_localize(None) - pd.Timedelta(
            hours=LEGACY_FINAL_HOUR)).normalize()
        key = (revision_key, central_day, eastern_legacy_day)
        if selected is not None and table_key is not None and key == self._history_key:
            return self._history
        history = self._player_table
        if selected is not None:
            history = history.merge(selected, on=["game_id", "revision"], how="inner")
        cut_history = history.loc[history.played.eq(True) & history.minutes.gt(0)].copy()
        precise_tipoff = (_utc(cut_history, "tipoff_at").fillna(_utc(cut_history, "event_time"))
                          .dt.tz_convert(CENTRAL).dt.tz_localize(None).dt.normalize())
        dates = pd.to_datetime(cut_history["game_date"], format="mixed", errors="coerce").dt.normalize()
        known_date = precise_tipoff.fillna(dates)
        passed_calendar = known_date.lt(central_day)
        completion = _utc(cut_history, "completed_at")
        observation = _utc(cut_history, "observed_at")
        publication = _utc(cut_history, "published_at")
        if selected is None:
            # Small adapters without version metadata must independently prove observation time.
            observation = observation.fillna(_utc(cut_history, "retrieved_at").where(~cut_history.revision.eq("seed")))
        timed = pd.concat([completion, observation, publication], axis=1).max(axis=1)
        allowed = ((completion.notna() | observation.notna()) & timed.le(cutoff)) | (
            completion.isna() & observation.isna() & (timed.isna() | timed.le(cutoff)) & dates.lt(eastern_legacy_day))
        historical = cut_history.loc[allowed & passed_calendar].assign(game_date=known_date)
        historical = historical.sort_values(["game_date", "game_id", "player_id"]).drop_duplicates(
            ["player_id", "game_id"], keep="last")
        self._history_key = key
        self._history = historical
        self._scores.clear()
        return self._history

    def _score(self, past, queries, models):
        if queries.empty:
            return {}
        key = _digest(_records(queries.assign(game_date=queries.game_date.dt.strftime("%Y-%m-%d"))))
        if key in self._scores:
            return self._scores[key]
        engineered = engineer(past, queries)
        model_input = engineered.loc[engineered.game_id.eq(queries.game_id.iloc[0])]
        probabilities = forecasts(model_input, models)
        training = self._baseline_inputs()
        baseline_values = {}
        for stat, bundle in models.items():
            if not training.empty:
                historical = training.loc[training.game_date.le(bundle["trained_through"])]
                if not historical.empty:
                    baseline_values[stat] = baselines(historical, model_input, stat)
        scored = {}
        for index, (_, row) in enumerate(model_input.iterrows()):
            player_id = int(row.player_id)
            context = {
                "days_rest": _scalar(row.days_rest),
                "back_to_back": _scalar(row.back_to_back),
                "opponent_points_allowed_10": _scalar(row.opponent_points_allowed_10),
            }
            predictions = []
            scored[player_id] = predictions, context
            for stat, bundle in models.items():
                target = self.active_targets[stat]
                probability = float(probabilities.at[player_id, stat])
                if not np.isfinite(probability) or not 0 <= probability <= 1:
                    continue
                columns = list(bundle["columns"])
                features = {column: _scalar(row[column]) for column in columns}
                comparators = {name: {"probability": None if values[1] is None else _scalar(values[1][index]),
                                      "prediction": int(values[0][index])}
                               for name, values in baseline_values.get(stat, {}).items()}
                predictions.append({
                    "target": stat, "threshold": target.threshold, "operator": target.operator, "kind": "model",
                    "model": bundle["configuration"]["model"], "model_name": bundle["configuration"]["model"],
                    "model_version": bundle["version"], "feature_schema": FEATURE_SCHEMA,
                    "feature_columns": columns, "features": features, "probability": probability,
                    "classification_cutoff": PROBABILITY_CUTOFF, "predicted_class": int(probability >= PROBABILITY_CUTOFF),
                    "missing_features": [column for column in columns if features[column] is None],
                    "baselines": comparators,
                })
        if len(self._scores) >= 32:
            self._scores.clear()
        self._scores[key] = scored
        return scored

    def _team_inputs(self, view, game, team, cutoff, tipoff):
        game_id = game["game_id"]
        roster = _roster(view, team, game["season"], cutoff)
        injuries, report_at, submission = _injuries(view, game_id, team, cutoff, tipoff)
        later_out = (report_at, {player for player, item in injuries.items() if item["availability"] == "confirmed_unavailable"}) \
            if report_at is not None else None
        lineup, lineup_at = _lineup(view, game_id, team, cutoff, tipoff, max_hours=self.lineup_max_hours, later_out=later_out)
        workload = _workload(view, game_id, team, cutoff, tipoff, max_hours=self.injury_max_hours)
        roster_at = roster["_known"].max() if not roster.empty else pd.NaT
        upstream = _optional(roster, "as_of_date").dropna()
        roster_date = upstream.max() if not upstream.empty else None
        if roster_date:
            roster_origin = pd.Timestamp(roster_date).tz_localize(EASTERN).tz_convert("UTC")
        else:
            roster_origin = roster_at
        freshness = {
            "roster_at": _iso(roster_at), "roster_upstream_date": roster_date,
            "roster_is_stale": bool(pd.notna(roster_origin) and cutoff - roster_origin > pd.Timedelta(
                hours=self.roster_max_hours)),
            "injury_report_at": _iso(report_at),
            "injury_report_is_stale": bool(report_at is not None and cutoff - report_at > pd.Timedelta(
                hours=self.injury_max_hours)),
            "injury_submission_status": submission, "lineup_at": _iso(lineup_at),
            "lineup_is_stale": any(item["lineup_status"] == "stale" for item in lineup.values()),
            "lineup_coverage": next((item["lineup_status"] for item in lineup.values()), "unavailable"),
            "roster_source": None if roster.empty else _scalar(roster.iloc[-1].get("source")),
        }
        current_members = set(roster.player_id.dropna()) if not roster.empty else set()
        team_reports = {player: injury for player, injury in injuries.items() if player in current_members}
        unavailable = sorted(player for player, injury in team_reports.items()
                             if injury["availability"] == "confirmed_unavailable")
        details = {"confirmed_unavailable_teammate_ids": unavailable,
                   "reported_availability_count": len(team_reports),
                   "teammate_report_statuses": {str(player): status["injury_status"]
                                               for player, status in sorted(team_reports.items())},
                   "pregame_expected_starters": sorted(player for player, status in lineup.items()
                                                        if status["expected_starter"] is True)}
        return _records(roster), injuries, lineup, freshness, details, workload

    def build(self, view, game, now, *, data_cutoff=None) -> ForecastBatch:
        """Score a scheduled game with evidence available by a genuine pregame cutoff."""
        now = timestamp(now)
        cutoff = now if data_cutoff is None else timestamp(data_cutoff)
        tipoff = timestamp(game["tipoff_at"])
        actual = game.get("actual_tipoff_at")
        if (game["status"] != "scheduled" or cutoff > now or now >= tipoff
                or (pd.notna(actual) and now >= timestamp(actual))):
            raise ValueError("A prospective forecast requires a scheduled game before tipoff")
        if pd.notna(game.get("retrieved_at")) and timestamp(game["retrieved_at"]) > cutoff:
            raise ValueError("The matchup was first observed after the prediction data cutoff")

        date = tipoff.tz_convert(CENTRAL).tz_localize(None).normalize()
        past = self._history_as_of(view, cutoff, date)
        if past.game_id.eq(game["game_id"]).any():
            past = past.loc[past.game_id.ne(game["game_id"])]
            self._scores.clear()
        home_id, away_id = (int(game[f"{side}_team_id"]) for side in ("home", "away"))
        if home_id == away_id or min(home_id, away_id) <= 0:
            raise ValueError("A forecast requires two distinct NBA team IDs")
        sides = {team: self._team_inputs(view, game, team, cutoff, tipoff) for team in (home_id, away_id)}
        history_by_player = dict(tuple(past.loc[past.player_id.isin(
            {row["player_id"] for roster, *_ in sides.values() for row in roster})].groupby("player_id", sort=False)))
        model_failure = None
        try:
            models = self._models()
            if not models:
                raise ValueError("No target matches a trained frozen model")
            if any(date <= bundle["selected_through"] for bundle in models.values()):
                raise ValueError("The matchup precedes the frozen models' selection window")
        except (OSError, ValueError, KeyError, AttributeError) as error:
            models, model_failure = {}, str(error)

        changes = view.read("roster_changes")
        known_moves = {}
        if not changes.empty:
            observed = _known(changes.loc[changes.change.eq("observed_team_change")], cutoff,
                              ("retrieved_at",), required=("retrieved_at",))
            if not observed.empty:
                recent = observed.loc[observed["_known"].ge(cutoff - pd.Timedelta(days=30))]
                known_moves = {(int(row["player_id"]), int(row["team_id"])): _iso(row["_known"])
                               for row in _records(recent.sort_values("_known", kind="stable"))}
        duplicate_ids = {row["player_id"] for row in sides[home_id][0]} & {row["player_id"] for row in sides[away_id][0]}
        players, queries, seen = [], [], set()
        for side, team_id, opponent_id in (("home", home_id, away_id), ("away", away_id, home_id)):
            other = "away" if side == "home" else "home"
            roster, injuries, lineup, freshness, teammate_context, workload = sides[team_id]
            for row in sorted(roster, key=lambda item: str(item.get("player_id"))):
                raw_id = row.get("player_id")
                if raw_id is None or type(raw_id) not in {int, float} or raw_id <= 0 or raw_id != int(raw_id):
                    continue  # Phase 1 rejects invalid source identifiers before storage.
                player_id = int(raw_id)
                if player_id in seen:
                    continue
                seen.add(player_id)
                name = row.get("player_name")
                history = history_by_player.get(player_id, past.iloc[:0])
                count = len(history)
                last_date = history.game_date.max() if count else pd.NaT
                injury = injuries.get(player_id, {"availability": "missing", "injury_status": "unknown"})
                status = lineup.get(player_id, {"lineup_status": "unknown", "expected_starter": None})
                missing = (["injury_status"] if injury["availability"] == "missing" else []) + (
                    ["pregame_lineup"] if status["lineup_status"] == "unknown" else [])
                warnings = [label for condition, label in [
                    (freshness["roster_is_stale"], "stale_roster"),
                    (freshness["injury_report_is_stale"], "stale_injury_report"),
                    (freshness["lineup_is_stale"], "stale_lineup"),
                    (count and (date - last_date).days > self.stale_history_days, "stale_player_history"),
                    (0 < count < 5, "limited_player_history"),
                ] if condition]
                eligibility, reason = "eligible", None
                if player_id in duplicate_ids:
                    eligibility, reason = "excluded", "ambiguous_roster_membership"
                elif row.get("active") is False:
                    eligibility, reason = "excluded", "inactive_roster"
                elif injury["availability"] == "confirmed_unavailable":
                    eligibility, reason = "excluded", "confirmed_unavailable"
                elif not name:
                    eligibility, reason = "excluded", "missing_player_identity"
                elif count < self.min_appearances:
                    eligibility, reason = "missing_history", "insufficient_played_appearances"
                elif not models:
                    eligibility, reason = "excluded", "model_unavailable"
                starts = history.started.tail(10).dropna() if count else pd.Series(dtype=float)
                played_this_week = history.loc[history.game_date.ge(date - pd.Timedelta(days=7))]
                change_at = known_moves.get((player_id, team_id))
                context = teammate_context | status | {
                    "recent_start_fraction": float(starts.astype(float).mean()) if not starts.empty else None,
                    "recent_start_observations": len(starts), "two_way": row.get("two_way"),
                    "recent_minutes_mean_10": _scalar(history.minutes.tail(10).mean()) if count else None,
                    "recent_minutes_last_7d": _scalar(played_this_week.minutes.sum()) if count else None,
                    "recent_appearances_last_7d": len(played_this_week) if count else None,
                    "current_team_appearances": int(history.team.eq(game[f"{side}_team"]).sum()) if count else None,
                    "recent_team_change": change_at is not None, "team_change_observed_at": change_at,
                    "ambiguous_roster_team_ids": sorted([home_id, away_id]) if player_id in duplicate_ids else [],
                    "confirmed_unavailable_teammate_ids": [teammate for teammate in teammate_context[
                        "confirmed_unavailable_teammate_ids"] if teammate != player_id],
                }
                if player_id in workload:
                    context["workload_evidence"] = workload[player_id]
                player = {
                    "player_id": player_id, "player_name": name, "team_id": team_id, "opponent_id": opponent_id,
                    "team": game[f"{side}_team"], "opponent": game[f"{other}_team"], "home": side == "home",
                    "eligibility": eligibility, "reason": reason, "historical_appearances": count,
                    "latest_appearance_date": last_date.date().isoformat() if pd.notna(last_date) else None,
                    "context_features": context, "missing_inputs": missing, "data_warnings": warnings,
                    "conditional_on_participation": True, "feature_schema": FEATURE_SCHEMA, "predictions": [],
                    **injury,
                }
                players.append(player)
                if eligibility == "eligible":
                    queries.append({key: player[key] for key in ("player_id", "player_name", "team", "opponent", "home")}
                                   | {"game_id": game["game_id"], "game_date": date, "season": game["season"],
                                      "home": int(player["home"])})
        scored = self._score(past, pd.DataFrame(queries), models)
        for player in players:
            if player["eligibility"] == "eligible":
                player["predictions"], academic_context = scored.get(player["player_id"], ([], {}))
                player["context_features"].update(academic_context)
                if not player["predictions"]:
                    player.update(eligibility="excluded", reason="no_valid_model_probability")

        schedule = view.read("schedule_checks")
        if not schedule.empty:
            schedule = schedule.loc[schedule.season.eq(game["season"])]
            checks = _known(schedule, cutoff, ("retrieved_at",), required=("retrieved_at",))
            schedule_at = checks["_known"].max() if not checks.empty else pd.NaT
        else:
            schedule_at = pd.NaT
        if pd.isna(schedule_at) and pd.notna(game.get("retrieved_at")):
            schedule_at = timestamp(game["retrieved_at"])
        missing_rosters = [team for team, (roster, *_) in sides.items() if not roster]
        counts = Counter(player["eligibility"] for player in players)
        summary = {status: counts[status] for status in ("eligible", "excluded", "missing_history")}
        summary.update(
            rostered=len(players), predicted=sum(bool(row["predictions"]) for row in players),
            confirmed_unavailable=sum(row["availability"] == "confirmed_unavailable" for row in players),
            uncertain=sum(row["availability"] == "uncertain" for row in players),
            availability_missing=sum(row["availability"] == "missing" for row in players),
        )
        stale_schedule = bool(pd.notna(schedule_at) and cutoff - schedule_at > pd.Timedelta(hours=self.schedule_max_hours))
        details = {
            "game_type": game.get("game_type") or "regular_season", "model_validation_scope": "regular_season",
            "schedule_at": _iso(schedule_at), "schedule_source": game.get("source"), "schedule_is_stale": stale_schedule,
            "data_cutoff_at": cutoff.isoformat(), "roster_missing_teams": missing_rosters,
            "teams": {str(team): values[3] for team, values in sides.items()}, "coverage": summary,
            "last_box_score_date": _iso(past.game_date.max()),
            "phase1_feature_run": _feature_run(view, game["game_id"], cutoff),
            "model_failure": model_failure,
            "models": {stat: {
                "name": bundle["configuration"]["model"], "version": bundle["version"],
                "trained_through": _iso(bundle["trained_through"]),
                "selected_through": _iso(bundle["selected_through"]), "feature_schema": FEATURE_SCHEMA,
            } for stat, bundle in models.items()},
        }
        input_hash = _digest({"game_id": game["game_id"], "tipoff": tipoff.isoformat(), "players": players,
                              "stale_schedule": stale_schedule, "missing_rosters": missing_rosters})
        return ForecastBatch(players, input_hash, details)
