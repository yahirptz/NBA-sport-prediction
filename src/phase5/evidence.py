"""Build bounded basketball evidence from one committed pregame read view."""

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil, floor, isfinite
from pathlib import Path
from sqlite3 import Error as SQLiteError
from time import perf_counter

import pandas as pd
from threadpoolctl import threadpool_limits

from src.phase1.pipeline import rows
from src.phase1.storage import ParquetStore, latest, timestamp, utc_now
from src.phase2.ledger import Ledger
from src.phase2.prediction import Predictor, _injuries, _roster
from src.phase3.distribution import OutcomeDistribution, history_from_view
from src.phase4.analysis import AnalysisStore
from src.phase42.config import IntelligenceSettings
from src.phase42.markets import SlateOddsStore
from src.phase42.service import IntelligenceStore
from src.phase42.slate import SlateLeg, combination_issues
from src.phase43.context import ContextResearch, _observed_before, _serializable
from src.phase43.odds import quote_state
from src.phase43.reports import condition_title
from src.phase46.failures import failure_path
from src.phase46.registry import registry_path
from src.phase5.final_prediction import (JOINT_SLOTS, combination_card, generate_joint_models, in_probability_range,
                                        joint_allowed, leg_allowed, order_joint_candidates, should_expand,
                                        validated_model)
from src.phase63.research import ResearchEvidence, add_player_evidence


VERSION = "phase63-evidence-1"
MODE_LIMITS = {"quick": 4, "deep": 8, "maximum": 14}
MAX_ITEMS = 12
INJURY_UNCERTAIN = {"questionable", "doubtful", "probable", "uncertain", "out", "confirmed_unavailable", "missing"}
FRESHNESS_HOURS = {"schedule": 24, "roster": 48, "injury": 24}
MODEL_ROLES = {"champion", "adaptive_champion", "validated_production", "frozen_reference"}
TOOLS = {
    "player_statistics": ("statistical", "offensive", "matchup"),
    "recent_hit_rates": ("statistical", "matchup", "skeptic"),
    "season_hit_rate": ("statistical", "matchup", "skeptic"),
    "opponent_defense": ("defensive", "matchup", "offensive"),
    "matchup_history": ("matchup", "defensive", "skeptic"),
    "teammate_absence": ("injury_rotation", "offensive", "skeptic"),
    "projected_minutes": ("statistical", "injury_rotation", "offensive", "skeptic"),
    "model_forecasts": ("statistical", "correlation", "skeptic", "head"),
    "joint_simulation": ("correlation", "statistical", "skeptic", "head"),
    "research_memory": ("memory", "skeptic", "head"),
    "court_zones": ("offensive", "defensive", "matchup"),
    "availability": ("injury_rotation", "offensive", "skeptic"),
    "opportunities": ("offensive", "defensive", "statistical", "injury_rotation"),
}
TEAM_MODEL_FIELDS = ("home_score", "away_score", "margin", "total")


def _id(*fields):
    return sha256(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _read(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def _clock(value):
    if value is None or pd.isna(value) or isinstance(value, str) and not value:
        return None
    try:
        at = pd.Timestamp(value)
        return at.tz_convert("UTC") if at.tzinfo is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _mode(value):
    value = value.casefold().split()[0] if value else ""
    if value not in MODE_LIMITS:
        raise ValueError("Choose Quick Analysis, Deep Research, or Maximum Research")
    return value


def eligible_slate(settings, *, now=None, game_id=None, game_ids=(), view=None):
    """Select all upcoming games on the current NBA slate or one requested matchup."""
    at = timestamp(now if now is not None else utc_now())
    view = view if view is not None else ParquetStore(settings.phase1.root).view()
    frame = view.read("games")
    if frame.empty:
        return []
    known = _observed_before(frame, at, ("retrieved_at",), ("published_at",))
    scheduled = latest(known, ["game_id"])
    games = [dict(row) for row in rows(scheduled) if row.get("status") == "scheduled"
             and _clock(row.get("tipoff_at")) and timestamp(row["tipoff_at"]) > at
             and not row.get("actual_tipoff_at")]
    games.sort(key=lambda row: (timestamp(row["tipoff_at"]), str(row["game_id"])))
    selected = {str(value) for value in game_ids}
    if game_id is not None:
        selected.add(str(game_id))
    if selected:
        return [game for game in games if str(game["game_id"]) in selected]
    if not games:
        return []
    zone = settings.phase1.timezone
    day = timestamp(games[0]["tipoff_at"]).tz_convert(zone).date()
    return [game for game in games if timestamp(game["tipoff_at"]).tz_convert(zone).date() == day]


def _freshness_status(observed, at, hours):
    return "missing" if observed is None else "stale" if at - observed > pd.Timedelta(hours=hours) else "fresh"


def evidence_freshness(settings, *, now=None, game_id=None, game_ids=(), view=None, games=None):
    """Report the existing schedule, roster and injury clock coverage before any refresh."""
    at = timestamp(now if now is not None else utc_now())
    view = view if view is not None else ParquetStore(settings.phase1.root).view()
    games = eligible_slate(settings, now=at, game_id=game_id, game_ids=game_ids, view=view) if games is None else games
    checks = view.read("schedule_checks")
    if not checks.empty and "count" in checks:
        checks = checks.loc[pd.to_numeric(checks["count"], errors="coerce").gt(0)]
    checks = _observed_before(checks, at, ("retrieved_at",)) if not checks.empty else checks
    by_game, needs = {}, set()
    for game in games:
        gid = str(game["game_id"])
        receipts = [_clock(game.get("retrieved_at"))]
        if not checks.empty:
            receipts += [_clock(value) for value in checks.loc[checks.season.eq(game["season"]), "retrieved_at"]]
        schedule_at = max((value for value in receipts if value is not None), default=None)
        schedule = _freshness_status(schedule_at, at, FRESHNESS_HOURS["schedule"])
        if schedule != "fresh":
            needs.add("schedule")
        rosters, injuries = {}, {}
        for side in ("away", "home"):
            team = game[f"{side}_team_id"]
            roster = _roster(view, team, game["season"], at)
            roster_at = _clock(roster["_known"].max()) if not roster.empty else None
            roster_status = _freshness_status(roster_at, at, FRESHNESS_HOURS["roster"])
            rosters[str(team)] = {"status": roster_status, "observed_at": roster_at, "players": len(roster)}
            if roster_status != "fresh":
                needs.add("rosters")
            _, published, submission = _injuries(view, gid, team, at, timestamp(game["tipoff_at"]))
            published = _clock(published)
            status = _freshness_status(published, at, FRESHNESS_HOURS["injury"])
            if submission == "not_yet_submitted":
                status = "not_submitted"
            if status != "fresh":
                needs.add("injuries")
            injuries[str(team)] = {"status": status, "published_at": published, "submitted": submission}
        by_game[gid] = {"schedule": {"status": schedule, "observed_at": schedule_at}, "rosters": rosters,
                        "injuries": injuries}
    return _serializable({"status": "refresh_considered" if needs else "fresh" if games else "no_upcoming_games",
                          "needs_refresh": sorted(needs), "by_game": by_game, "limits_hours": FRESHNESS_HOURS})


def _saved(store, game, at):
    tip = timestamp(game["tipoff_at"])
    for metadata in store.listing(game_id=game["game_id"], limit=16):
        cutoff = _clock(metadata.get("cutoff_at"))
        if not cutoff or cutoff > at or cutoff >= tip or _clock(metadata.get("tipoff_at")) != tip:
            continue
        record = store.get(metadata["snapshot_id"])
        if (not record or str(record.get("game", {}).get("game_id")) != str(game["game_id"])
                or _clock(record.get("game", {}).get("tipoff_at")) != tip):
            continue
        created = _clock(record.get("created_at")) or cutoff
        if cutoff <= created <= at and created < tip:
            return record
    return {}


def _player_menu(record, game, current, stats, *, preview=False):
    gid = str(game["game_id"])
    players = {row["player_id"]: row for row in record.get("players", ())}
    modeled = list(record.get("recommendations", ()))
    if not modeled and not preview:
        modeled = [row for player in players.values() for row in player.get("individual_predictions", ()) if row.get("eligible")]
    if preview:
        modeled = [{**row, "player_id": p["player_id"], "stat": row["target"], "validation_status": "frozen_reference"}
                   for p in players.values() if p.get("eligibility") == "eligible"
                   for row in p.get("predictions", ()) if row.get("kind") == "model"]
    available = {row["player_id"]: row.get("availability") for row in current if row.get("player_id")}
    selected = []
    for model in modeled:
        pid = model.get("player_id")
        player = players.get(pid, {})
        p = model.get("probability")
        if not player or not _number(p) or not .2 <= p <= .95 or model.get("eligible") is False:
            continue
        roster = stats.get(str(player.get("team_id")), {})
        availability = available.get(pid, player.get("availability_evidence") or player.get("availability"))
        flags = set(player.get("data_warnings") or ())
        if availability in {"out", "confirmed_unavailable"} or roster.get("status") in {"missing", "stale"}:
            continue
        support = model.get("sample_size") or player.get("historical_appearances") or player.get("donors", {}).get("own_games") or 0
        if support < 5 or "stale_player_history" in flags:
            continue
        try:
            leg = SlateLeg(gid, "player_prop", model["stat"], model["threshold"], model["operator"], pid, player["team_id"])
        except (KeyError, ValueError, TypeError):
            continue
        role = model.get("validation_status") or "experimental"
        caution = availability in INJURY_UNCERTAIN or availability is None
        marks = ["availability_uncertain"] if caution else []
        marks += ["model_is_experimental"] if role not in MODEL_ROLES else []
        group = "retained" if not marks else "research_only"
        context = player.get("context_features", {})
        minutes = player.get("minutes_source")
        if not minutes and _number(context.get("recent_minutes_mean_10")):
            minutes = {"expected": context["recent_minutes_mean_10"], "source": "Frozen predictor trailing minutes reference"}
        player = player | {"minutes_source": minutes, "availability": availability}
        selected.append({"kind": "player", "legs": [leg.to_dict()], "player": player, "model": model,
                         "rank": (int(role not in MODEL_ROLES), int(caution), abs(p - .65), -int(support)),
                         "support": support, "status": group, "reasons": marks,
                         "provenance": {"kind": "local_predictor_preview" if preview else "saved_player_forecast",
                                         "snapshot_id": record.get("snapshot_id"), "input_hash": record.get("input_hash"),
                                         "cutoff_at": record["cutoff_at"], "created_at": record.get("created_at", record["cutoff_at"]),
                                         "model_version": model.get("model_version")}})
    return sorted(selected, key=lambda row: row["rank"])


def _team_menu(record, game):
    if not record:
        return []
    summary = record.get("team_summary", {})
    outcomes = []
    gid = str(game["game_id"])
    for side in ("home", "away"):
        p = summary.get(f"{side}_win")
        if not _number(p) or not .2 <= p <= .95:
            continue
        leg = SlateLeg(gid, "moneyline", team_id=game[f"{side}_team_id"])
        from src.phase4.joint import _wilson

        samples = summary.get("samples")
        outcomes.append({"kind": "team", "legs": [leg.to_dict()], "model": {"probability": p,
                         "validation_status": summary.get("validation_status") or "experimental",
                         "model_version": summary.get("version"), "simulation_samples": samples,
                         "mc_interval": _wilson(p, samples) if isinstance(samples, int) and samples > 0 else None,
                         "assumptions": ["Paired team-score draws from the saved local score distribution."]},
                         "team_summary": summary, "status": "research_only", "reasons": ["team_model_experimental"],
                         "rank": (abs(.6 - p),),
                         "provenance": {"kind": "saved_team_forecast", "snapshot_id": record.get("snapshot_id"),
                                         "cutoff_at": record["cutoff_at"], "created_at": record["created_at"],
                                         "model_version": summary.get("version")}})
    return sorted(outcomes, key=lambda row: row["rank"])


def _joint_menu(models, games, at, analyses, teams, request, freshness, availability, odds):
    results, seen = [], set()
    for model, created_at in models:
        if not joint_allowed(model, request):
            continue
        gids = {str(value) for value in model.get("game_ids", ())}
        if not gids or not gids <= games.keys() or not (_clock(model.get("cutoff_at")) and _clock(model["cutoff_at"]) <= at):
            continue
        try:
            legs = [SlateLeg.parse(row).to_dict() for row in model["legs"]]
        except (KeyError, ValueError, TypeError):
            continue
        if (not 2 <= len(legs) <= 5 or {leg["game_id"] for leg in legs} != gids or combination_issues(legs, games)
                or any(not _clock(row.get("prediction_timestamp")) or not _clock(row.get("data_cutoff"))
                       or _clock(row["data_cutoff"]) > _clock(row["prediction_timestamp"])
                       or _clock(row["prediction_timestamp"]) > at
                       or _clock(row["prediction_timestamp"]) >= timestamp(games[leg["game_id"]]["tipoff_at"])
                       or _clock(row["tipoff_at"]) != timestamp(games[leg["game_id"]]["tipoff_at"])
                       for row, leg in zip(model["legs"], legs, strict=True))):
            continue
        identity = tuple(sorted(map(repr, (_expression(leg) for leg in legs))))
        if identity in seen:
            continue
        review = model.get("selection_review") or {}
        inputs = model.get("input_snapshots") or {}
        if not gids <= inputs.keys() or not _number(model.get("probability")):
            continue
        player_rows, team_rows = {}, {}
        for gid in sorted(gids):
            proof = inputs[gid]
            ts = proof.get("team_snapshot")
            ps = proof.get("player_snapshot")
            team_rows[gid] = teams.get(ts) if type(ts) is int else None
            player_rows[gid] = analyses.get(ps) if type(ps) is int else None
        if any(not row or str(row["game"]["game_id"]) != gid for gid, row in team_rows.items()):
            continue
        if any(leg["market_type"] == "player_prop" and (not player_rows.get(leg["game_id"]) or
               not any(p.get("player_id") == leg["player_id"] for p in player_rows[leg["game_id"]].get("players", ())))
               for leg in legs):
            continue
        if any(availability.get((leg["game_id"], leg["player_id"])) in {"out", "confirmed_unavailable"}
               for leg in legs if leg["player_id"]):
            continue
        flags = []
        if any(freshness["by_game"][gid]["schedule"]["status"] != "fresh" for gid in gids):
            flags.append("stale_schedule")
        if any(freshness["by_game"][leg["game_id"]][kind].get(str(leg["team_id"]), {}).get("status") != "fresh"
               for leg in legs if leg["player_id"] for kind in ("rosters", "injuries")):
            flags.append("stale_player_context")
        if any(availability.get((leg["game_id"], leg["player_id"])) in INJURY_UNCERTAIN
               for leg in legs if leg["player_id"]):
            flags.append("participation_uncertain")
        if flags:
            review = review | {"status": "abstained", "reasons": sorted(set(review.get("reasons", ())) | set(flags))}
        model = model | {"selection_review": review}
        if not joint_allowed(model, request):
            continue
        tipoffs = {gid: games[gid]["tipoff_at"] for gid in gids}
        if quote_state(model.get("market_quote"), at, tipoffs=tipoffs) != "current":
            try:
                quote = odds.exact(legs, at, tipoffs=tipoffs)
            except (KeyError, SQLiteError, TypeError, ValueError):
                quote = None
            if quote:
                model = model | {"market_quote": quote}
        seen.add(identity)
        results.append({"kind": "joint", "legs": legs, "model": model, "joint_players": player_rows, "joint_teams": team_rows,
                        "current_availability": availability, "status": "retained" if validated_model(model) else "research_only",
                        "reasons": list(review.get("reasons") or ([] if validated_model(model) else ["joint_model_experimental"])),
                        "provenance": {"kind": model.get("research_source", "saved_slate_simulation"), "input_snapshots": inputs,
                                      "cutoff_at": model["cutoff_at"], "created_at": created_at,
                                      "model_version": model.get("model_version")}})
    return order_joint_candidates(results, request)


def _expression(leg):
    """Deduplicate equivalent settled count events while retaining exact-line pushes."""
    item = SlateLeg.parse(leg)
    if item.stat == "minutes" or item.market_type != "player_prop":
        return item.event_key
    line = item.threshold
    if item.operator in {">", ">="}:
        win = floor(line) + 1 if item.operator == ">" else ceil(line)
        sign = "over"
    else:
        win = ceil(line) - 1 if item.operator == "<" else floor(line)
        sign = "under"
    push = line if line.is_integer() and item.operator in {">", "<"} else None
    return item.game_id, item.market_type, item.player_id, item.stat, sign, win, push


def _shortlist(groups, maximum, mode):
    chosen, seen = [], set()
    by_game = defaultdict(list)
    for row in groups["player"]:
        by_game[row["legs"][0]["game_id"]].append(row)
    # Cover player conditions across games before sampling more from a single game.
    team_games = defaultdict(list)
    for row in groups["team"]:
        team_games[row["legs"][0]["game_id"]].append(row)
    menus = {"player": [group[0] for group in by_game.values()],
             "team": [group[0] for group in team_games.values()],
             "joint": groups["joint"]}
    menus["player"] += sorted([row for group in by_game.values() for row in group[1:]], key=lambda row: row["rank"])
    joint_slots = min(JOINT_SLOTS[mode], len(menus["joint"]))
    team_slots = min(1 if mode == "quick" else 2, len(menus["team"]))
    tickets = {"joint": joint_slots, "player": maximum - team_slots - joint_slots, "team": team_slots}
    players = set()

    def register(row):
        identity = tuple(sorted(map(repr, (_expression(leg) for leg in row["legs"]))))
        units = {(leg["game_id"], leg["player_id"]) for leg in row["legs"] if leg["player_id"]}
        if identity in seen or len(chosen) >= maximum or (row["kind"] == "player" and units & players):
            return False
        seen.add(identity)
        if row["kind"] == "player":
            players.update(units)
        chosen.append(row)
        return True

    for kind, count in tickets.items():
        for row in menus[kind]:
            if count <= 0:
                break
            count -= register(row)
    for kind in ("player", "team", "joint"):
        for row in menus[kind]:
            if len(chosen) >= maximum:
                break
            register(row)
    return chosen


def _tool_for(claim):
    key = claim["key"]
    if key.startswith("last_") and key.removeprefix("last_").isdigit():
        return "recent_hit_rates"
    if key in {"current_season", "previous_season"}:
        return "season_hit_rate"
    if key in {"recent_workload", "career"}:
        return "player_statistics"
    if key.startswith(("without_teammate", "simultaneous_teammate")):
        return "teammate_absence"
    if key.startswith(("forecast_on_court:", "on_court:")):
        return "opportunities"
    if "zones" in key or key == "observed_defenders":
        return "court_zones"
    if key in {"official_reports", "player_availability", "lineup"}:
        return "availability"
    if key.startswith(("home_team_", "away_team_")) and (
            "allowed" in key or "defensive_rating" in key):
        return "opponent_defense"
    if "pace" in key or "offensive_rating" in key:
        return "opportunities"
    if key.startswith("thin:") or key in {"game_environment", "participation"}:
        return "matchup_history"
    return "matchup_history"


class _Packet:
    def __init__(self, cutoff):
        self.cutoff = cutoff
        self.evidence = {}
        self.observations = {}

    def add(self, candidate_id, key, label, text, tool, *, kind, value=None, provenance=None, stance=None):
        identity = _id(candidate_id, key)
        self.evidence[identity] = {"id": identity, "candidate_id": candidate_id, "label": label, "text": text,
                                   "tool": tool, "roles": TOOLS[tool], "kind": kind,
                                   "value": value, "provenance": provenance or {}, "stance": stance}
        return identity

    def context(self, candidate_id, result, game):
        allowed = {"pts_allowed", "reb_allowed", "ast_allowed", "fg3m_allowed", "fta_allowed", "pf", "blk",
                   "estimated_defensive_rating", "estimated_offensive_rating", "pace"}
        for claim in result["claims"]:
            name = claim["key"]
            if name.startswith(("home_team_", "away_team_")):
                side, metric = name.split("_team_", 1)
                if metric not in allowed:
                    continue
                if result["player"] and result["player"]["team_id"] == game[f"{side}_team_id"] and "allowed" in metric:
                    continue
            if name.startswith("thin:") and len(claim.get("observations", ())) > 12:
                continue
            # Keep traceable original identifiers and compact observations instead of expanded model payloads.
            refs = claim["observations"]
            for key in refs:
                item = result["observations"][key]
                if item.get("kind") not in {"model_estimate"}:
                    self.observations.setdefault(key, item)
            support = "supporting" if claim["id"] in result["supporting"] else (
                "contradicting" if claim["id"] in result["contradicting"] else None)
            statement = _compact_statement(claim)
            self.add(candidate_id, claim["id"], claim["label"], statement, _tool_for(claim),
                     kind=claim["validation_status"], value=claim["summary"],
                     provenance={"original_claim_id": claim["id"], "leg_id": result["condition"]["leg_id"],
                                 "observations": [ref for ref in refs if ref in self.observations],
                                 "source": claim["source"], "cutoff_at": claim["cutoff_at"],
                                 "method": claim["method"], "sample_test": claim.get("test")}, stance=support)

    def ids(self, candidate_id):
        return [key for key, item in self.evidence.items() if item["candidate_id"] == candidate_id]


def _compact_statement(claim):
    summary = claim["summary"]
    if claim["key"] == "recent_workload":
        measures = {"minutes": "minutes", "fga": "field-goal attempts", "fg3a": "three-point attempts",
                    "fta": "free-throw attempts", "ast": "assists"}
        figures = [f'{value:.1f} {name}' for key, name in measures.items()
                   if _number(value := summary.get("means", {}).get(key))]
        if figures:
            return f'{summary["sample_size"]} verified appearances averaged ' + ", ".join(figures) + "."
    if "zones" in claim["key"] and (zones := summary.get("zones")):
        ranked = sorted(zones, key=lambda key: zones[key]["attempts"], reverse=True)[:2]
        figures = [f'{zone} {zones[zone]["makes"]}/{zones[zone]["attempts"]}' for zone in ranked]
        return f'{summary["sample_size"]} covered games. Main locations by attempts were ' + " and ".join(figures) + "."
    return claim["statement"]


def _projection(value):
    if not isinstance(value, dict):
        return None
    expected = value.get("expected", value.get("mean"))
    if not _number(expected):
        return None
    lower, upper = value.get("lower"), value.get("upper")
    return {"expected": expected, "interval": [lower, upper] if _number(lower) and _number(upper) and lower <= upper else None}


class _Memory:
    def __init__(self, root, environment, at):
        self.at = at
        self.patterns = _read(failure_path(root, environment) / "summary.json")
        self.registry = _read(registry_path(root, environment))
        self.reliability = _read(Path(root) / "phase44" / environment / "reliability-1" / "summary.json")
        self.graded_files = sorted(
            (Path(root) / "phase45" / environment / "claims" / "evaluated").glob("*/*.json"),
            key=lambda item: item.stat().st_mtime_ns, reverse=True)[:32]
        self.ledger = Ledger(root, environment=environment)
        self.history = None

    def _available(self, row):
        return (at := _clock(row.get("generated_at") or row.get("evaluated_at"))) is not None and at <= self.at

    def calibration(self, packet, candidate_id, leg, version):
        if not self._available(self.registry):
            return
        entries = self.registry.get("categories", {}).get(leg["stat"], {}).get("models", ())
        for row in entries:
            if row.get("version") != version or not any(
                    scope.get("threshold") == leg["threshold"] and scope.get("operator") == leg["operator"]
                    for scope in row.get("supported_thresholds", ())):
                continue
            prospective = row.get("prospective") or {}
            if prospective.get("scored") and _number(prospective.get("brier")):
                packet.add(candidate_id, f'calibration:{leg["leg_id"]}', "Exact model calibration",
                           f'The matched model recorded Brier {prospective["brier"]:.3f} across '
                           f'{prospective["scored"]} scoreable forecasts from {prospective.get("dates", 0)} dates.',
                           "model_forecasts", kind=row["readiness"], value=prospective,
                           provenance={"version": version, "generated_at": self.registry["generated_at"]})
            break

    def add(self, packet, candidate_id, leg):
        target, player = leg["stat"], leg.get("player_id")
        from src.phase65.archive import DailyArchive
        from src.phase5.store import AnalysisStore
        from src.phase65.memory import lessons

        daily = DailyArchive(self.ledger.root, self.ledger.environment)
        try:
            examples = lessons(AnalysisStore(self.ledger.root, self.ledger.environment), [leg], now=self.at, limit=2)
            if not examples and daily.path.is_file():
                examples = daily.lessons([leg], now=self.at, limit=2)
        except (OSError, SQLiteError, ValueError, TypeError, KeyError):
            examples = []
        for lesson in examples:
            saved, result = lesson["leg"], lesson["result"]
            value = result.get("actual_value")
            if not _number(value) or saved["game_id"] == leg["game_id"]:
                continue
            status = result["status"]
            packet.add(candidate_id, f'daily-lesson:{lesson["forecast_id"]}:{saved["leg_id"]}',
                       "Verified daily research outcome",
                       f'The earlier {saved["stat"]} {saved["operator"]} {saved["threshold"]:g} condition was {status}. '
                       f'The verified result was {value:g}. This is one recorded outcome.',
                       "research_memory", kind="verified_prior_evaluation", value={"condition": saved, "result": result,
                           "review": lesson.get("review")}, provenance={"forecast_id": lesson["forecast_id"],
                           "evaluated_at": lesson["evaluated_at"], "model_version": lesson["model_version"]},
                       stance="contradicting" if status == "lost" else "supporting")
        if self._available(self.patterns):
            matching = [row for row in self.patterns.get("patterns", ()) if row["stat"] in {target, "minutes"}]
            for row in matching[:3]:
                if not _number(row.get("mean_residual")):
                    continue
                label = str(row["scope"]).replace("_", " ")
                packet.add(candidate_id, f'pattern:{row["id"]}', "Supported historical failure pattern",
                           f'{label.title()} had a measured {row["stat"]} residual of {row["mean_residual"]:+.2f} '
                           f'across {row["rows"]} records on {row["dates"]} dates.', "research_memory",
                           kind="reviewed_historical_pattern", value={"mean_residual": row["mean_residual"],
                               "sample_size": row["rows"], "dates": row["dates"], "scope": row["scope"]},
                           provenance={"pattern_id": row["id"], "supporting": row.get("supporting_observations", [])[:2],
                                       "counterexamples": row.get("counterexamples", [])[:2],
                                       "versions": row.get("affected_model_versions"), "resolution": row.get("resolution"),
                                       "generated_at": self.patterns["generated_at"]}, stance="contradicting")
        if not player:
            return
        if self._available(self.reliability):
            for row in [row for row in self.reliability.get("drift", []) if row.get("target") == target][:1]:
                status = str(row.get("status") or "unavailable").replace("_", " ")
                packet.add(candidate_id, "drift", "Saved drift assessment", f'The prior model drift check reported {status}.',
                           "research_memory", kind="observed_review", value={"status": status},
                           provenance={"version": row.get("model_version"), "generated_at": self.reliability["generated_at"]})
        if self.history is None:
            self.history = self.ledger.evaluations(official_only=True, model_only=True, since=(self.at - pd.Timedelta(days=45)).date())
        proven = [row for row in self.history if row["player_id"] == player and row["target"] == target
                  and _clock(row.get("evaluated_at")) and _clock(row["evaluated_at"]) <= self.at
                  and _clock(row.get("created_at")) and _clock(row.get("scheduled_tipoff_at"))
                  and _clock(row["created_at"]) < _clock(row["scheduled_tipoff_at"])
                  and str(row["game_id"]) != str(leg["game_id"])]
        for correct in (True, False):
            examples = [row for row in reversed(proven) if row.get("correct") == correct
                        and _number(row.get("actual_value")) and _number(row.get("probability"))]
            if examples:
                row = examples[0]
                word = "successful" if correct else "unsuccessful"
                packet.add(candidate_id, f'prior:{correct}', f'Prior {word} forecast',
                           f'The archived {word} forecast recorded {row["probability"]:.1%} and the verified value was '
                           f'{row["actual_value"]:g}.', "research_memory", kind="verified_prior_evaluation",
                           value={"probability": row["probability"], "actual": row["actual_value"],
                                  "evaluation_result": row.get("outcome"), "stat": target},
                           provenance={key: row.get(key) for key in ("game_id", "prediction_id", "snapshot_id", "model_version",
                                                                    "evaluated_at", "threshold", "operator", "box_revision")},
                           stance="supporting" if correct else "contradicting")
        for path in self.graded_files:
            report = _read(path)
            matches = [row for row in report.get("claims", ()) if row.get("player_id") == player
                       and row.get("metric") in {target, "minutes"} and row.get("outcome_status") == "verified"
                       and _number(row.get("actual")) and _number(row.get("expected"))]
            if matches and self._available(report):
                row = matches[0]
                packet.add(candidate_id, "old_claim", "Prior evaluated research expectation",
                           f'The archived {row["metric"]} expectation was {row["expected"]:.2f} and the verified '
                           f'value was {row["actual"]:.2f}.', "research_memory", kind="verified_prior_evaluation",
                           value={"expected": row["expected"], "actual": row["actual"], "metric": row["metric"]},
                           provenance={key: report.get(key) for key in ("report_id", "game_id", "box_revision", "evaluated_at")})
                break


def _save_expectation(packet, claims, candidate_id, game, player_id, metric, prediction, source, tool, *, team_id=None):
    if prediction is None:
        return
    expected, interval = prediction["expected"], prediction["interval"]
    label = metric.replace("_", " ").capitalize()
    text = f"Expected {label.lower()} is {expected:.2f}."
    if interval:
        text += f" The saved interval spans {interval[0]:.2f} to {interval[1]:.2f}."
    proof = {"source": source, "cutoff_at": packet.cutoff.isoformat()}
    evidence_id = packet.add(candidate_id, f"expected:{game}:{player_id}:{metric}", label, text, tool,
                             kind="statistical_projection", value=prediction, provenance=proof)
    subject = "game" if player_id is None else "player"
    kind = ("saved_team_projection" if subject == "game" else "experimental_derived_projection"
            if tool == "opportunities" else "saved_player_projection")
    claims.append({"id": evidence_id, "evidence_id": evidence_id, "evidence_refs": [evidence_id], "game_id": game,
                   "player_id": player_id, "team_id": team_id, "subject": subject, "evidence_kind": kind,
                   "metric": metric, "expected": expected, "interval": interval, "source": source,
                   "cutoff_at": packet.cutoff.isoformat()})


def _team_projection(leg, team, side):
    projections = (team or {}).get("projections", {})
    market = leg["market_type"]
    if market == "team_total":
        return _projection(projections.get(f"{side}_score"))
    if market == "game_total":
        return _projection(projections.get("total"))
    margin = _projection(projections.get("margin"))
    if margin is not None and side == "away":
        bounds = margin["interval"]
        return {"expected": -margin["expected"], "interval": [-bounds[1], -bounds[0]] if bounds else None}
    return margin


def _daily_trends(packet, candidate_id, leg, player, engine):
    context = player.get("context_features") or {}
    request = leg | {"opponent_id": player.get("opponent_id"), "home": player.get("home"),
                     "teammate_ids": context.get("confirmed_unavailable_teammate_ids", ())}
    try:
        research = engine.research(request)
    except (OSError, ValueError, TypeError, KeyError):
        return
    proof = {"cutoff_at": research["cutoff_at"], "version": research["version"],
             "player_id": player["player_id"], "source": "Verified NBA archival appearances"}
    for row in research.get("splits", ()):
        kind = {"season": "season_hit_rate", "previous_season": "season_hit_rate", "last_10": "recent_hit_rates",
                "last_20": "recent_hit_rates"}.get(row["key"])
        if kind and row.get("n"):
            packet.add(candidate_id, f'daily:{leg["leg_id"]}:{row["key"]}', row["label"],
                       f'This exact threshold hit in {row["hits"]} of {row["n"]} scored appearances. '
                       f'The observed average was {row["mean"]:.2f}.', kind,
                       kind="verified_historical_comparison", value=row, provenance=proof)
    transitions = [row for row in research.get("transitions", ()) if row.get("n")]
    if transitions:
        packet.add(candidate_id, f'daily:{leg["leg_id"]}:transitions', "Chronological threshold transitions",
                   "The archive includes both over and under sequences. Overlapping samples and holdout tests limit predictive use.",
                   "matchup_history", kind="verified_historical_comparison", value={"transitions": transitions,
                        "baseline": research["baseline"], "validation_note": research["validation_note"]},
                   provenance=proof, stance="contradicting")


def _capture(candidate, games, team_records, ctx, packet, memory, distribution, *, mode, quote_max_age=20, opportunity=None,
             daily_trends=None):
    legs = candidate["legs"]
    gids = sorted({leg["game_id"] for leg in legs})
    model = candidate["model"]
    model_number = model.get("probability")
    if not _number(model_number):
        raise ValueError("A saved statistical probability is required")
    candidate_id = _id(candidate["kind"], [leg["leg_id"] for leg in legs])
    provenance = candidate["provenance"]
    status = model.get("validation_status") or "experimental"
    n = model.get("simulation_samples")
    packet.add(candidate_id, "model", "Saved statistical probability",
               f"The statistical engine estimated {model_number:.1%} for the listed condition"
               f"{'s' if len(legs) > 1 else ''}.",
               "joint_simulation" if len(legs) > 1 else "model_forecasts", kind=status,
               value={field: model[field] for field in ("probability", "push_probability", "independence",
                       "cross_game_dependence_bounds", "mc_interval", "simulation_samples", "per_game",
                       "assumptions", "scope", "validation_status", "model_version", "selection_review")
                      if field in model},
               provenance=provenance)
    if model.get("assumptions"):
        packet.add(candidate_id, "assumptions", "Simulation assumptions", " ".join(map(str, model["assumptions"])),
                   "joint_simulation", kind="model_limitation", value={"assumptions": model["assumptions"]},
                   provenance=provenance, stance="contradicting")
    claims, titles, gaps, forecast_legs, details = [], [], [], [], []
    for index, leg in enumerate(legs):
        gid = leg["game_id"]
        game = games[gid]
        team = (candidate.get("joint_teams", {}).get(gid) or team_records.get(gid) or {}).get("team_summary")
        player = candidate.get("player")
        if not player and leg.get("player_id"):
            player = next((row for row in (candidate.get("joint_players", {}).get(gid) or {}).get("players", ())
                           if row["player_id"] == leg["player_id"]), None)
        display = leg | {"player_name": player.get("player_name") if player else None}
        side = next((side for side in ("home", "away") if game[f"{side}_team_id"] == leg.get("team_id")), None)
        if side:
            display["team"] = game[f"{side}_team"]
        titles.append(condition_title(display))
        leg_model = model["legs"][index] if candidate["kind"] == "joint" else model
        forecast_legs.append(leg | {key: leg_model[key] for key in ("probability", "model_version",
                             "data_cutoff", "prediction_timestamp", "validation_status") if key in leg_model})
        if candidate["kind"] == "joint":
            packet.add(candidate_id, f"leg:{index}", f"Saved condition probability for {titles[-1]}",
                       f'The linked engine marginal was {leg_model["probability"]:.1%}.', "joint_simulation",
                       kind=leg_model.get("validation_status", "experimental"),
                       value={key: leg_model.get(key) for key in ("probability", "model_version", "data_cutoff",
                                                                 "prediction_timestamp", "historical_support")},
                       provenance=provenance)
        historical = None
        if player and (not player.get("projections") or mode == "maximum") and distribution is not None:
            try:
                historical = distribution.forecast(player["player_id"], cutoff=ctx.cutoff,
                                                   context={"home": side == "home", "opponent_id": player["opponent_id"]})
                from src.phase4.analysis import _minutes
                if not player.get("projections"):
                    player = player | {"projections": {leg["stat"]: historical.summary(leg["stat"])},
                                       "minutes_source": _minutes(player, historical)}
            except (ValueError, KeyError):
                pass
        result = ctx.leg(game, leg, player=player, model=leg_model, team_forecast=team)
        if player:
            add_player_evidence(packet, candidate_id, gid, player, leg["stat"], opportunity)
            if daily_trends is not None:
                _daily_trends(packet, candidate_id, leg, player, daily_trends)
        packet.context(candidate_id, result, game)
        gaps.extend(result["gaps"])
        expected = (_projection(result["model"].get("projection")) if player
                    else _team_projection(leg, team, side))
        opponent = game["away_team"] if side == "home" else game["home_team"] if side == "away" else None
        availability = candidate.get("current_availability", {}).get((gid, leg.get("player_id")))
        availability = availability or leg_model.get("availability_evidence") or (player or {}).get("availability")
        details.append(leg | {key: leg_model.get(key) for key in ("probability", "push_probability", "model_version",
                       "historical_support", "data_cutoff", "prediction_timestamp", "validation_status")} |
                       {"player_name": display["player_name"], "team": display.get("team"),
                        "name": display["player_name"] or display.get("team") or f'{game["away_team"]} at {game["home_team"]}',
                        "opponent": opponent, "home_team": game["home_team"], "away_team": game["away_team"],
                        "home_team_id": game["home_team_id"], "away_team_id": game["away_team_id"],
                        "tipoff_at": game["tipoff_at"], "condition": titles[-1],
                        "availability": availability if player else None, "minutes": _projection(result["model"].get("minutes")),
                        "expected": expected["expected"] if expected else None, "interval": expected["interval"] if expected else None})
        if player:
            pid = player["player_id"]
            _availability_evidence(packet, candidate_id, result, player, gid)
            _alternative_models(packet, candidate_id, leg, leg_model, player, provenance)
            if historical is not None and mode == "maximum":
                _line_sensitivity(packet, candidate_id, leg, historical, provenance)
            _save_expectation(packet, claims, candidate_id, gid, pid, "minutes", _projection(result["model"].get("minutes")),
                              "Saved conditional playing-time estimate", "projected_minutes", team_id=player["team_id"])
            _save_expectation(packet, claims, candidate_id, gid, pid, leg["stat"], _projection(result["model"].get("projection")),
                              "Saved statistical distribution", "player_statistics", team_id=player["team_id"])
            if mode != "quick":
                projections = player.get("projections") or {}
                for metric in ("fga", "fg3a", "fta", "oreb", "dreb", "ast", "pts"):
                    if metric != leg["stat"]:
                        _save_expectation(packet, claims, candidate_id, gid, pid, metric,
                                          _projection(projections.get(metric)), "Saved workload distribution",
                                          "player_statistics", team_id=player["team_id"])
            for metric, point in result["context"].get("on_court_opportunities", {}).get("projections", {}).items():
                _save_expectation(packet, claims, candidate_id, gid, pid, metric, _projection(point),
                                  "Play-by-play event-rate estimate", "opportunities", team_id=player["team_id"])
        if team:
            for field in TEAM_MODEL_FIELDS:
                projection = team.get("projections", {}).get(field)
                _save_expectation(packet, claims, candidate_id, gid, None, field, _projection(projection),
                                  "Saved experimental team score distribution", "model_forecasts")
        memory.calibration(packet, candidate_id, leg, leg_model.get("model_version"))
        memory.add(packet, candidate_id, leg)
    if candidate["reasons"]:
        labels = [reason.replace("_", " ") for reason in candidate["reasons"]]
        packet.add(candidate_id, "review", "Research endorsement withheld", " · ".join(labels),
                   "model_forecasts", kind="selection_abstention", value={"reasons": candidate["reasons"]},
                   provenance=provenance, stance="contradicting")
    forecast = {"id": candidate_id, "legs": forecast_legs, "probability": model_number,
                "cutoff_at": packet.cutoff.isoformat(), "source_cutoff_at": provenance["cutoff_at"],
                "provenance": provenance, "validation_status": status, "paper_research": True,
                "selection_status": candidate["status"], "selection_reasons": candidate["reasons"]}
    combo = combination_card(candidate_id, model, details, at=packet.cutoff,
                             quote_max_age=quote_max_age) if candidate["kind"] == "joint" else None
    return {"id": candidate_id, "kind": candidate["kind"], "game_id": gids[0] if len(gids) == 1 else None,
            "game_ids": gids, "title": " · ".join(titles), "status": candidate["status"],
            "selection_reasons": candidate["reasons"], "validation_status": status, "probability": model_number,
            "model_version": provenance.get("model_version"), "simulation_samples": n,
            "support": candidate.get("support"), "provenance": provenance,
            "condition_titles": titles, "legs": legs, "condition_details": details, "combination": combo,
            "evidence_ids": packet.ids(candidate_id),
            "supporting_evidence": [key for key in packet.ids(candidate_id) if packet.evidence[key]["stance"] == "supporting"],
            "contradicting_evidence": [key for key in packet.ids(candidate_id) if packet.evidence[key]["stance"] == "contradicting"],
            "missing_information": list(dict.fromkeys(gaps)),
            "settlement": {"forecast": forecast, "expectations": list({item["id"]: item for item in claims}.values())}}


def _availability_evidence(packet, candidate_id, result, player, gid):
    seen = result["context"].get("official_availability") or []
    for row in seen:
        if row.get("player_id") != player["player_id"] and (row.get("team_id") != player["team_id"]
                or row.get("availability") not in INJURY_UNCERTAIN or not row.get("player_id")):
            continue
        status = row.get("status") or str(row.get("availability") or "unreported").replace("_", " ")
        name = row.get("player_name") or "The player"
        published = row.get("published_at")
        packet.add(candidate_id, f'availability:{gid}:{row.get("player_id")}', "Saved team injury report",
                   f"{name} was listed as {status}.", "availability", kind="observed",
                   value={"availability": row.get("availability"), "designation": status},
                   provenance={"source": row.get("source"), "published_at": published,
                               "retrieved_at": row.get("retrieved_at"), "game_id": gid,
                               "player_id": row.get("player_id")},
                   stance="contradicting" if row.get("player_id") == player["player_id"]
                   and row.get("availability") in INJURY_UNCERTAIN else None)


def _alternative_models(packet, candidate_id, leg, model, player, proof):
    comparisons = [row for row in player.get("individual_predictions", ()) if
                   row.get("model_version") != model.get("model_version") and row.get("stat") == leg["stat"]
                   and row.get("operator") == leg["operator"] and row.get("threshold") == leg["threshold"]
                   and _number(row.get("probability"))]
    for row in comparisons[:2]:
        status = row.get("validation_status") or "experimental"
        packet.add(candidate_id, f'challenger:{leg["leg_id"]}:{row.get("model_version")}', "Exact-line comparison model",
                   f'The {status.replace("_", " ")} alternative saved {row["probability"]:.1%} for this exact condition.',
                   "model_forecasts", kind=status, value={"probability": row["probability"]},
                   provenance=proof | {"model_version": row.get("model_version"), "model_cutoff_at": row.get("cutoff_at")})


def _line_sensitivity(packet, candidate_id, leg, forecast, provenance):
    estimates = []
    for line in (leg["threshold"] - 1, leg["threshold"] + 1):
        if line < 0:
            continue
        try:
            estimate = forecast.threshold(leg["stat"], line, leg["operator"])
        except ValueError:
            continue
        estimates.append({"threshold": line, "probability": estimate["probability"]})
    if estimates:
        motion = " and ".join(f'{row["threshold"]:g} gives {row["probability"]:.1%}' for row in estimates)
        packet.add(candidate_id, f'sensitivity:{leg["leg_id"]}', "Nearby threshold sensitivity",
                   f'In the historical draw distribution, {motion}.', "model_forecasts", kind="experimental",
                   value={"estimates": estimates, "own_appearances": forecast.own_games,
                          "pooled_appearances": forecast.pooled_games},
                   provenance=provenance | {"method": "Weighted observed box score donors", "cutoff_at": forecast.cutoff})


def prepare_evidence(settings, *, mode="deep", game_id=None, game_ids=(), request=None, now=None, view=None, cancelled=None):
    """Prepare one chronological, replayable evidence packet. No provider or model service calls."""
    started = perf_counter()
    at = timestamp(now if now is not None else utc_now())
    mode = _mode(mode)
    request = request or {}
    stopped = cancelled or (lambda: False)
    root, env = settings.phase1.root, settings.environment
    view = view if view is not None else ParquetStore(root).view()
    game_rows = eligible_slate(settings, now=at, game_id=game_id, game_ids=game_ids, view=view)
    freshness = evidence_freshness(settings, now=at, view=view, games=game_rows)
    games = {str(game["game_id"]): game for game in game_rows}
    analyses, intelligence = AnalysisStore(root, env), IntelligenceStore(root, env)
    ctx = ContextResearch(view, at, recorded_at=at)
    memory = _Memory(root, env, at)
    predictor = Predictor(settings.model_directory, targets=settings.targets)
    feed = intelligence.slate()
    config = IntelligenceSettings.load(getattr(settings, "intelligence_config", Path("phase42.toml")))
    odds = SlateOddsStore(root, environment=env)
    coverage, groups = {}, defaultdict(list)
    # Read archived forecasts before starting calculations, so all roles use exactly
    # the same saved cutoff/identity proofs even if the worker commits a new window.
    archived = {gid: _saved(analyses, game, at) for gid, game in games.items()}
    teams = {gid: _saved(intelligence, game, at) for gid, game in games.items()}
    group_states = {}
    player_sources = {}
    availability = {}
    packet = _Packet(at)
    research = []
    # Keep CPU free for the independent game-aware worker.
    with threadpool_limits(limits=2):
        for gid, game in games.items():
            if stopped():
                break
            record = archived[gid]
            preview = False
            failure = None
            if not record:
                try:
                    batch = predictor.build(view, game, at)
                    created = timestamp(utc_now()) if now is None else at
                    if created >= timestamp(game["tipoff_at"]):
                        raise ValueError("The game reached tipoff before the local model result was available")
                    record = {"players": batch.players, "input_hash": batch.input_hash, "cutoff_at": at.isoformat(),
                              "created_at": created.isoformat()}
                    preview = True
                except (OSError, ValueError, KeyError) as error:
                    failure = str(error)
            reports = ctx._availability(game)
            availability.update({(gid, row["player_id"]): row["availability"] for row in reports if row.get("player_id")})
            player_candidates = [row for row in _player_menu(record, game, reports, freshness["by_game"][gid]["rosters"], preview=preview)
                                 if leg_allowed(row["legs"][0], request) and in_probability_range(row["model"]["probability"], request)
                                 and (request.get("include_experimental", True) or row["model"].get("validation_status") in MODEL_ROLES)]
            team_candidates = [row for row in _team_menu(teams[gid], game) if leg_allowed(row["legs"][0], request)
                               and in_probability_range(row["model"]["probability"], request)
                               and (request.get("include_experimental", True) or row["model"].get("validation_status") in MODEL_ROLES)]
            groups["player"].extend(player_candidates)
            groups["team"].extend(team_candidates)
            coverage[gid] = {"player_forecast": "preview" if preview else "saved" if record else "unavailable",
                             "player_snapshot": record.get("snapshot_id"), "team_snapshot": teams[gid].get("snapshot_id"),
                             "input_hash": record.get("input_hash", record.get("phase2_input_hash")),
                             "eligible_player_conditions": len(player_candidates), "team_conditions": len(team_candidates),
                             "forecast_failure": failure}
            player_sources[gid] = record
            rosters = [row for team in (game["away_team_id"], game["home_team_id"])
                       for row in rows(_roster(view, team, game["season"], at))]
            group_states[gid] = {"rosters": [{key: row.get(key) for key in ("player_id", "player_name", "team_id",
                                "position", "snapshot_id", "retrieved_at")} for row in rosters],
                                 "injuries": reports, "pregame_lineup": ctx._pregame_lineup(game)}
        feed_time = _clock(feed.get("at"))
        saved_models = [(model, feed["at"]) for section in ("market_candidates", "candidates")
                        for model in feed.get(section, ())] if feed_time and feed_time <= at else []
        if not stopped():
            groups["joint"] = _joint_menu(saved_models, games, at, analyses, intelligence, request, freshness, availability, odds)
            if should_expand(groups["joint"], request, mode):
                generated = generate_joint_models(view, games, archived, teams, request, at=at, config=config, cancelled=stopped)
                groups["joint"] = _joint_menu([*saved_models, *((model, at.isoformat()) for model in generated)], games, at,
                                              analyses, intelligence, request, freshness, availability, odds)
        chosen = _shortlist(groups, MODE_LIMITS[mode], mode)
        needs_distribution = mode == "maximum" or any(row["kind"] == "player" and not row["player"].get("projections")
                                                        for row in chosen)
        distribution = None
        if needs_distribution and not stopped():
            try:
                distribution = OutcomeDistribution.fit(history_from_view(view, at), cutoff=at)
            except (OSError, ValueError):
                pass
        skipped = []
        opportunity = ResearchEvidence(settings, view, at, games, player_sources, group_states) if chosen else None
        daily_trends = None
        if chosen and request.get("daily_research"):
            from src.phase65.trends import TrendEngine

            daily_trends = TrendEngine(view, as_of=at)
        for candidate in chosen:
            if stopped():
                break
            try:
                research.append(_capture(candidate, games, teams, ctx, packet, memory, distribution, mode=mode,
                                         quote_max_age=config.quote_max_age_minutes, opportunity=opportunity,
                                         daily_trends=daily_trends))
            except (KeyError, ValueError, TypeError) as error:
                skipped.append({"game_ids": sorted({leg["game_id"] for leg in candidate["legs"]}),
                                "kind": candidate["kind"], "reason": str(error)})
    selected_ids = {item["id"] for item in research}
    evidence = {key: row for key, row in packet.evidence.items() if row["candidate_id"] in selected_ids}
    referenced = {ref for row in evidence.values() for ref in row["provenance"].get("observations", ())}
    latest_commit = [item.name for item in getattr(view, "commits", ())][-1:]
    metrics = {"eligible_games": len(games), "examined_games": len(coverage), "screened_candidates": sum(map(len, groups.values())),
               "candidate_pool": {key: len(groups[key]) for key in ("player", "team", "joint")},
               "shortlisted_candidates": len(research), "available_evidence": len(evidence),
               "selection_abstentions": sum(row["status"] == "research_only" for row in research),
               "external_data_requests": 0, "seconds": perf_counter() - started}
    identity = _id(VERSION, mode, at.isoformat(), list(games), latest_commit, coverage, request)
    return _serializable({"version": VERSION, "id": identity, "mode": mode, "environment": env, "cutoff_at": at.isoformat(),
                          "timezone": str(settings.phase1.timezone),
                          "data_snapshot": {"last_commits": latest_commit, "schedule_game_ids": list(games)},
                          "games": [game | {"id": gid, "coverage": coverage.get(gid), "pregame": group_states.get(gid)}
                                    for gid, game in games.items()],
                          "candidates": research, "freshness": freshness, "metrics": metrics, "skipped": skipped,
                          "evidence": evidence, "observations": {key: packet.observations[key] for key in sorted(referenced)},
                          "interrupted": stopped(), "sampling_note": "Recent windows overlap and describe earlier games."})


class ResearchTools:
    """Serve prepared evidence only. Tools accept a known candidate and a fixed calculation name."""

    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.candidates = {row["id"]: frozenset(row["evidence_ids"]) for row in snapshot["candidates"]}
        self._results = {}

    def call(self, name, arguments):
        if name not in TOOLS:
            raise ValueError("This research tool is not available")
        if not isinstance(arguments, dict) or set(arguments) != {"candidate_id"} or not isinstance(arguments["candidate_id"], str):
            raise ValueError("Provide one authorized candidate_id")
        candidate = arguments["candidate_id"]
        if candidate not in self.candidates:
            raise ValueError("That candidate is outside the evidence snapshot")
        key = name, candidate
        if key not in self._results:
            related = self.candidates[candidate]
            matches = [dict(item) for evidence_id, item in self.snapshot["evidence"].items()
                       if evidence_id in related and item["tool"] == name][:MAX_ITEMS]
            compact = [{field: row[field] for field in ("id", "label", "text", "kind", "stance")} for row in matches]
            self._results[key] = {"tool": name, "candidate_id": candidate,
                                  "evidence_ids": [item["id"] for item in matches], "evidence": compact,
                                  "availability": "available" if compact else "unavailable"}
        return deepcopy(self._results[key])
