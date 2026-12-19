"""Register pregame AI research and evaluate it from committed NBA box revisions."""

from collections import Counter
from hashlib import sha256
from math import isfinite
from numbers import Real

import pandas as pd

from src.phase1.pipeline import rows
from src.phase1.storage import timestamp, utc_now
from src.phase2.ledger import _json
from src.phase42.ledger import _result as settle_leg
from src.phase42.ledger import _score as box_score
from src.phase42.slate import PLAYER_STATS, SlateLeg, combination_issues, player_value
from src.phase45.claims import FIELDS
from src.phase45.store import CHECKS, read_saved
from src.phase5.store import AnalysisStore

GAME_METRICS = {"home_score", "away_score", "margin", "total"}
TEAM_IDS = ("home_team_id", "away_team_id")
SCHEDULE_VOIDS = {"actual_tipoff_preceded_publication", "canceled", "postponed", "game_identity_or_date_changed"}


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _digest(value):
    return sha256(_json(value, canonical=True).encode()).hexdigest()


def _stamp(value):
    return timestamp(value).isoformat(timespec="microseconds")


def _before(row, members, games, published):
    if not members or any(game not in games for game in members):
        return "game_not_in_analysis"
    try:
        if timestamp(row["cutoff_at"]) > published:
            return "future_evidence"
        if any(published >= timestamp(games[game]["tipoff_at"]) for game in members):
            return "published_at_or_after_scheduled_tipoff"
        if any(games[game].get("actual_tipoff_at") and published >= timestamp(games[game]["actual_tipoff_at"])
               for game in members):
            return "published_at_or_after_actual_tipoff"
    except (KeyError, TypeError, ValueError):
        return "unverified_cutoff_or_tipoff"
    return None


def _forecast(row, games, published):
    if not _number(row.get("probability")) or not 0 <= row["probability"] <= 1:
        return None, "unverified_probability"
    try:
        from src.phase5.final_prediction import coherent_probability

        legs = [SlateLeg.parse(leg) for leg in row["legs"]]
        members = {leg.game_id for leg in legs}
        if reason := _before(row, members, games, published):
            return None, reason
        if any(leg.team_id is not None and leg.team_id not in [games[leg.game_id][key] for key in TEAM_IDS] for leg in legs):
            return None, "team_not_in_game"
        if not 1 <= len(legs) <= 5 or len(legs) > 1 and combination_issues(legs, games):
            return None, "invalid_combination"
        if len(legs) > 1 and not coherent_probability(row, require_marginals=False):
            return None, "incoherent_joint_probability"
        card = row.get("consolidated_prediction")
        if card and (card.get("id") != row.get("id") or card.get("probability") != row["probability"]
                     or [SlateLeg.parse(leg) for leg in card["legs"]] != legs
                     or [leg.get("probability") for leg in card["legs"]] != [leg.get("probability") for leg in row["legs"]]
                     or not coherent_probability(card, require_marginals=False)):
            return None, "displayed_forecast_mismatch"
        for leg in row["legs"]:
            for clock in ("cutoff_at", "data_cutoff", "prediction_timestamp"):
                if leg.get(clock) and timestamp(leg[clock]) > published:
                    return None, "future_evidence"
    except (KeyError, TypeError, ValueError):
        return None, "invalid_statistical_condition"
    key = _digest(sorted(leg.leg_id for leg in legs))
    canonical = [original | leg.to_dict() for original, leg in zip(row["legs"], legs, strict=True)]
    return row | {"key": key, "id": row.get("id") or key[:24], "legs": canonical, "game_ids": sorted(members)}, None


def _expectation(row, games, published):
    game = str(row.get("game_id") or "")
    if reason := _before(row, {game}, games, published):
        return None, reason
    metric, subject = row.get("metric"), row.get("subject")
    kind = row.get("evidence_kind")
    player = row.get("player_id")
    if not _number(row.get("expected")) or not row.get("evidence_refs"):
        return None, "unverified_measurement_or_evidence"
    if subject == "game":
        if metric not in GAME_METRICS or kind != "saved_team_projection":
            return None, "unsupported_game_expectation"
        player = None
    elif subject == "player":
        if not isinstance(player, int) or isinstance(player, bool) or player <= 0:
            return None, "invalid_player_expectation"
        supported = (kind == "experimental_derived_projection" and metric in FIELDS or
                     kind == "saved_player_projection" and metric in PLAYER_STATS)
        if not supported:
            return None, "unsupported_player_expectation"
        if row.get("team_id") is not None and row["team_id"] not in [games[game][key] for key in TEAM_IDS]:
            return None, "team_not_in_game"
    else:
        return None, "unsupported_expectation_subject"
    bounds = row.get("interval")
    if bounds is not None and (not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or
                               not all(map(_number, bounds)) or bounds[0] > bounds[1]):
        return None, "invalid_prediction_interval"
    key = _digest((game, subject, player, metric, kind))
    return row | {"id": row.get("id") or key[:24], "key": key, "game_id": game, "player_id": player}, None


def publication_at(games, forecasts, expectations, published_at):
    """Freeze the subset of final report conditions genuinely published pregame."""
    published = timestamp(published_at)
    if isinstance(games, dict):
        games = games.values()
    slate = {str(game["game_id"]): dict(game) for game in games}
    result = {"published_at": _stamp(published), "games": slate, "excluded": []}
    for section, records, register in (("forecasts", forecasts, _forecast), ("expectations", expectations, _expectation)):
        selected = {}
        for row in records:
            accepted, reason = register(row, slate, published)
            if accepted and accepted["key"] in selected:
                prior = selected[accepted["key"]]
                order = {None: 0, "alternative": 1, "primary": 2}
                rank = lambda item: (order.get(item.get("selection_role"), 0), timestamp(item["cutoff_at"]))
                if rank(accepted) > rank(prior):
                    retained = prior
                    selected[accepted["key"]] = accepted
                else:
                    retained = accepted
                result["excluded"].append({"section": section, "reason": "duplicate_scope", "original": retained})
            elif accepted:
                selected[accepted["key"]] = accepted
            else:
                result["excluded"].append({"section": section, "reason": reason, "original": row})
        result[section] = list(selected.values())
    return result


def _visible(view, table, ids, at, *, time="retrieved_at"):
    frame = view.read(table)
    if frame.empty or time not in frame:
        return []
    frame = frame.loc[frame.game_id.astype(str).isin(ids)].copy()
    if frame.empty:
        return []
    times = frame[time].astype("string")
    explicit = times.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    frame["_known"] = pd.to_datetime(times.where(explicit), utc=True, format="mixed", errors="coerce")
    return rows(frame.loc[frame._known.le(at)].sort_values("_known", kind="stable").drop(columns="_known"))


def _outcomes(view, versions, at, *, include_derived):
    # Scope arrays to analysis games and complete version receipts. Phase 1
    # verifies a final's identities, completeness and consistency before commit.
    if not versions:
        return {}, {}
    boxes = {}
    coordinates = {(identity, row["revision"]) for identity, row in versions.items()}
    for name in ("players", "teams"):
        by_game = {}
        frame = view.read(name)
        if not frame.empty:
            keys = pd.DataFrame(coordinates, columns=["game_id", "revision"])
            selected = frame.merge(keys, on=["game_id", "revision"], how="inner", validate="m:1")
            for row in rows(selected):
                by_game.setdefault(row["game_id"], []).append(row)
        boxes[name] = by_game
    evidence = {}
    if include_derived:
        derived, _ = read_saved(view, cutoff=at)
        if not derived.empty:
            keys = pd.DataFrame(coordinates, columns=["game_id", "box_revision"])
            selected = derived.merge(keys, on=["game_id", "box_revision"], how="inner", validate="m:1")
            for row in rows(selected):
                evidence.setdefault(row["game_id"], {})[row["player_id"]] = row
    return boxes, evidence


def _void_reason(original, at, schedule):
    if not schedule:
        return None
    schedule_status = schedule.get("status")
    actual = schedule.get("actual_tipoff_at")
    changed = any(schedule.get(key) != original.get(key) for key in TEAM_IDS)
    dates = set()
    if schedule.get("tipoff_at") and original.get("tipoff_at"):
        dates = {timestamp(item).tz_convert("America/Chicago").date() for item in
                 (schedule["tipoff_at"], original["tipoff_at"])}
    if actual and timestamp(actual) <= at:
        return "actual_tipoff_preceded_publication"
    if schedule_status in {"canceled", "postponed"}:
        return schedule_status
    return "game_identity_or_date_changed" if changed or len(dates) > 1 else None


def _observed_game(original, at, schedule, version, boxes, derived):
    game = str(original["game_id"])
    if not schedule:
        return {"status": "pending"}
    if reason := _void_reason(original, at, schedule):
        return {"status": "void", "reason": reason}
    if schedule.get("status") != "final" or not version:
        return {"status": "pending"}
    end = schedule.get("completed_at") or schedule.get("actual_tipoff_at") or schedule.get("tipoff_at")
    if not end or timestamp(version["retrieved_at"]) < timestamp(end):
        return {"status": "pending", "reason": "verified_postgame_box_unavailable"}
    teams = boxes.get("teams", {}).get(game, [])
    players = boxes.get("players", {}).get(game, [])
    if not teams or not players or len(players) != len({row.get("player_id") for row in players}):
        return {"status": "pending", "reason": "verified_complete_box_unavailable"}
    try:
        score = box_score(teams, schedule)
    except (KeyError, TypeError, ValueError):
        return {"status": "pending", "reason": "verified_team_score_unavailable"}
    if not score:
        return {"status": "pending", "reason": "verified_team_score_unavailable"}
    return {"status": "final", "box_revision": version["revision"], "observed_at": version["retrieved_at"],
            "score": score, "players": {row["player_id"]: row for row in players},
            "schedule": schedule, "derived": derived.get(game, {})}


def _condition(old, observations):
    legs = []
    for item in old["legs"]:
        game = observations[item["game_id"]]
        if game["status"] == "final":
            result = settle_leg(SlateLeg.parse(item), game["players"], game["score"], game["schedule"])
            if result["status"] == "pending":
                result["status"] = "unavailable"
            result |= {"box_revision": game["box_revision"], "observed_at": game["observed_at"]}
        else:
            result = {key: value for key, value in game.items() if key in {"status", "reason"}}
        legs.append(item | result)
    statuses = {row["status"] for row in legs}
    if "pending" in statuses:
        status = "pending" if len(statuses) == 1 else "partial"
    else:
        status = next(test for test in ("unavailable", "void", "lost", "push", "won") if test in statuses)
    outcome = int(status == "won") if statuses <= {"won", "lost"} else None
    return old | {"legs": legs, "status": status, "outcome": outcome, "leg_counts": dict(Counter(row["status"] for row in legs)),
                  "exact_outcome": outcome}


def _game_context(observation, participants):
    if observation.get("status") != "final":
        return {"status": observation.get("status"), "reason": observation.get("reason")}
    home, away = observation["score"]
    fields = ("played", "starter", "minutes", "pts", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm",
              "reb", "oreb", "dreb", "ast", "pf", "tov", "usage_pct")
    selected = {str(player): {name: row[name] for name in fields if row.get(name) is not None}
                for player, row in observation["players"].items() if player in participants}
    return {"status": "final", "box_revision": observation["box_revision"], "observed_at": observation["observed_at"],
            "home_score": home, "away_score": away, "total": home + away, "margin": home - away,
            "overtime_periods": observation.get("schedule", {}).get("overtime_periods"), "players": selected}


def _measurement(old, observation):
    blank = {"actual": None, "actual_minus_expected": None, "within_saved_interval": None}
    if observation["status"] != "final":
        return old | blank | {key: value for key, value in observation.items() if key in {"status", "reason"}}
    base = old | blank | {"box_revision": observation["box_revision"], "observed_at": observation["observed_at"]}
    metric = old["metric"]
    source = None
    if old["subject"] == "game":
        home, away = observation["score"]
        actual = {"home_score": home, "away_score": away, "total": home + away, "margin": home - away}[metric]
    else:
        player = observation["players"].get(old["player_id"], {})
        if not player or old.get("team_id") is not None and player.get("team_id") != old["team_id"]:
            return base | {"status": "unavailable", "reason": "verified_player_box_unavailable"}
        if player.get("played") is False:
            return base | {"status": "void", "reason": "verified_non_participation"}
        if player.get("played") is not True:
            return base | {"status": "unavailable", "reason": "verified_participation_unavailable"}
        if old["evidence_kind"] == "experimental_derived_projection":
            source = observation["derived"].get(old["player_id"], {})
            actual = source.get(metric)
        else:
            actual = player_value(metric, player)
    if not _number(actual):
        return base | {"status": "unavailable", "reason": "actual_measurement_not_yet_available"}
    bounds = old.get("interval")
    result = base | {"status": "verified", "actual": actual, "actual_minus_expected": actual - old["expected"],
                     "within_saved_interval": bounds[0] <= actual <= bounds[1] if bounds else None}
    return result | {"opportunity_batch": source["batch_id"]} if source and source.get("batch_id") else result


def _previous_voids(previous):
    expected = previous.get("expectations", ())
    legs = [leg for row in previous.get("forecasts", ()) for leg in row["legs"]]
    return {row["game_id"]: {"status": "void", "reason": row["reason"]} for row in (*expected, *legs)
            if row.get("status") == "void" and row.get("reason") in SCHEDULE_VOIDS}


def _sources(entry, games, schedules, versions, advanced, previous):
    """Identify changed forecasts without opening the large historical box tables."""
    schedule_fields = ("status", "tipoff_at", "actual_tipoff_at", "completed_at", *TEAM_IDS)
    published = timestamp(entry["published_at"])
    voids = _previous_voids(previous)
    records = {}
    for gid in sorted(games):
        schedule = schedules.get(gid, {})
        reason = voids.get(gid, {}).get("reason") or _void_reason(entry["games"][gid], published, schedule)
        records[gid] = {"void": reason} if reason else {
            "schedule": {key: schedule.get(key) for key in schedule_fields},
            "box": (versions.get(gid) or {}).get("revision"),
            "opportunity_batch": (advanced.get(gid) or {}).get("batch_id"),
        }
    return _digest(records)


def refresh_settlements(settings, view, now=None):
    """Append result revisions using one shared view. No model, transport or live collector is used."""
    at = timestamp(now or utc_now())
    store = AnalysisStore(settings.phase1.root, settings.environment)
    publications = store.publications()
    loaded = set()
    work = []
    for run_id, entry in publications:
        games = {game for forecast in entry["forecasts"] for game in forecast["game_ids"]}
        games.update(row["game_id"] for row in entry["expectations"])
        if games:
            loaded.update(games)
            work.append((run_id, entry, games))
    if not work:
        return {"runs": 0, "updated": 0}
    schedules = {str(row["game_id"]): row for row in _visible(view, "games", loaded, at)}
    versions = {str(row["game_id"]): row for row in _visible(view, "box_versions", loaded, at)}
    derived_games = {row["game_id"] for _, entry, _ in work for row in entry["expectations"]
                     if row["evidence_kind"] == "experimental_derived_projection"}
    advanced = {str(row["game_id"]): row for row in _visible(view, CHECKS, derived_games, at, time="derived_at")
                } if derived_games else {}
    changed = []
    for identity, entry, games in work:
        previous = store.grades(identity, latest=True) or {}
        source_revision = _sources(entry, games, schedules, versions, advanced, previous)
        if previous.get("source_revision") != source_revision:
            changed.append((identity, entry, games, source_revision, previous))
    if not changed:
        return {"runs": len(work), "updated": 0}
    updated_games = {gid for _, _, members, _, _ in changed for gid in members}
    boxes, derived = _outcomes(view, {gid: versions[gid] for gid in updated_games & versions.keys()}, at,
                               include_derived=bool(updated_games & derived_games))
    written = 0
    for identity, entry, games, source_revision, previous in changed:
        published = timestamp(entry["published_at"])
        observed = {game: _observed_game(entry["games"][game], published, schedules.get(game),
                                         versions.get(game), boxes, derived) for game in games}
        observed.update(_previous_voids(previous))
        conditions = [_condition(case, observed) for case in entry["forecasts"]]
        claims = [_measurement(case, observed[case["game_id"]]) for case in entry["expectations"]]
        players = {}
        for row in [*(leg for case in conditions for leg in case["legs"]), *claims]:
            if row.get("player_id") is not None:
                players.setdefault(row["game_id"], set()).add(row["player_id"])
        for case in conditions:
            for claim in case.get("analyst_claims", ()):
                proof, value = claim.get("provenance") or {}, claim.get("value")
                gid, player = proof.get("game_id"), proof.get("player_id")
                if (gid in case["game_ids"] and _number(player) and int(player) == player
                        and isinstance(value, dict) and value.get("availability")):
                    players.setdefault(gid, set()).add(int(player))
        outcomes = {"forecasts": conditions, "expectations": claims}
        context = {gid: _game_context(observation, players.get(gid, ())) for gid, observation in observed.items()}
        revision = _digest((source_revision, outcomes))
        totals = {section: dict(Counter(case["status"] for case in items)) for section, items in outcomes.items()}
        written += store.append_grade(identity, revision, outcomes | {"game_context": context, "version": revision, "evaluated_at": _stamp(at),
                                                                      "source_revision": source_revision, "summary": totals})
    return {"runs": len(work), "updated": written}
