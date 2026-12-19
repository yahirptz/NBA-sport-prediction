"""Build analyst receipts and deterministic postgame reviews from immutable AI records."""

from collections import Counter, defaultdict
from math import isfinite
from numbers import Real
import json

from src.phase1.storage import timestamp
from src.phase2.ledger import _json
from src.phase5.memory import ROLE_IDS, _registered


NAMES = {
    "statistical": "Statistical Analyst", "offensive": "Offensive Analyst", "defensive": "Defensive Analyst",
    "injury_rotation": "Injury and Rotation Analyst", "matchup": "Matchup Analyst",
    "correlation": "Correlation Analyst", "memory": "Memory Analyst", "skeptic": "Skeptic Analyst",
    "head": "Head Analyst",
}
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS analyst_accountability_sessions (
           run_id TEXT PRIMARY KEY REFERENCES analyses(id), archived_at TEXT NOT NULL, payload TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS analyst_postgame_reviews (
           sequence INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES analyses(id),
           revision TEXT NOT NULL, evaluated_at TEXT NOT NULL, payload TEXT NOT NULL,
           UNIQUE(run_id, revision))""",
    """CREATE INDEX IF NOT EXISTS analyst_postgame_latest
           ON analyst_postgame_reviews(run_id, evaluated_at DESC, sequence DESC)""",
)
SPECIALTY_TOOLS = {
    "statistical": {"model_forecasts", "recent_hit_rates", "season_hit_rate", "player_statistics"},
    "offensive": {"opportunities", "player_statistics", "court_zones", "teammate_absence"},
    "defensive": {"opponent_defense", "court_zones", "opportunities"},
    "injury_rotation": {"availability", "teammate_absence", "projected_minutes"},
    "matchup": {"matchup_history", "opponent_defense", "court_zones", "teammate_absence"},
    "correlation": {"joint_simulation", "model_forecasts"},
    "memory": {"research_memory"},
    "skeptic": {"recent_hit_rates", "matchup_history", "research_memory", "availability"},
    "head": {"joint_simulation", "model_forecasts", "research_memory"},
}
MEMORY_KINDS = {"collective_memory", "individual_memory", "shared_memory", "verified_memory"}
MEASUREMENT_FIELDS = ("game_id", "subject", "player_id", "team_id", "metric", "evidence_kind", "expected", "interval")
LEG_FIELDS = ("game_id", "market_type", "player_id", "team_id", "stat", "operator", "threshold")
LEG_STATES = {"won", "lost", "push", "void", "unavailable", "pending"}
FUTURE_CLOCKS = ("cutoff_at", "published_at", "retrieved_at", "recorded_at", "generated_at", "evaluated_at",
                 "last_reviewed_at", "model_cutoff_at")
REVIEW_SCHEMA = "phase52-postgame-review-v1"


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _rows(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, (list, tuple)) else []


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _initialize(db):
    for statement in SCHEMA:
        db.execute(statement)


def _visible(proof, cutoff):
    if not cutoff:
        return True
    try:
        return all(not proof.get(key) or timestamp(proof[key]) <= timestamp(cutoff) for key in FUTURE_CLOCKS)
    except (TypeError, ValueError, OverflowError):
        return False


def _signature(row, fields):
    return tuple(tuple(value) if isinstance(value, list) else value for value in (row.get(key) for key in fields))


def _classification(row, measurement):
    kind, tool = row.get("kind"), row.get("tool")
    if (measurement or {}).get("evidence_kind") == "experimental_derived_projection" or kind == "play_by_play_derived":
        return "derived_opportunity_estimate"
    if measurement or kind == "statistical_projection":
        return "measurable_future_expectation"
    if kind in {"observed", "observed_review", "verified_prior_evaluation"}:
        return "current_verified_fact" if tool == "availability" else "verified_historical_fact"
    if kind == "validated_predictive_relationship":
        return kind
    if kind in {"experimental", "experimental_model_estimate", "estimated", "exploratory", "shadow", "model_limitation"}:
        return "experimental_hypothesis"
    return "descriptive_statistical_observation"


def _claims(analysis, role, packet, candidates, registered, cutoff):
    """Use accepted receipts with immutable candidate-local evidence and retain rejected submissions."""
    analyst = _mapping(_mapping(analysis.get("analysts")).get(role))
    accepted = [row for row in _rows(analysis.get("verified_claims")) if row.get("agent_id") == role]
    rejected = [row for row in _rows(analysis.get("rejected_claims")) if row.get("agent_id") == role]
    accepted = accepted or _rows(analyst.get("verified_claims"))
    rejected = rejected or _rows(analyst.get("rejected_claims"))
    contributions = [{"classification": "unsupported_claim", "status": "rejected",
                      **{key: row.get(key) for key in ("candidate_id", "evidence_id", "reason", "stage", "field")}}
                     for row in rejected]
    counted = set()
    for claim in accepted:
        candidate, identifier = claim.get("candidate_id"), claim.get("evidence_id")
        evidence = _mapping(packet.get(identifier)) if isinstance(identifier, str) else {}
        if not evidence or not isinstance(candidate, str) or candidate not in candidates:
            reason = "missing_archived_evidence"
        elif evidence.get("candidate_id") not in (None, candidate) or (
                evidence.get("roles") and role not in evidence["roles"] and role != "head"):
            reason = "out_of_scope_archived_evidence"
        elif "value" in claim and claim["value"] != evidence.get("value"):
            reason = "claim_value_differs_from_frozen_evidence"
        elif not _visible(_mapping(evidence.get("provenance")), cutoff):
            reason = "evidence_after_research_cutoff"
        else:
            reason = None
        if reason:
            contributions.append({"classification": "unsupported_claim", "status": "rejected", "reason": reason,
                                  "candidate_id": candidate, "evidence_id": identifier})
            continue
        if (candidate, identifier) in counted:
            continue
        counted.add((candidate, identifier))
        measurement = registered.get(identifier)
        contributions.append({
            "classification": _classification(evidence, measurement), "status": "verified_receipt",
            "candidate_id": candidate, "evidence_id": identifier, "position": claim.get("position"),
            "tool": evidence.get("tool"), "kind": evidence.get("kind"),
            "label": evidence.get("label"), "text": evidence.get("text"), "value": evidence.get("value"),
            "provenance": evidence.get("provenance"), "expectation_key": (measurement or {}).get("key"),
            "stage": claim.get("stage"),
        })
    for condition in _rows(analyst.get("conditions")):
        for field in ("conclusion", "uncertainties", "missing"):
            recorded = condition.get(field)
            statements = [recorded] if isinstance(recorded, str) else recorded if isinstance(recorded, (tuple, list)) else ()
            for statement in statements:
                if isinstance(statement, str) and statement.strip():
                    contributions.append({"classification": "subjective_interpretation", "status": "unscored",
                                          "candidate_id": condition.get("candidate_id"), "field": field,
                                          "text": statement})
    return contributions


def _challenges(analysis, role, contributions):
    proofs = {(row.get("candidate_id"), row.get("evidence_id")): row for row in contributions
              if row["status"] == "verified_receipt"}
    disagreements = {row.get("challenge_id"): row for row in _rows(analysis.get("disagreements"))}
    for challenge in _rows(analysis.get("discussion")):
        if challenge.get("agent_id") != role or challenge.get("kind") != "challenge":
            continue
        candidate = challenge.get("candidate_id")
        refs = [proofs[candidate, ref] for ref in challenge.get("evidence_ids") or () if (candidate, ref) in proofs]
        # Only an independently recorded selection gate can adjudicate the archived claim.
        objective = any(row["kind"] == "selection_abstention" and row["position"] == "contradicting" and
                        _mapping(row.get("value")).get("reasons") for row in refs)
        yield {
            "challenge_id": challenge.get("id"), "candidate_id": candidate, "finding": challenge.get("finding"),
            "evidence_ids": [row["evidence_id"] for row in refs],
            "discussion_status": disagreements.get(challenge.get("id"), {}).get("status", "unresolved"),
            "assessment": "supported_safeguard" if objective else "unadjudicated",
        }


def _card_matches(card, forecast):
    original_legs, displayed_legs = _rows(forecast.get("legs")), _rows(card.get("legs"))
    original = [(_signature(leg, LEG_FIELDS), leg.get("probability")) for leg in original_legs]
    displayed = [(_signature(leg, LEG_FIELDS), leg.get("probability")) for leg in displayed_legs]
    probability = card.get("joint_probability", card.get("probability"))
    return bool(original and original == displayed and probability == forecast.get("probability"))


def _session(run_id, archived_at, report, publication):
    snapshot = _mapping(report.get("snapshot"))
    analysis = _mapping(report.get("analysis"))
    packet = _mapping(snapshot.get("evidence"))
    candidates = {row["id"]: row for row in _rows(snapshot.get("candidates")) if isinstance(row.get("id"), str)}
    model = _mapping(report.get("model"))
    saved, registered = _registered(publication)
    memory = _mapping(_mapping(snapshot.get("analyst_memory")).get("by_role"))
    calls = defaultdict(list)
    metrics = _mapping(report.get("metrics")) or _mapping(analysis.get("metrics"))
    for call in _rows(metrics.get("call_metrics")):
        elapsed = call.get("elapsed_seconds")
        if _number(elapsed) and elapsed >= 0:
            calls[call.get("agent_id")].append(elapsed)
        elif type(call.get("total_duration")) is int and call["total_duration"] >= 0:
            calls[call.get("agent_id")].append(call["total_duration"] / 1_000_000_000)
    roles = {}
    analysts = _mapping(analysis.get("analysts"))
    for role in ROLE_IDS:
        analyst = _mapping(analysts.get(role))
        if not analyst:
            continue
        contributions = _claims(analysis, role, packet, candidates, registered, snapshot.get("cutoff_at"))
        available_memory = {row["id"] for rows in _mapping(memory.get(role)).values() for row in _rows(rows)
                            if isinstance(row.get("id"), str)}
        roles[role] = {
            "state": analyst.get("state"), "model": model.get("name") or model.get("model") or analyst.get("model"),
            "model_digest": model.get("digest"), "instructions_version": analyst.get("instructions_version") or
            analysis.get("instructions_version"), "execution_seconds": sum(calls[role]) if calls[role] else None,
            "lessons_retrieved": len(available_memory),
            "lessons_cited": len({row["evidence_id"] for row in contributions
                                 if row.get("kind") in MEMORY_KINDS and row["status"] == "verified_receipt"}),
            "contributions": contributions, "challenges": list(_challenges(analysis, role, contributions)),
        }
    final = _mapping(report.get("final_prediction"))
    cards = ([final["primary"]] if isinstance(final.get("primary"), dict) else []) + _rows(final.get("alternatives"))
    displayed = {card["id"]: _card_matches(card, saved[card["id"]]) if card["id"] in saved else None
                 for card in cards if isinstance(card.get("id"), str)}
    uncited = []
    cited = {(row["candidate_id"], row["evidence_id"]) for role in roles.values()
             for row in role["contributions"] if row["status"] == "verified_receipt"}
    for identity in saved.keys() | displayed.keys():
        candidate = candidates.get(identity, {})
        for identifier in candidate.get("contradicting_evidence", ()):
            if (identity, identifier) not in cited and (source := _mapping(packet.get(identifier))):
                uncited.append({"candidate_id": identity, "evidence_id": identifier,
                                "label": source.get("label"), "text": source.get("text")})
    return {"run_id": run_id, "archived_at": archived_at, "cutoff_at": snapshot.get("cutoff_at"), "roles": roles,
            "displayed_commitment_matches": displayed, "head_conclusion": final.get("summary"),
            "final_status": final.get("status"),
            "unresolved_disagreements": [row for row in _rows(analysis.get("disagreements")) if
                                          row.get("status") == "unresolved"],
            "uncited_counterevidence": uncited,
            "candidate_labels": {key: row.get("title") for key, row in candidates.items()}}


def record_report(db, run_id, report, publication):
    """Index one immutable analysis in an independent append-only table."""
    _initialize(db)
    if db.execute("SELECT 1 FROM analyst_accountability_sessions WHERE run_id=?", (run_id,)).fetchone():
        return False
    archived = db.execute("SELECT updated_at FROM analyses WHERE id=?", (run_id,)).fetchone()
    if not archived:
        raise ValueError("Analyst receipts require an archived analysis")
    payload = _session(run_id, archived[0], _mapping(report), _mapping(publication))
    return bool(db.execute("INSERT OR IGNORE INTO analyst_accountability_sessions VALUES(?,?,?)",
                           (run_id, archived[0], _json(payload, canonical=True))).rowcount)


def _outcome(row, saved):
    if row.get("probability") != saved.get("probability"):
        return {"status": "unavailable", "reason": "forecast_probability_mismatch", "legs": []}
    original = _rows(saved.get("legs"))
    graded = _rows(row.get("legs"))
    result = {_signature(leg, LEG_FIELDS): leg for leg in graded}
    if not original or len(original) != len(graded) or len(result) != len(graded) or any(
            _signature(leg, LEG_FIELDS) not in result for leg in original):
        return {"status": "unavailable", "reason": "forecast_condition_mismatch", "legs": []}
    legs = []
    for original_leg in original:
        outcome = result[_signature(original_leg, LEG_FIELDS)]
        state = outcome.get("status")
        if state not in LEG_STATES:
            state = "unavailable"
        fields = ("actual_value", "actual", "observed_at", "box_revision", "reason")
        legs.append(original_leg | {key: outcome[key] for key in fields if key in outcome} | {"status": state})
    counts = Counter(leg["status"] for leg in legs)
    counts = {key: counts[key] for key in sorted(LEG_STATES)}
    remaining = counts["won"] + counts["lost"]
    adjusted = None
    if remaining and (counts["void"] or counts["push"]) and not (counts["pending"] or counts["unavailable"]):
        adjusted = "lost" if counts["lost"] else "won"
    return {"status": row.get("status", "unavailable"), "exact_outcome": row.get("outcome"), "legs": legs,
            "leg_counts": counts, "adjusted_research_outcome": adjusted if len(legs) > 1 else None}


def _measure(original, grade):
    result = {"evaluation_status": "pending", "actual": None, "actual_minus_expected": None,
              "point_error": None, "verdict": "unresolved"}
    if not grade:
        return original | result
    if _signature(original, MEASUREMENT_FIELDS) != _signature(grade, MEASUREMENT_FIELDS):
        return original | result | {"evaluation_status": "unavailable", "reason": "measurement_definition_mismatch"}
    result.update(evaluation_status=grade.get("status", "unavailable"), reason=grade.get("reason"),
                  box_revision=grade.get("box_revision"), observed_at=grade.get("observed_at"))
    actual = grade.get("actual")
    if grade.get("status") == "verified" and _number(actual) and _number(original.get("expected")):
        expected = original["expected"]
        result.update(actual=actual, actual_minus_expected=actual - expected, point_error=abs(actual - expected))
        bounds = original.get("interval")
        if bool(bounds) and len(bounds) == 2 and all(map(_number, bounds)):
            result["verdict"] = "correct" if bounds[0] <= actual <= bounds[1] else "incorrect"
        else:
            result["verdict"] = "unscored_point_estimate"
    return original | result


def _factor(measurement):
    metric = measurement["metric"]
    if metric == "minutes":
        return "playing_time"
    if metric in {"fga", "fg2a", "fg3a", "fta"}:
        return "shot_attempts"
    if metric in {"fgm", "fg3m", "ftm"}:
        return "made_shots"
    if metric in {"fg_pct", "efg_pct", "ts_pct", "ft_pct"}:
        return "shooting_efficiency"
    if metric in {"reb", "oreb", "dreb"} or "rebound" in metric or ("missed" in metric and "fg" in metric):
        return "rebound_opportunity"
    if metric.startswith("team_fgm") or "teammate" in metric:
        return "teammate_shooting"
    if metric == "ast" or "assist" in metric:
        return "assist_opportunity"
    if metric in {"margin", "home_score", "away_score", "total"}:
        return "scoring_environment"
    if metric == "usage_pct":
        return "usage"
    return metric


def _attribution(forecasts, expectations, game_context):
    records = []
    visited = set()
    by_game = defaultdict(list)
    for expectation in expectations:
        if expectation["verdict"] == "incorrect":
            by_game[expectation["game_id"]].append(expectation)
    for forecast in forecasts:
        for leg in forecast["legs"]:
            if leg["status"] == "void" and leg.get("reason") in {"player_did_not_play", "non_participation",
                                                                  "verified_non_participation"}:
                records.append({"forecast_id": forecast["id"], "game_id": leg["game_id"],
                                "player_id": leg.get("player_id"), "factor": "player_non_participation",
                                "kind": "verified_context", "box_revision": leg.get("box_revision")})
            if leg["status"] != "lost":
                continue
            for expectation in by_game[leg["game_id"]]:
                if expectation.get("player_id") is not None and expectation.get("player_id") != leg.get("player_id"):
                    continue
                key = (forecast["id"], expectation["key"])
                if key in visited:
                    continue
                visited.add(key)
                fields = ("id", "game_id", "player_id", "metric", "expected", "interval", "actual",
                          "actual_minus_expected", "box_revision")
                records.append({"forecast_id": forecast["id"], "factor": _factor(expectation),
                                "kind": "measured_projection_error", **{key: expectation.get(key) for key in fields}})
            context = _mapping(game_context.get(leg["game_id"]))
            overtime = context.get("overtime_periods")
            overtime_key = (forecast["id"], leg["game_id"], "overtime")
            if context.get("box_revision") and context["box_revision"] == leg.get("box_revision") and (
                    _number(overtime) and overtime > 0 and int(overtime) == overtime and overtime_key not in visited):
                visited.add(overtime_key)
                records.append({"forecast_id": forecast["id"], "game_id": leg["game_id"], "factor": "overtime",
                                "kind": "verified_context", "actual": overtime, "box_revision": context["box_revision"]})
    return records


def _participation_checks(contributions, game_context, published_games):
    """Check a reported absence against an exact box observation, retaining the earlier source."""
    checks = {}
    for receipt in contributions:
        if receipt.get("tool") != "availability" or receipt["status"] != "verified_receipt":
            continue
        proof, value = _mapping(receipt.get("provenance")), _mapping(receipt.get("value"))
        game, player = proof.get("game_id"), proof.get("player_id")
        if not player or game not in published_games or value.get("availability") not in {"out", "confirmed_unavailable"}:
            continue
        context = _mapping(game_context.get(game))
        observation = _mapping(_mapping(context.get("players")).get(str(player)))
        played = observation.get("played")
        verdict = ("unresolved" if context.get("status") != "final" or not context.get("box_revision")
                   or type(played) is not bool else "missed_game" if not played else "appeared")
        checks[game, player] = {"game_id": game, "player_id": player, "pregame_report": value["availability"],
                               "pregame_evidence_id": receipt["evidence_id"], "played": played,
                               "status": verdict, "box_revision": context.get("box_revision")}
    return list(checks.values())


def _postgame(session, publication, grade):
    grade_forecasts = {row.get("key"): row for row in _rows(grade.get("forecasts")) if row.get("key")}
    grade_expectations = {row.get("key"): row for row in _rows(grade.get("expectations")) if row.get("key")}
    forecasts = []
    for saved in _rows(publication.get("forecasts")):
        row = grade_forecasts.get(saved["key"])
        outcome = (_outcome(row, saved) if row else
                   {"status": "pending", "exact_outcome": None,
                    "legs": [leg | {"status": "pending"} for leg in _rows(saved.get("legs"))]})
        forecasts.append({key: saved.get(key) for key in ("id", "key", "probability", "cutoff_at", "selection_role",
                                                         "validation_status", "game_ids")} | outcome)
    expectations = [_measure(row, grade_expectations.get(row["key"])) for row in _rows(publication.get("expectations"))]
    by_expectation = {row["key"]: row for row in expectations}
    contributors, assumptions = {}, []
    actual_games = _mapping(grade.get("game_context"))
    committed_games = {gid for row in forecasts for gid in row.get("game_ids") or ()}
    committed_games.update(row["game_id"] for row in expectations)
    for role, receipt in session["roles"].items():
        contributions = receipt["contributions"]
        expectations_by_role = sorted({row["expectation_key"] for row in contributions if row.get("expectation_key")})
        contributors[role] = {
            "verified_evidence_ids": sorted({row["evidence_id"] for row in contributions
                                             if row["status"] == "verified_receipt"}),
            "measurable_expectations": [by_expectation[key] for key in expectations_by_role if key in by_expectation],
            "participation_checks": _participation_checks(contributions, actual_games, committed_games),
            "challenges": receipt["challenges"],
        }
        assumptions.extend({"analyst_id": role, "candidate_id": row["candidate_id"], "text": row["text"],
                            "classification": row["classification"], "status": "unscored"}
                           for row in contributions if row["classification"] == "subjective_interpretation")
    attribution = _attribution(forecasts, expectations, actual_games)
    status = "pending" if grade.get("summary") is None or any(row["status"] in {"pending", "partial"} for row in forecasts) or any(
        row["evaluation_status"] == "pending" for row in expectations) else "evaluated"
    return {
        "schema": REVIEW_SCHEMA, "run_id": session["run_id"], "revision": grade["version"],
        "evaluated_at": grade["evaluated_at"], "published_at": publication.get("published_at"), "status": status,
        "forecasts": forecasts, "expectations": expectations, "assumptions": assumptions, "attributions": attribution,
        "analyst_contributions": contributors, "uncited_counterevidence": session["uncited_counterevidence"],
        "verified_game_context": {gid: actual_games[gid] for gid in sorted(committed_games & actual_games.keys())
                                  if _mapping(actual_games[gid]).get("status") == "final"},
        "unresolved_disagreements": session["unresolved_disagreements"],
        "displayed_commitment_matches": session["displayed_commitment_matches"],
        "head_conclusion": session["head_conclusion"],
        "follow_up": [{"factor": factor, "related_observations": count} for factor, count in sorted(Counter(
            row["factor"] for row in attribution if row["kind"] == "measured_projection_error").items())],
        "summary": {"forecasts": dict(Counter(row["status"] for row in forecasts)),
                    "expectations": dict(Counter(row["verdict"] for row in expectations)),
                    "expectations_by_availability": dict(Counter(row["evaluation_status"] for row in expectations)),
                    "unscored_assumptions": len(assumptions)},
    }


def record_grade(db, run_id, grade):
    """Append an interpretation of one independently verified grade revision."""
    _initialize(db)
    row = db.execute("SELECT report,publication FROM analyses WHERE id=?", (run_id,)).fetchone()
    if not row or not row["publication"]:
        return False
    publication = json.loads(row["publication"])
    if timestamp(grade["evaluated_at"]) < timestamp(publication["published_at"]):
        raise ValueError("Postgame review cannot precede the research publication")
    if db.execute("SELECT 1 FROM analyst_postgame_reviews WHERE run_id=? AND revision=?",
                  (run_id, grade["version"])).fetchone():
        return False
    if not (archived := db.execute("SELECT payload FROM analyst_accountability_sessions WHERE run_id=?",
                                   (run_id,)).fetchone()):
        record_report(db, run_id, json.loads(row["report"]) if row["report"] else {}, publication)
        archived = db.execute("SELECT payload FROM analyst_accountability_sessions WHERE run_id=?", (run_id,)).fetchone()
    payload = _postgame(json.loads(archived["payload"]), publication, grade)
    return bool(db.execute("INSERT OR IGNORE INTO analyst_postgame_reviews(run_id,revision,evaluated_at,payload) "
                           "VALUES(?,?,?,?)", (run_id, grade["version"], grade["evaluated_at"],
                                                _json(payload, canonical=True))).rowcount)


def _has_table(store, name):
    return bool(store._read("SELECT 1 FROM sqlite_master WHERE name=? AND type='table'", (name,)))


def backfill_accountability(store, *, limit=24):
    """Index a bounded set of immutable reports and earlier committed grade revisions."""
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("Choose a backfill limit between 1 and 500")
    if _has_table(store, "analyst_accountability_sessions"):
        rows = store._read("""SELECT a.id FROM analyses a
                          LEFT JOIN analyst_accountability_sessions s ON s.run_id=a.id
                          WHERE (a.report IS NOT NULL AND s.run_id IS NULL)
                             OR EXISTS(SELECT 1 FROM research_grades g WHERE g.run_id=a.id AND NOT EXISTS(
                               SELECT 1 FROM analyst_postgame_reviews r WHERE r.run_id=g.run_id AND r.revision=g.revision))
                          ORDER BY a.updated_at,a.id LIMIT ?""", (limit,))
    else:
        rows = store._read("SELECT id FROM analyses WHERE report IS NOT NULL OR publication IS NOT NULL "
                           "ORDER BY updated_at,id LIMIT ?", (limit,))
    reports, reviews = 0, 0
    for result in rows:
        identity = result["id"]
        with store._write() as db:
            row = db.execute("SELECT report,publication FROM analyses WHERE id=?", (identity,)).fetchone()
            reports += record_report(db, identity, json.loads(row["report"]) if row["report"] else {},
                                     json.loads(row["publication"]) if row["publication"] else {})
            grades = db.execute("""SELECT g.revision,g.payload FROM research_grades g WHERE g.run_id=? AND NOT EXISTS(
                                   SELECT 1 FROM analyst_postgame_reviews r WHERE r.run_id=g.run_id AND r.revision=g.revision)
                                   ORDER BY g.sequence""", (identity,)).fetchall()
            for grade in grades:
                reviews += record_grade(db, identity, json.loads(grade["payload"]) | {"version": grade["revision"]})
    return {"considered": len(rows), "reports": reports, "reviews": reviews}


def postgame_review(store, run_id, *, as_of=None):
    """Read the latest committed deterministic review for this session."""
    if not _has_table(store, "analyst_postgame_reviews"):
        return None
    at = timestamp(as_of if as_of is not None else store.now()).isoformat(timespec="microseconds")
    rows = store._read("SELECT payload FROM analyst_postgame_reviews WHERE run_id=? AND evaluated_at<=? "
                       "ORDER BY evaluated_at DESC,sequence DESC LIMIT 1", (run_id, at))
    return json.loads(rows[0]["payload"]) if rows else None


def _profile(role, sessions, limit, total_sessions):
    states, roles_by_model, rejected_reasons = Counter(), Counter(), Counter()
    classifications, evidence_quality, tool_coverage, outcomes = Counter(), Counter(), Counter(), Counter()
    metrics, errors = defaultdict(Counter), defaultdict(list)
    challenges, challenge_resolutions, head_decisions, display_checks = Counter(), Counter(), Counter(), Counter()
    participation = Counter()
    used_evidence, counterevidence, unique_measurements, graded_games = set(), set(), set(), set()
    seconds, findings, mistakes = [], [], []
    measurable = retrieved = cited = verified = rejected = 0
    for session, review in sessions:
        entry = session.get("roles", {}).get(role)
        if not entry:
            continue
        run_id = session["run_id"]
        states[entry.get("state") or "archived"] += 1
        model = (entry.get("model"), entry.get("model_digest"), entry.get("instructions_version"))
        roles_by_model[model] += 1
        if _number(entry.get("execution_seconds")):
            seconds.append(entry["execution_seconds"])
        retrieved += entry.get("lessons_retrieved", 0)
        cited += entry.get("lessons_cited", 0)
        registered = set()
        for row in entry["contributions"]:
            classification = row["classification"]
            classifications[classification] += 1
            if row["status"] == "rejected":
                rejected += 1
                rejected_reasons[row.get("reason") or "unspecified"] += 1
                continue
            if row["status"] != "verified_receipt":
                continue
            verified += 1
            identifier = row["evidence_id"]
            used_evidence.add((run_id, identifier))
            if row.get("position") == "contradicting":
                counterevidence.add((run_id, identifier))
            if row.get("position") == "supporting":
                evidence_quality[row.get("kind") or classification] += 1
            if row.get("tool") in SPECIALTY_TOOLS[role]:
                tool_coverage[row["tool"]] += 1
            if row.get("expectation_key"):
                registered.add(row["expectation_key"])
            if len(findings) < 6:
                findings.append({"run_id": run_id, "archived_at": session["archived_at"],
                                 "condition": session["candidate_labels"].get(row["candidate_id"]), **row})
        measurable += len(registered)
        graded = _mapping(_mapping(review.get("analyst_contributions")).get(role))
        participation.update(row["status"] for row in _rows(graded.get("participation_checks")))
        measured = {row["key"]: row for row in _rows(graded.get("measurable_expectations"))}
        for key in sorted(registered):
            observation = measured.get(key, {})
            verdict = observation.get("verdict", "unresolved")
            outcomes[verdict] += 1
            if not observation:
                continue
            metric = observation["metric"]
            metrics[metric][verdict] += 1
            if not _number(observation.get("point_error")):
                continue
            errors[metric].append(observation["point_error"])
            identity = tuple(observation.get(key) for key in ("game_id", "player_id", "team_id", "metric", "subject"))
            unique_measurements.add(identity)
            graded_games.add(observation["game_id"])
            if verdict == "incorrect" and len(mistakes) < 6:
                mistakes.append({"run_id": run_id, "evaluated_at": review.get("evaluated_at"), **observation})
        for challenge in entry["challenges"]:
            challenges[challenge["assessment"]] += 1
            challenge_resolutions[challenge["discussion_status"]] += 1
        if role == "head" and session.get("final_status"):
            head_decisions[session["final_status"]] += 1
            for matched in session["displayed_commitment_matches"].values():
                display_checks["matched" if matched is True else "mismatch" if matched is False else "archive_only"] += 1
    specialty = {
        "verified_receipts_by_tool": dict(tool_coverage),
        "observations_by_metric": {metric: dict(values) | {
            "point_observations": len(errors.get(metric, ())),
            "mean_absolute_error": sum(errors[metric]) / len(errors[metric]) if errors.get(metric) else None,
        } for metric, values in sorted(metrics.items())},
    }
    if role == "skeptic":
        specialty["discussion_resolutions"] = dict(challenge_resolutions)
    if role == "head":
        specialty.update(decisions=dict(head_decisions), displayed_commitment_checks=dict(display_checks))
    if role == "memory":
        specialty["lessons_cited"] = cited
    if role == "injury_rotation":
        specialty["reported_absences_checked"] = dict(participation)
    return {
        "analyst_id": role, "name": NAMES[role], "sessions": sum(states.values()),
        "completed_sessions": states["completed"], "session_states": dict(states),
        "total_factual_claims": verified + rejected, "verified_factual_claims": verified,
        "rejected_factual_claims": rejected, "unique_cited_evidence": len(used_evidence),
        "claim_classifications": dict(classifications), "rejected_by_reason": dict(rejected_reasons),
        "measurable_predictions": measurable, "evaluated_expectations": outcomes["correct"] + outcomes["incorrect"],
        "correct_measurable_predictions": outcomes["correct"], "incorrect_measurable_predictions": outcomes["incorrect"],
        "unresolved_predictions": outcomes["unresolved"], "unscored_observations": outcomes["unscored_point_estimate"],
        "distinct_observed_measurements": len(unique_measurements), "distinct_graded_games": len(graded_games),
        "supporting_evidence_quality": dict(evidence_quality),
        "contradicting_evidence_discovered": len(counterevidence),
        "successful_challenges": challenges["supported_safeguard"],
        "incorrect_challenges": challenges["refuted_safeguard"],
        "unresolved_challenges": challenges["unadjudicated"],
        "lessons_retrieved": retrieved, "lessons_cited": cited,
        "average_execution_seconds": sum(seconds) / len(seconds) if seconds else None, "measured_runtime_sessions": len(seconds),
        "model_versions": [{"model": model, "digest": digest, "instructions_version": prompt, "sessions": count}
                           for (model, digest, prompt), count in roles_by_model.most_common()],
        "specialty_metrics": specialty, "recent_findings": findings, "recent_mistakes": mistakes,
        "archive_session_limit": limit, "indexed_sessions_visible": total_sessions,
        "sample_description": "Repeated measurements can share games. Distinct game counts accompany the receipt totals.",
    }


def analyst_profiles(store, *, limit=500, as_of=None):
    """Summarize per-role performance with optional point-in-time review cutoff."""
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("Choose an analyst profile limit between 1 and 500")
    total, sessions = 0, []
    if _has_table(store, "analyst_accountability_sessions"):
        at = timestamp(store.now() if as_of is None else as_of).isoformat(timespec="microseconds")
        total = store._read("SELECT count(*) FROM analyst_accountability_sessions WHERE archived_at<=?", (at,))[0][0]
        rows = store._read("""SELECT s.payload,(
                               SELECT r.payload FROM analyst_postgame_reviews r WHERE r.run_id=s.run_id AND r.evaluated_at<=?
                               ORDER BY r.evaluated_at DESC,r.sequence DESC LIMIT 1) review
                             FROM analyst_accountability_sessions s WHERE s.archived_at<=?
                             ORDER BY s.archived_at DESC,s.run_id LIMIT ?""", (at, at, limit))
        sessions = [(json.loads(row["payload"]), json.loads(row["review"]) if row["review"] else {}) for row in rows]
    return [_profile(role, sessions, limit, total) for role in ROLE_IDS]
