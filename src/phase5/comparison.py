"""Freeze matched research choices and score them against the normal NBA grade ledger."""

from collections import Counter
from hashlib import sha256
from math import isfinite, log
from numbers import Real
import json
from time import perf_counter

from src.phase1.storage import timestamp
from src.phase3.deployment import paired_day_bootstrap
from src.phase42.slate import SlateLeg, combination_issues
from src.phase5.final_prediction import AVAILABLE, coherent_probability, final_prediction, joint_allowed, validated_model


VERSION = "phase5.2-matched-selection-v1"
ARMS = {
    "engine": "Statistical engine",
    "independent": "Independent analysts",
    "collaborative": "Collaborative analysts",
    "memory": "Collaboration with memory",
    "skepticism": "Collaboration with memory and skepticism",
}
_TERMINAL_EXACT = {"won": 1, "lost": 0}
_COST_FIELDS = ("elapsed_seconds", "calls", "prompt_eval_count", "eval_count", "tool_executions", "total_duration")
_RULE_FIELDS = ("leg_count", "research_scope", "categories", "excluded_categories", "probability_range", "include_experimental")


def _stamp(value):
    return timestamp(value).isoformat(timespec="microseconds")


def _prob(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and 0 <= value <= 1


def _canonical_legs(legs):
    rows = []
    for raw in legs:
        leg = SlateLeg.parse(raw)
        rows.append(leg.to_dict() | {key: raw.get(key) for key in ("probability", "model_version", "data_cutoff",
                                                                 "prediction_timestamp")})
    return rows


def _same_contract(original, observed):
    try:
        if original["probability"] != observed["probability"]:
            return False
        original_legs = _canonical_legs(original["legs"])
        observed_legs = _canonical_legs(observed["legs"])
        return original_legs == observed_legs
    except (KeyError, TypeError, ValueError):
        return False


def _contracts(snapshot, request):
    games = {str(game["game_id"]): game for game in snapshot.get("games", ())}
    cutoff = timestamp(snapshot["cutoff_at"])
    seen, selected = set(), []
    for candidate in snapshot.get("candidates", ()):
        card = candidate.get("combination")
        forecast = (candidate.get("settlement") or {}).get("forecast")
        if not card or not forecast or not _same_contract(card, forecast):
            continue
        try:
            legs = _canonical_legs(forecast["legs"])
            identities = tuple(sorted(leg["leg_id"] for leg in legs))
            game_ids = sorted({leg["game_id"] for leg in legs})
            earliest = min(timestamp(games[game]["tipoff_at"]) for game in game_ids)
            if (identities in seen or forecast["id"] != candidate["id"] or card["id"] != candidate["id"]
                    or not joint_allowed(card, request) or combination_issues(legs, games)
                    or not coherent_probability(forecast)
                    or forecast.get("source_cutoff_at") and timestamp(forecast["source_cutoff_at"]) > cutoff
                    or any(leg[field] and timestamp(leg[field]) > cutoff
                           for leg in legs for field in ("data_cutoff", "prediction_timestamp"))
                    or timestamp(forecast["cutoff_at"]) != cutoff or cutoff >= earliest):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        seen.add(identities)
        player_legs = [leg for leg in card["legs"] if leg.get("player_id")]
        support = [leg["historical_support"] for leg in player_legs if type(leg.get("historical_support")) is int]
        selected.append({
            "id": candidate["id"], "probability": forecast["probability"], "legs": legs, "game_ids": game_ids,
            "cutoff_at": _stamp(cutoff), "first_tipoff_at": _stamp(earliest),
            "model_version": card.get("model_version"), "validation_status": card.get("validation_status"),
            "validated": validated_model(card), "settlement_rules": card.get("settlement_rules"),
            "quality": {"player_legs": len(player_legs), "support_observations": support,
                        "uncertain_player_legs": sum(leg.get("availability") not in AVAILABLE for leg in player_legs)},
        })
    return selected


def _choice(contract, *, validated):
    return {"status": "selected", "candidate_id": contract["id"], "validated": validated, "paper_only": not validated}


def _head_order(analysis, eligible_ids):
    """Extract declared Head choices from a successful independent run."""
    head = (analysis.get("analysts", {}).get("head") or analysis.get("head") or {})
    findings = [row for row in head.get("conditions", ())
                if row.get("candidate_id") in eligible_ids and row.get("assessment") in {"supporting", "mixed"}
                and (row.get("supporting") or row.get("contradicting"))]
    return {"status": "reviewed", "candidate_ids": [row["candidate_id"] for row in sorted(
        findings, key=lambda finding: finding["assessment"] != "supporting")]}


def _research_receipt(analysis, snapshot):
    metrics = analysis.get("metrics") or {}
    verified = analysis.get("verified_claims") or ()
    known = snapshot.get("evidence") or {}
    evidence_ids = {claim.get("evidence_id") for claim in verified if claim.get("evidence_id") in known}
    cost = {field: metrics[field] for field in _COST_FIELDS if field in metrics}
    if "inference_elapsed_seconds" in metrics:
        cost["elapsed_seconds"] = metrics["inference_elapsed_seconds"]
        cost["elapsed_scope"] = "analyst_inference_phase"
    else:
        elapsed_calls = [row["elapsed_seconds"] for row in (metrics.get("call_metrics") or ())
                         if isinstance(row.get("elapsed_seconds"), Real) and isfinite(row["elapsed_seconds"])
                         and row["elapsed_seconds"] >= 0]
        if elapsed_calls:
            cost["elapsed_seconds"] = sum(elapsed_calls)
            cost["elapsed_scope"] = "sum_of_recorded_local_calls"
    return {
        "cost": cost,
        "research": {"prompt_version": analysis.get("instructions_version"),
                     "verified_citations": len(verified),
                     "covered_candidates": len({row.get("candidate_id") for row in verified if row.get("candidate_id")}),
                     "rejected_citations": len(analysis.get("rejected_claims") or ()),
                     "contradicting_evidence": sum(known[key].get("stance") == "contradicting" for key in evidence_ids),
                     "cited_persistent_memories": sum(known[key].get("kind") in {"individual_memory", "collective_memory"}
                                                       for key in evidence_ids),
                     "cited_historical_research": sum(known[key].get("tool") == "research_memory" for key in evidence_ids),
                     "unresolved_disagreements": sum(row.get("status") == "unresolved"
                                                    for row in (analysis.get("disagreements") or ()))},
    }


def build_comparison(snapshot, request, analyses, *, assessed_at):
    """Capture one choice per executed arm on the identical model forecast population."""
    started = perf_counter()
    population = _contracts(snapshot, request)
    by_id = {case["id"]: case for case in population}
    filtered = snapshot | {"candidates": [row for row in snapshot["candidates"] if row["id"] in by_id]}
    best = next((case for case in population if case["validated"]), None)
    preferred = best or next(iter(population), None)
    engine = _choice(preferred, validated=bool(best)) if preferred else {"status": "abstained"}
    picks = {"engine": engine | {"cost": {"elapsed_seconds": perf_counter() - started, "calls": 0}}}
    for arm in list(ARMS)[1:]:
        analysis = analyses.get(arm)
        if not analysis:
            picks[arm] = {"status": "not_run"}
            continue
        receipt = _research_receipt(analysis, snapshot)
        if analysis.get("status") not in {"completed", "no_candidates"}:
            picks[arm] = {"status": "incomplete", "analysis_status": analysis.get("status")} | receipt
            continue
        # Independent analysts have no discussion workspace to emit this structured ordering.
        if arm == "independent" and not analysis.get("head_decision"):
            analysis = analysis | {"head_decision": _head_order(analysis, by_id)}
        decision = analysis.get("final_prediction") if arm == "skepticism" else None
        decision = decision or final_prediction(filtered, analysis, request, assessed_at=snapshot["cutoff_at"])
        primary = decision.get("primary")
        selected = primary or next(iter(decision.get("alternatives") or ()), None)
        if selected and (case := by_id.get(selected["id"])) and _same_contract(case, selected):
            picks[arm] = _choice(case, validated=bool(primary and case["validated"])) | receipt
        elif selected:
            picks[arm] = {"status": "invalid_selection"} | receipt
        else:
            picks[arm] = {"status": "abstained"} | receipt
    criteria = {key: request[key] for key in _RULE_FIELDS if key in request}
    fingerprint = sha256(json.dumps([criteria, population], sort_keys=True, allow_nan=False).encode()).hexdigest()
    cutoff = _stamp(snapshot["cutoff_at"])
    decided = _stamp(assessed_at)
    deadline = min((row["first_tipoff_at"] for row in population), default=None)
    status = "recorded" if cutoff <= decided and (deadline is None or decided < deadline) else "late"
    return {"version": VERSION, "status": status, "snapshot_id": snapshot["id"],
            "environment": snapshot.get("environment"), "cutoff_at": cutoff, "decided_at": decided,
            "first_tipoff_at": deadline, "criteria": criteria, "population_hash": fingerprint,
            "population": population, "arms": picks}


def _published_study(study, request, publication):
    """A late or altered population is ineligible as a matched prospective study."""
    if study.get("version") != VERSION or study.get("environment") != "production" or request.get("register") is not True:
        return "non_prospective"
    if study.get("status") != "recorded":
        return "late_or_invalid_decision"
    total = study.get("population") or ()
    keys = {case["id"] for case in total}
    if len(keys) != len(total):
        return "duplicate_population"
    expected_hash = sha256(json.dumps([study["criteria"], total], sort_keys=True, allow_nan=False).encode()).hexdigest()
    if expected_hash != study.get("population_hash"):
        return "population_changed"
    published = _stamp(publication["published_at"])
    if not study["cutoff_at"] <= study["decided_at"] <= published:
        return "invalid_decision_clock"
    if study.get("first_tipoff_at") and published >= study["first_tipoff_at"]:
        return "published_after_first_tipoff"
    official = {case["id"]: case for case in publication.get("forecasts", ())}
    for case in total:
        receipt = official.get(case["id"])
        if not receipt or not _same_contract(case, receipt) or _stamp(receipt["cutoff_at"]) != study["cutoff_at"]:
            return "publication_mismatch"
        if not _before_games(case, publication):
            return "unverified_pregame_clock"
    if set(study.get("arms") or ()) != set(ARMS):
        return "missing_treatment_receipts"
    if any(arm.get("status") == "selected" and arm.get("candidate_id") not in keys for arm in study["arms"].values()):
        return "candidate_outside_population"
    return None


def _before_games(case, publication):
    try:
        published = timestamp(publication["published_at"])
        if timestamp(case["cutoff_at"]) > published:
            return False
        games = publication["games"]
        for leg in case["legs"]:
            game = games[str(leg["game_id"])]
            if any(game.get(field) and timestamp(game[field]) <= published for field in ("tipoff_at", "actual_tipoff_at")):
                return False
            if not game.get("tipoff_at"):
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def _game_days(game_ids, publication, timezone):
    games = publication["games"]
    return {timestamp(games[game]["tipoff_at"]).tz_convert(timezone).date().isoformat() for game in game_ids}


def _grade_status(case, grade, published_at):
    if grade is None:
        return "pending"
    if not _same_contract(case, grade):
        return "grade_mismatch"
    status = grade.get("status") or "unavailable"
    if status not in _TERMINAL_EXACT:
        return status
    if (grade.get("outcome") != _TERMINAL_EXACT[status]
            or any(leg.get("status") not in _TERMINAL_EXACT or not _verified_leg(leg, published_at)
                   for leg in grade["legs"])):
        return "unverified_exact_grade"
    if all(leg["status"] == "won" for leg in grade["legs"]) != (status == "won"):
        return "grade_mismatch"
    return status


def _verified_leg(leg, published_at):
    try:
        return bool(leg.get("box_revision") and leg.get("observed_at")
                    and timestamp(leg["observed_at"]) > timestamp(published_at))
    except (TypeError, ValueError):
        return False


def _read_studies(store, now, limit):
    if store.environment != "production":
        return []
    rows = store._read(
        """SELECT id, request, publication, json_extract(report, '$.comparison') AS comparison,
                  json_extract(report, '$.snapshot.timezone') AS zone,
                  (SELECT payload FROM research_grades WHERE run_id = analyses.id AND evaluated_at <= ?
                   ORDER BY sequence DESC LIMIT 1) AS grade
           FROM analyses WHERE status = 'completed' AND publication IS NOT NULL AND updated_at <= ?
                   AND json_type(report, '$.comparison') = 'object'
           ORDER BY updated_at DESC, id DESC LIMIT ?""", (now, now, limit))
    return [dict(row) | {field: json.loads(row[field]) for field in ("request", "publication", "comparison", "grade")
                         if row[field]} for row in rows]


def _scores(values):
    if not values:
        return {"n": 0, "rate": None, "mean_probability": None, "calibration_gap": None, "brier": None, "log_loss": None}
    n = len(values)
    mean_probability = sum(prob for prob, _ in values) / n
    rate = sum(actual for _, actual in values) / n
    return {"n": n, "rate": rate, "mean_probability": mean_probability,
            "calibration_gap": mean_probability - rate,
            "brier": sum((prob - actual) ** 2 for prob, actual in values) / n,
            "log_loss": -sum(log(max(prob if actual else 1 - prob, 1e-15)) for prob, actual in values) / n}


def _jaccard(left, right):
    return len(left & right) / len(left | right) if left or right else None


def _case_for(study, arm):
    choice = study["comparison"]["arms"][arm]
    case = study["population"].get(choice.get("candidate_id"))
    return case if choice.get("status") == "selected" else None


def _row_scores(rows, arm):
    joint, legs = [], {}
    for row in rows:
        if not (case := _case_for(row, arm)):
            continue
        grade = row["grades"].get(case["id"])
        outcome = _TERMINAL_EXACT.get(row["statuses"][case["id"]])
        if outcome is not None:
            joint.append((case["probability"], outcome))
        if not grade or row["statuses"][case["id"]] in {"grade_mismatch", "unverified_exact_grade"}:
            continue
        for leg in grade["legs"]:
            actual = _TERMINAL_EXACT.get(leg["status"])
            probability = leg.get("probability")
            key = SlateLeg.parse(leg).leg_id
            if actual is not None and _prob(probability) and _verified_leg(leg, row["publication"]["published_at"]):
                legs.setdefault(key, (probability, actual))
    return {"joint": _scores(joint), "conditions": _scores(list(legs.values()))}


def _blocks(records):
    """Join local days linked by a cross-day slate before resampling."""
    groups = {}
    for row in records:
        days = row["game_days"]
        if not days:
            continue
        union = set(days).union(*(groups.get(day, set()) for day in days))
        groups.update((day, union) for day in union)
    return {day: min(group) for day, group in groups.items()}


def _sum_costs(procedures):
    totals = Counter()
    for procedure in procedures:
        for field, value in procedure.get("cost", {}).items():
            if isinstance(value, Real) and not isinstance(value, bool) and isfinite(value):
                totals[field] += value
    return dict(totals)


def _population_quality(cases):
    n = len(cases)
    support = [value for case in cases for value in case.get("quality", {}).get("support_observations", ())]
    legs = [leg for case in cases for leg in case["legs"]]
    categories = Counter(leg["stat"] if leg["market_type"] == "player_prop" else leg["market_type"] for leg in legs)
    return {"candidates": n, "experimental_combinations": sum(not case["validated"] for case in cases),
            "mean_joint_probability": sum(case["probability"] for case in cases) / n if n else None,
            "mean_leg_probability": sum(leg["probability"] for leg in legs) / len(legs) if legs else None,
            "player_legs": sum(case.get("quality", {}).get("player_legs", 0) for case in cases),
            "uncertain_player_legs": sum(case.get("quality", {}).get("uncertain_player_legs", 0) for case in cases),
            "known_player_support": len(support),
            "mean_player_support": sum(support) / len(support) if support else None,
            "categories": dict(categories)}


def _outcome_interval(studies, arm, blocks):
    outcomes, dates = [], []
    for row in studies:
        case = _case_for(row, arm)
        status = row["statuses"][case["id"]]
        outcomes.append(_TERMINAL_EXACT[status])
        dates.append(blocks[min(row["game_days"])])
    if not dates:
        return None
    interval = paired_day_bootstrap(dates, outcomes)
    return {"lower": interval["lower"], "upper": interval["upper"], "days": len(set(dates))}


def comparison_summary(store, *, limit=200, now=None):
    """Report matched outcomes and explicit coverage from immutable pregame receipts."""
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("Comparison limit must be between 1 and 500")
    now = _stamp(store.now() if now is None else now)
    studies, issues = [], Counter()
    for row in _read_studies(store, now, limit):
        try:
            study = row["comparison"]
            publication = row["publication"]
            if reason := _published_study(study, row["request"], publication):
                issues[reason] += 1
                continue
            choices = {case["id"]: case for case in study["population"]}
            game_ids = frozenset(gid for case in choices.values() for gid in case["game_ids"])
            game_days = _game_days(game_ids, publication, row["zone"] or "America/Chicago")
            grade = row.get("grade") or {}
            graded = {case["id"]: case for case in grade.get("forecasts", ())}
            statuses = {case["id"]: _grade_status(case, graded.get(case["id"]), publication["published_at"])
                        for case in choices.values()}
        except (KeyError, TypeError, ValueError):
            issues["invalid_archive_record"] += 1
            continue
        studies.append(row | {"population": choices, "grades": graded, "statuses": statuses,
                              "game_ids": game_ids, "game_days": game_days})
    studies.sort(key=lambda row: (row["publication"]["published_at"], row["id"]))
    unique = {}
    for study in studies:
        if study["game_ids"]:
            prior = unique.setdefault(study["game_ids"], study)
            # Prefer a recorded, fully executed comparison using only its pregame decisions.
            complete = lambda item: all(arm["status"] in {"selected", "abstained"}
                                        for arm in item["comparison"]["arms"].values())
            if not complete(prior) and complete(study):
                unique[study["game_ids"]] = study
    cohort = list(unique.values())
    blocks = _blocks(cohort)

    def scored(row, arm):
        case = _case_for(row, arm)
        return case is not None and row["statuses"][case["id"]] in _TERMINAL_EXACT

    matched = [row for row in cohort if all(scored(row, arm) for arm in ARMS)]
    arms, paired = {}, {}
    for arm, label in ARMS.items():
        procedures = [row["comparison"]["arms"][arm] for row in studies]
        decisions = Counter(proc["status"] for proc in procedures)
        chosen = [_case_for(row, arm) for row in studies if row["comparison"]["arms"][arm]["status"] == "selected"]
        quality = _population_quality(chosen)
        totals = _sum_costs(procedures)
        selected = decisions["selected"]
        validated_abstentions = sum(proc["status"] in {"abstained", "selected"} and not proc.get("validated")
                                     for proc in procedures)
        arms[arm] = {"label": label, "decisions": dict(decisions), "selected": selected,
                     "eligible_candidates": sum(len(row["population"]) for row in studies),
                     "coverage": selected / len(studies) if studies else None,
                     "abstention_rate": decisions["abstained"] / len(studies) if studies else None,
                     "validated_abstentions": validated_abstentions,
                     "validated_abstention_rate": validated_abstentions / len(studies) if studies else None,
                     "categories": quality["categories"], "lengths": dict(Counter(len(case["legs"]) for case in chosen)),
                     "selected_quality": quality,
                     "cost_totals": totals, "observed": _row_scores(cohort, arm), "matched": _row_scores(matched, arm),
                     "matched_joint_rate_interval": _outcome_interval(matched, arm, blocks)}
        if arm == "engine":
            continue
        pairs = [row for row in cohort if scored(row, arm) and scored(row, "engine")]
        changes, log_changes, rate_changes, days, overlaps, exact_matches = [], [], [], [], [], 0
        for pair in pairs:
            baseline, contender = _case_for(pair, "engine"), _case_for(pair, arm)
            a = _TERMINAL_EXACT[pair["statuses"][baseline["id"]]]
            b = _TERMINAL_EXACT[pair["statuses"][contender["id"]]]
            changes.append((baseline["probability"] - a) ** 2 - (contender["probability"] - b) ** 2)
            old_likelihood = baseline["probability"] if a else 1 - baseline["probability"]
            new_likelihood = contender["probability"] if b else 1 - contender["probability"]
            log_changes.append(log(max(new_likelihood, 1e-15)) - log(max(old_likelihood, 1e-15)))
            rate_changes.append(b - a)
            days.append(blocks[min(pair["game_days"])])
            overlaps.append(_jaccard({leg["leg_id"] for leg in baseline["legs"]},
                                     {leg["leg_id"] for leg in contender["legs"]}))
            exact_matches += baseline["id"] == contender["id"]
        paired[arm] = {"slates": len(pairs), "day_groups": len(set(days)),
                       "average_brier_improvement": sum(changes) / len(changes) if pairs else None,
                       "grouped_interval": paired_day_bootstrap(days, changes) if pairs else None,
                       "average_log_loss_improvement": sum(log_changes) / len(log_changes) if pairs else None,
                       "grouped_log_loss_interval": paired_day_bootstrap(days, log_changes) if pairs else None,
                       "success_rate_difference": sum(rate_changes) / len(rate_changes) if pairs else None,
                       "same_selection": exact_matches,
                       "mean_leg_overlap": sum(overlaps) / len(overlaps) if overlaps else None}
    return {"environment": store.environment, "as_of": now, "registered_studies": len(studies),
            "unique_slates": len(cohort), "overlapping_slate_repeats": len(studies) - len(cohort),
            "matched_scored_studies": len(matched),
            "matched_game_day_groups": len({blocks[min(row["game_days"])] for row in matched}),
            "eligible_population_quality": _population_quality([case for row in studies for case in row["population"].values()]),
            "issues": dict(issues), "arms": arms, "paired_vs_engine": paired}


def _expectation_key(row):
    return (row.get("game_id"), row.get("player_id"), row.get("subject"), row.get("metric"),
            row.get("evidence_kind"), row.get("expected"), tuple(row.get("interval") or ()))


def _audit_scores(cases):
    unweighted_cases = {}
    conditions = {}
    for case in cases:
        grade = case.get("grade")
        if not grade or case["status"] in {"grade_mismatch", "unverified_exact_grade"}:
            continue
        original = case["original"]
        legs = grade.get("legs") or ()
        identities = tuple(sorted(SlateLeg.parse(leg).leg_id for leg in legs))
        if case["status"] in _TERMINAL_EXACT:
            unweighted_cases.setdefault(identities, (case, _TERMINAL_EXACT[case["status"]]))
        for leg in legs:
            if (leg.get("status") in _TERMINAL_EXACT and _prob(leg.get("probability"))
                    and _verified_leg(leg, case["published_at"])):
                conditions.setdefault(SlateLeg.parse(leg).leg_id, (leg["probability"], _TERMINAL_EXACT[leg["status"]]))
    scored = list(unweighted_cases.values())
    groups = _blocks([case for case, _ in scored])
    dates = [groups[min(case["game_days"])] for case, _ in scored]
    outcomes = [outcome for _, outcome in scored]
    grouped = paired_day_bootstrap(dates, outcomes) if dates else {}
    return {"joint_unique_combinations": _scores([(case["original"]["probability"], outcome) for case, outcome in scored]),
            "conditions_unique_exact_events": _scores(list(conditions.values())),
            "joint_success_interval": {"lower": grouped.get("lower"), "upper": grouped.get("upper"),
                                       "game_day_groups": len(set(dates))}}


def audit_predictions(store, *, now=None):
    """Export genuine Phase 5 combinations and check that the displayed card matches its grade."""
    now = _stamp(store.now() if now is None else now)
    summary = {"environment": store.environment, "as_of": now, "research_sessions": 0,
               "official_combinations": 0, "sessions": [], "issues": {}}
    if store.environment != "production":
        return summary
    counts = store._read("SELECT COUNT(*) AS n FROM analyses WHERE created_at <= ?", (now,))
    summary["research_sessions"] = counts[0]["n"] if counts else 0
    issues = Counter()
    for run_id, publication in store.publications():
        if _stamp(publication["published_at"]) > now:
            continue
        combined = [row for row in publication.get("forecasts", ()) if len(row.get("legs") or ()) > 1]
        if not combined:
            continue
        record = store.get(run_id, events=False)
        if record["request"].get("register") is not True:
            continue
        report = record.get("report") or {}
        final = report.get("final_prediction") or {}
        alternatives = final.get("alternatives") or ()
        displayed = final.get("primary") or next(iter(alternatives), None)
        analysis = report.get("analysis") or {}
        snapshot = report.get("snapshot") or {}
        evidence = snapshot.get("evidence") or {}
        candidates = {case["id"]: case for case in snapshot.get("candidates", ())}
        grades = [grade for grade in store.grades(run_id) if _stamp(grade["evaluated_at"]) <= now]
        latest = grades[-1] if grades else {}
        verified = {case["id"]: case for case in latest.get("forecasts", ())}
        measurements = {_expectation_key(item): item for item in latest.get("expectations", ())}
        cases = []
        for case in combined:
            identifier = case["id"]
            if not _before_games(case, publication):
                issues["unverified_pregame_clock"] += 1
                continue
            is_displayed = bool(displayed and displayed["id"] == identifier)
            original_card = case.get("consolidated_prediction")
            exact = ((is_displayed and _same_contract(case, displayed)
                      and (original_card is None or original_card == displayed)) if is_displayed else None)
            if is_displayed and not exact:
                issues["display_contract_mismatch"] += 1
            details = candidates.get(identifier) or {}
            refs = details.get("evidence_ids") or ()
            specialists = {analyst: [row for row in finding.get("conditions", ()) if row.get("candidate_id") == identifier]
                           for analyst, finding in (analysis.get("analysts") or {}).items()}
            grade = verified.get(identifier)
            status = _grade_status(case, grade, publication["published_at"])
            if status in {"grade_mismatch", "unverified_exact_grade"}:
                issues[status] += 1
            cases.append({
                "id": identifier, "title": details.get("title") or (original_card or {}).get("title"),
                "displayed": is_displayed, "display_matches_publication": exact,
                "published_at": publication["published_at"],
                "game_days": sorted(_game_days({leg["game_id"] for leg in case["legs"]}, publication,
                                               snapshot.get("timezone") or "America/Chicago")),
                "original": case, "grade": grade, "status": status, "evaluated_at": latest.get("evaluated_at"),
                "analyst_findings": {key: value for key, value in specialists.items() if value},
                "head_conclusion": next((row.get("conclusion") for row in specialists.get("head", ())), None),
                "supporting_evidence": [evidence[key] for key in refs if key in evidence and evidence[key].get("stance") == "supporting"],
                "contradicting_evidence": [evidence[key] for key in refs if key in evidence and evidence[key].get("stance") == "contradicting"],
                "disagreements": [row for row in analysis.get("disagreements", ()) if row.get("candidate_id") == identifier],
                "evaluated_expectations": [measurements[key] for row in (details.get("settlement") or {}).get("expectations", ())
                                          if (key := _expectation_key(row)) in measurements],
            })
        if displayed and not any(case["displayed"] for case in cases):
            issues["displayed_combination_not_published"] += 1
        if cases:
            summary["sessions"].append({"id": run_id, "created_at": record["created_at"],
                                        "published_at": publication["published_at"], "model": record["request"].get("model"),
                                        "combinations": cases})
            summary["official_combinations"] += len(cases)
    cases = [case for run in summary["sessions"] for case in run["combinations"]]
    values = [(case["original"]["probability"], _TERMINAL_EXACT[case["status"]]) for case in cases
              if case["status"] in _TERMINAL_EXACT]
    summary["statuses"] = dict(Counter(case["status"] for case in cases))
    summary["joint"] = _scores(values)
    summary["displayed"] = sum(case["displayed"] for case in cases)
    summary |= _audit_scores(cases)
    summary["issues"] = dict(issues)
    return summary
