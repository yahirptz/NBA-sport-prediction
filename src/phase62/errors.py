"""Read dated, verified outcomes against frozen statistical and AI forecasts."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
import json
from math import isfinite
from pathlib import Path
import sqlite3

from src.phase1.storage import atomic_bytes, timestamp, utc_now
from src.phase2.config import ServiceSettings
from src.phase2.ledger import Ledger
from src.phase3.deployment import drift_report, paired_day_bootstrap
from src.phase3.training import probability_metrics
from src.phase42.ledger import SlateLedger
from src.phase44.errors import VERSION as RELIABILITY_VERSION
from src.phase5.accountability import analyst_profiles
from src.phase5.comparison import comparison_summary
from src.phase5.memory import collective_learning
from src.phase5.store import AnalysisStore
from src.phase61.history import prediction_history


SCHEMA = "phase62-prediction-error-audit-v1"
MIN_CONTEXT_ROWS, MIN_CONTEXT_DATES = 30, 5
TERMINAL = {"won", "lost", "push", "void"}
SCORED = {"won": 1, "lost": 0}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _market(stat, operator, threshold):
    return f"{stat} {operator} {threshold:g}"


def _time(value):
    try:
        return timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None


def latest_evaluations(records, at):
    """Take one source revision per official snapshot and prediction as of the audit."""
    latest, excluded = {}, Counter()
    for row in records:
        created, cutoff, tip, actual, observed = (
            _time(row.get(key)) for key in ("created_at", "cutoff_at", "scheduled_tipoff_at", "actual_tipoff_at", "evaluated_at")
        )
        if observed is None or observed > at:
            excluded["no_revision_at_cutoff"] += 1
            continue
        if (created is None or cutoff is None or tip is None or not cutoff <= created < tip
                or actual is not None and created >= actual or observed <= created or not row.get("box_revision")):
            excluded["unverified_pregame_or_result_clock"] += 1
            continue
        identity = row["snapshot_id"], row["prediction_id"]
        previous = latest.get(identity)
        if previous is None or observed >= previous[0]:
            latest[identity] = observed, row
    return [row for _, row in latest.values()], dict(excluded)


def _measured(root, environment, records):
    directory = Path(root) / "phase44" / environment / RELIABILITY_VERSION / "games"
    revisions = {(row["game_id"], row["snapshot_id"], row["box_revision"]) for row in records}
    results = {}
    for game, snapshot, revision in revisions:
        path = directory / game / f"{snapshot}-{revision}.json"
        if path.is_file():
            for row in json.loads(path.read_bytes()).get("records", ()):
                results[(snapshot, row["prediction_id"], revision)] = row.get("measured") or {}
    return results


def _factor(row, measurements):
    inputs, features, actual = (row.get(key) or {} for key in ("context_features", "features", "actual"))
    result = {}
    if isinstance(row.get("home"), bool):
        result["venue"] = "home" if row["home"] else "away"
    rest = inputs.get("days_rest")
    back_to_back = inputs.get("back_to_back")
    if back_to_back in (True, 1):
        result["rest_days"] = "back_to_back"
    elif _finite(rest) and rest >= 0:
        result["rest_days"] = "zero_full_days" if rest == 0 else "one_day" if rest == 1 else "two_or_more"
    if (availability := row.get("availability")) not in (None, "missing", "unknown"):
        result["pregame_availability"] = availability
    if inputs.get("reported_availability_count", 0):
        result["teammate_availability"] = "confirmed_absence" if inputs.get("confirmed_unavailable_teammate_ids") else "no_confirmed_absence_in_report"
    starter = inputs.get("expected_starter")
    observed_start = actual.get("started")
    if isinstance(starter, bool):
        result["expected_start"] = "starter" if starter else "reserve"
        if isinstance(observed_start, bool) and actual.get("played") is True:
            result["postgame_start_discrepancy"] = "matched" if starter == observed_start else "changed"
    recent_start = inputs.get("recent_start_fraction")
    if _finite(recent_start) and (inputs.get("recent_start_observations") or 0) >= 5:
        result["historical_start_role"] = "usual_starter" if recent_start >= .8 else "usual_reserve" if recent_start <= .2 else "variable"
    if isinstance(inputs.get("recent_team_change"), bool):
        result["recent_team_change"] = "changed" if inputs["recent_team_change"] else "stable"
    if _finite(minutes := (measurements.get("minutes") or {}).get("expected")):
        result["pregame_projected_minutes"] = "below_15" if minutes < 15 else "15_to_under_25" if minutes < 25 else "25_plus"
    allowance = inputs.get("opponent_points_allowed_10")
    if _finite(allowance):
        result["pregame_opponent_points_allowed_last10"] = "below_110" if allowance < 110 else "110_to_118" if allowance <= 118 else "above_118"
    target = row["target"]
    recent, season = features.get(f"mean_{target}_10"), features.get(f"season_{target}")
    if _finite(recent) and _finite(season):
        delta = recent - season
        result["recent_vs_season"] = "above" if delta > 1 else "below" if delta < -1 else "within_one"
    projected_margin = (measurements.get("home_margin") or {}).get("expected")
    if _finite(projected_margin):
        result["pregame_margin_proxy"] = "absolute_10_plus" if abs(projected_margin) >= 10 else "under_10"
    margin = (measurements.get("home_margin") or {}).get("actual")
    if _finite(margin):
        result["postgame_final_margin"] = "absolute_20_plus" if abs(margin) >= 20 else "under_20"
    residual = (measurements.get("minutes") or {}).get("actual_minus_expected")
    if _finite(residual):
        result["postgame_minutes_residual"] = "actual_below_by_5_plus" if residual <= -5 else "actual_above_by_5_plus" if residual >= 5 else "within_5"
    return result


def _sample(items):
    n = len(items)
    dates = len({row["game_date"] for row in items})
    result = {"rows": n, "dates": dates, "games": len({row["game_id"] for row in items})}
    if n:
        residuals = [row["probability"] - row["outcome"] for row in items]
        result |= {"hits": sum(row["outcome"] for row in items), "classification_correct": sum(row["correct"] for row in items),
                   "brier": sum(value ** 2 for value in residuals) / n, "mean_probability_minus_outcome": sum(residuals) / n}
    return result


def _scores(items):
    result = probability_metrics([row["outcome"] for row in items], [row["probability"] for row in items])
    true_positives = sum(row["predicted_class"] == row["outcome"] == 1 for row in items)
    positive_forecasts = sum(row["predicted_class"] == 1 for row in items)
    positive_outcomes = sum(row["outcome"] for row in items)
    return result | {"precision": true_positives / positive_forecasts if positive_forecasts else None,
                     "recall": true_positives / positive_outcomes if positive_outcomes else None}


def _cohorts(items, measurements):
    subjects = defaultdict(list)
    contexts = defaultdict(list)
    coverage = Counter()
    for row in items:
        market = _market(row["target"], row["operator"], row["threshold"])
        for dimension, identity in (("player", row.get("player_name")), ("team", row.get("team")), ("opponent", row.get("opponent"))):
            if identity:
                subjects[dimension, identity, market, row["model_version"]].append(row)
        for factor, state in _factor(row, measurements.get((row["snapshot_id"], row["prediction_id"], row["box_revision"]), {})).items():
            coverage[factor] += 1
            contexts[market, row["model_version"], factor, state].append(row)
    qualified = 0
    selected = []
    for (market, version, factor, state), group in sorted(contexts.items()):
        sample = _sample(group)
        enough = sample["rows"] >= MIN_CONTEXT_ROWS and sample["dates"] >= MIN_CONTEXT_DATES
        if enough:
            qualified += 1
        selected.append({"market": market, "model_version": version, "factor": factor, "state": state,
                         "phase": "postgame_diagnostic" if factor.startswith("postgame") else "captured_pregame",
                         "support": "qualified" if enough else "small_sample", **sample})
    for key, cohort in zip(sorted(contexts), selected, strict=True):
        if cohort["support"] == "qualified":
            group = contexts[key]
            cohort["simultaneous_bias_interval"] = paired_day_bootstrap(
                [row["game_date"] for row in group], [row["probability"] - row["outcome"] for row in group],
                confidence=1 - .05 / qualified, samples=1999)
    groups = [{"dimension": kind, "name": name, "market": market, "model_version": version, **_sample(group)}
              for (kind, name, market, version), group in sorted(subjects.items())]
    for field in ("pregame_availability", "expected_start", "postgame_start_discrepancy", "pregame_opponent_offensive_strength"):
        coverage.setdefault(field, 0)
    return {"factor_coverage": dict(coverage), "context_groups": selected, "player_and_team": groups,
            "sample_floors": {"rows": MIN_CONTEXT_ROWS, "dates": MIN_CONTEXT_DATES},
            "policy": "Bias and score differences are descriptive associations. Postgame covariates cannot serve as pregame inputs."}


def _primary(ledger, root, environment, at):
    history = ledger.evaluations(official_only=True, model_only=True, history=True)
    visible, exclusions = latest_evaluations(history, at)
    rows = [row for row in visible if row["evaluation_status"] == "evaluated" and row["outcome"] in (0, 1)
            and _finite(row["probability"])]
    measurements = _measured(root, environment, rows)
    by_market = defaultdict(list)
    for row in rows:
        by_market[_market(row["target"], row["operator"], row["threshold"]), row["model_version"]].append(row)
    scores = []
    for (market, model), items in sorted(by_market.items()):
        dates = sorted({row["game_date"] for row in items})
        prior, recent = set(dates[-28:-7]), set(dates[-7:])
        dated = [{"date": row["game_date"], "actual": row["outcome"], "prediction": row["probability"]} for row in items]
        scores.append({"market": market, "model_version": model, **_sample(items),
                       "metrics": _scores(items),
                       "estimated_positive": _sample([row for row in items if row["predicted_class"] == 1]),
                       "estimated_negative": _sample([row for row in items if row["predicted_class"] == 0]),
                       "drift": drift_report("classification", [row for row in dated if row["date"] in prior],
                                             [row for row in dated if row["date"] in recent])})
    measured = defaultdict(list)
    recorded = set()
    for row in rows:
        source = (row["snapshot_id"], row["prediction_id"], row["box_revision"])
        for stat, pair in measurements.get(source, {}).items():
            subject = row["team_id"] if stat == "team_points" else None if pair.get("kind") == "game_environment" else row["player_id"]
            identity = stat, row["game_id"], subject
            if identity in recorded or not _finite(pair.get("actual_minus_expected")):
                continue
            recorded.add(identity)
            measured[stat].append(pair["actual_minus_expected"])
    residuals = {stat: {"matched": len(values), "actual_minus_expected": sum(values) / len(values),
                        "mae": sum(map(abs, values)) / len(values)} for stat, values in sorted(measured.items())}
    counts = Counter(row["evaluation_status"] for row in visible)
    return {"locked_rows_with_result_receipt": len(visible), "status": dict(counts), "revision_exclusions": exclusions,
            **_sample(rows), "metrics": _scores(rows), "markets": scores, "measurement_residuals": residuals,
            "factors": _cohorts(rows, measurements)}


def _slate_rows(path, at):
    """Stream pregame paper conditions with their latest result at the audit cutoff."""
    if not path.is_file():
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='slate_results'").fetchone():
            return
        yield from db.execute("""
            SELECT s.id,s.mode,s.created_at,l.game_id,l.tipoff_at,
                   json_extract(l.leg,'$.market_type') AS market_type,json_extract(l.leg,'$.stat') AS stat,
                   json_extract(l.leg,'$.operator') AS operator,json_extract(l.leg,'$.probability') AS marginal,
                   CASE WHEN s.mode!='individual' THEN json_extract(s.forecast,'$.probability') END AS joint,
                   CASE WHEN s.mode!='individual' THEN json_extract(s.forecast,'$.independence') END AS independence,
                   CASE WHEN s.mode!='individual' THEN json_extract(s.forecast,'$.scope') END AS scope,
                   json_extract(o.outcome,'$.status') AS status,json_extract(o.outcome,'$.actual_value') AS value,b.kind
            FROM slate_selections s JOIN slate_legs l ON l.selection_id=s.id
            LEFT JOIN slate_leg_results o ON o.selection_id=s.id AND o.ordinal=l.ordinal AND o.batch_id=(
                SELECT r.batch_id FROM slate_leg_results r JOIN slate_results receipt ON receipt.id=r.batch_id
                WHERE r.selection_id=s.id AND r.ordinal=l.ordinal AND receipt.observed_at<=?
                    AND receipt.observed_at>s.created_at
                ORDER BY receipt.observed_at DESC,r.batch_id DESC LIMIT 1)
            LEFT JOIN slate_results b ON b.id=o.batch_id
            WHERE s.created_at<=? AND s.cutoff_at<=s.created_at AND s.created_at<s.lock_at
                AND NOT EXISTS (SELECT 1 FROM slate_legs late WHERE late.selection_id=s.id AND s.created_at>=late.tipoff_at)
            ORDER BY s.id,l.ordinal
        """, (at, at))


def _evaluation(members):
    n = len(members)
    if not n:
        return {"n": 0}
    probabilities, outcomes = zip(*members, strict=True)
    return probability_metrics(outcomes, probabilities)


def _joint_scores(cases):
    result = {}
    for scope, samples in sorted(cases.items()):
        if not samples:
            continue
        candidate = [(row[1], row[3]) for row in samples]
        baseline = [(row[2], row[3]) for row in samples]
        dates = [row[0] for row in samples]
        difference = [(p - outcome) ** 2 - (q - outcome) ** 2 for _, p, q, outcome in samples]
        result[scope] = {"candidate": _evaluation(candidate), "independence": _evaluation(baseline),
                         "dates": len(set(dates)), "candidate_minus_independence_brier": sum(difference) / len(difference),
                         "identical_probabilities": sum(abs(row[1] - row[2]) < 1e-12 for row in samples),
                         "paired_date_interval": paired_day_bootstrap(dates, difference)}
    return result


def _paper(ledger, at, zone):
    statuses, samples, joint, selections = defaultdict(Counter), defaultdict(list), defaultdict(list), defaultdict(Counter)
    for _, group in groupby(_slate_rows(ledger.path, at.isoformat(timespec="microseconds")), key=lambda row: row["id"]):
        legs = list(group)
        first = legs[0]
        mode = first["mode"]
        published = all(row["status"] in TERMINAL for row in legs)
        status = "pending"
        if published:
            outcomes = {row["status"] for row in legs}
            status = next(state for state in ("lost", "void", "push", "won") if state in outcomes)
        selections[mode][status] += 1
        for row in legs:
            market = row["stat"] if row["market_type"] == "player_prop" else row["market_type"]
            direction = {"moneyline": "win", "spread": "cover"}.get(market) or {
                "<": "under", "<=": "under", ">": "over", ">=": "over"
            }.get(row["operator"], "other")
            key = mode, market or "unknown", direction
            statuses[key][row["status"] or "pending"] += 1
            if row["status"] in SCORED and row["kind"] == "official" and _finite(row["value"]) and _finite(row["marginal"]):
                samples[key].append((row["marginal"], SCORED[row["status"]]))
        if (mode != "individual" and all(row["status"] in SCORED and row["kind"] == "official" and _finite(row["value"]) for row in legs)
                and _finite(first["joint"]) and _finite(first["independence"])):
            day = min(timestamp(row["tipoff_at"]).tz_convert(zone).date().isoformat() for row in legs)
            sample = (day, first["joint"], first["independence"], int(status == "won"))
            joint[first["scope"] or "unspecified"].append(sample)
    return {"selection_status": {mode: dict(counts) for mode, counts in selections.items()},
            "legs_by_market_direction": [{"mode": key[0], "market": key[1], "direction": key[2], "status": dict(statuses[key]),
                                          "metrics": _evaluation(samples[key])} for key in sorted(statuses)],
            "matched_exact_joint": _joint_scores(joint),
            "interpretation": "Overlapping paper selections can share a game or a leg. Intervals are descriptive, including shared dates."}


def _ai(store, at, zone):
    archive = prediction_history(store, zone=zone, as_of=at)
    study = comparison_summary(store, now=at)
    lessons = collective_learning(store, at=at, limit=1)
    profiles = analyst_profiles(store, as_of=at)
    return {"summary": archive["summary"], "roles": archive["roles"], "modes": archive["modes"], "categories": archive["categories"],
            "matched_studies": {key: study.get(key) for key in ("registered_studies", "unique_slates", "matched_scored_studies",
                                                                "matched_game_day_groups", "paired_vs_engine")},
            "analysts": [{key: row.get(key) for key in ("analyst_id", "name", "completed_sessions", "evaluated_expectations",
                                                       "correct_measurable_predictions", "incorrect_measurable_predictions",
                                                       "unresolved_predictions", "specialty_metrics", "lessons_retrieved",
                                                       "lessons_cited")} for row in profiles],
            "memory_counts": {key: lessons.get(key) for key in ("records", "individual_records", "shared_records", "active_records")}}


def analyze_errors(settings, *, now=None, include_paper=True):
    """Return reproducible aggregates using only already captured local evidence."""
    at = timestamp(utc_now() if now is None else now)
    root, env, zone = settings.phase1.root, settings.environment, settings.phase1.timezone
    result = {"schema": SCHEMA, "generated_at": at.isoformat(), "environment": env, "external_requests": 0,
              "production": _primary(Ledger(root, environment=env), root, env, at),
              "ai": _ai(AnalysisStore(root, environment=env), at, zone),
              "limitations": ["The official player ledger's labels are conditional on appearing in the game.",
                              "Pregame field coverage is measured. Missing opponent offensive strength, tracking or injury context has no causal substitute.",
                              "Relative performance by player, team, minute or rotation context cannot independently identify causes."]}
    if include_paper:
        result["paper"] = _paper(SlateLedger(root, environment=env), at, zone)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--as-of")
    args = parser.parse_args()
    document = analyze_errors(ServiceSettings.load(args.config, args.root), now=args.as_of)
    result = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        atomic_bytes(args.output, result.encode())
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
