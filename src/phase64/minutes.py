"""Calibrate conditional NBA playing-time intervals from prior verified finals."""

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import json
from math import ceil, isfinite
from numbers import Real
from pathlib import Path

import numpy as np

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase2.ledger import Ledger
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import regression_metrics
from src.phase62.errors import _measured, latest_evaluations
from src.phase63.minutes import DEFAULT_GROUPS, _bank, _local_day, _source, minutes_context


VERSION = "phase64-minutes-interval-v1"
TARGET = .8
MIN_DATES = 5
MIN_ROWS = 160
MINUTES_LIMIT = 78.
REPLAY_DAYS = 50
DEFAULT_METHOD = "pooled_endpoint"
TRIAL_METHODS = (DEFAULT_METHOD, "scaled_endpoint", "separate_tails")


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _game_date(cutoff):
    return _local_day(cutoff).date().isoformat()


def _confirmed_workload(features, cutoff):
    evidence = features.get("workload_evidence") or {}
    if evidence.get("status") != "confirmed" or not evidence.get("source"):
        return {}
    try:
        if any(not evidence.get(clock) or timestamp(evidence[clock]) > timestamp(cutoff)
               for clock in ("published_at", "retrieved_at")):
            return {}
    except (TypeError, ValueError, OverflowError):
        return {}
    return evidence


def _replay(root, at, environment, *, ablations=False):
    ledger = Ledger(root, environment=environment)
    first = _game_date(at - timedelta(days=REPLAY_DAYS))
    visible, _ = latest_evaluations(ledger.evaluations(official_only=True, model_only=True, history=True, since=first), at)
    eligible = [row for row in visible if row["evaluation_status"] == "evaluated" and row["outcome"] in (0, 1)]
    measurements = _measured(root, environment, eligible)
    by_date = defaultdict(dict)
    for row in eligible:
        measurement = measurements.get((row["snapshot_id"], row["prediction_id"], row["box_revision"]), {}).get("minutes") or {}
        expected, actual = measurement.get("expected"), measurement.get("actual")
        if _finite(expected) and _finite(actual) and 0 < actual <= MINUTES_LIMIT:
            identity = row["game_id"], row["player_id"]
            by_date[row["game_date"]].setdefault(identity, (row, float(expected), float(actual)))
    if not by_date:
        return []
    source = _source(ParquetStore(root).view(), at)
    cases = []
    for day, items in sorted(by_date.items()):
        cutoff = min(timestamp(row["cutoff_at"]) for row, *_ in items.values())
        subjects = {row["player_id"] for row, *_ in items.values()}
        subjects |= {teammate for row, *_ in items.values() for teammate in (row.get("context_features") or {}).get(
            "confirmed_unavailable_teammate_ids", ())}
        bank = _bank(source, cutoff, subjects=subjects)
        for row, reference, actual in items.values():
            game = {"tipoff_at": row["scheduled_tipoff_at"], "actual_tipoff_at": row.get("actual_tipoff_at")}
            context = minutes_context(bank, game, [row], cutoff=row["cutoff_at"]).get(row["player_id"], {})
            if not (minutes := context.get("minutes")):
                continue
            frozen = row.get("context_features") or {}
            role = frozen.get("recent_start_fraction")
            workload = _confirmed_workload(frozen, row["cutoff_at"])
            restriction = workload.get("minutes_cap")
            case = {"day": day, "cutoff_at": row["cutoff_at"], "available_at": row["evaluated_at"], "actual": actual,
                    "v62": reference, "mean": minutes["mean"], "p10": minutes["p10"], "p50": minutes["p50"],
                    "p90": minutes["p90"], "sd": minutes["sd"], "lineup": context["lineup"]["status"],
                    "availability": context["availability"],
                    "role": "unknown" if role is None else "starter" if role >= .8 else "bench" if role <= .2 else "variable",
                    "rotation_observed": context["coach_substitution_patterns"]["status"] != "unavailable",
                    "verified_restriction": _finite(restriction) and 0 < restriction <= MINUTES_LIMIT,
                    "verified_injury_return": workload.get("returning_from_injury") is True}
            if ablations:
                case["point_trials"] = _point_trials(bank, game, row, context, minutes)
            cases.append(case)
    return cases


def _point_trials(bank, game, row, context, minutes):
    mean = minutes["mean"]
    shift = role_shift_estimate(minutes)
    changes = {"empirical_median": minutes["p50"], "mean_median_blend": (mean + minutes["p50"]) / 2,
               "recent_role_shift": mean if shift is None else shift}
    modes = {"without_role": tuple(group for group in DEFAULT_GROUPS if group != "role"),
             "without_rest": tuple(group for group in DEFAULT_GROUPS if group != "rest"),
             "without_competitiveness": tuple(group for group in DEFAULT_GROUPS if group != "environment"),
             "absence_scenario": (*DEFAULT_GROUPS, "injury")}
    for method, groups in modes.items():
        if method == "absence_scenario" and minutes.get("absence_scenario_minutes") is None:
            changes[method] = mean
            continue
        estimate = minutes_context(bank, game, [row], cutoff=row["cutoff_at"], groups=groups)[row["player_id"]]["minutes"]
        changes[method] = estimate["mean"]
    if context["coach_substitution_patterns"]["status"] != "unavailable":
        changes["rotation_observed_role_shift"] = changes["recent_role_shift"]
    else:
        changes["rotation_observed_role_shift"] = mean
    return changes


def role_shift_estimate(minutes):
    """Estimate a small exploratory minutes change after a sustained historical role shift."""
    mean = minutes.get("mean")
    current = (minutes.get("minutes_mean_by_window") or {}).get("3")
    movement = minutes.get("recent_start_share_change")
    if not all(_finite(value) for value in (mean, current, movement)):
        return None
    gap = current - mean
    if abs(movement) < .35 or movement * gap <= 0:
        return None
    return float(np.clip(mean + .35 * np.clip(gap, -6., 6.), 0., MINUTES_LIMIT))


def _quantile(scores, target):
    ordered = sorted(scores)
    index = min(len(ordered), ceil((len(ordered) + 1) * target)) - 1
    return float(ordered[index])


def _spread(sd):
    return min(10., max(3., sd))


def fit_calibration(cases, *, cutoff, day=None, minimum_dates=MIN_DATES, minimum_rows=MIN_ROWS):
    """Fit only to earlier game dates whose exact final labels were known at cutoff."""
    at = timestamp(cutoff)
    day = min(day, _game_date(at)) if day is not None else _game_date(at)
    known = [case for case in cases if case["day"] < day and timestamp(case["available_at"]) < at]
    dates = {case["day"] for case in known}
    bank = {"version": VERSION, "fit_cutoff": at.isoformat(), "fit_through_game_day": max(dates, default=None),
            "game_days": len(dates), "rows": len(known), "nominal_coverage": TARGET, "methods": {},
            "status": "insufficient_history"}
    if len(known) < minimum_rows or len(dates) < minimum_dates:
        return bank
    misses = [(case["p10"] - case["actual"], case["actual"] - case["p90"], _spread(case["sd"])) for case in known]
    symmetric = _quantile([max(left, right) for left, right, _ in misses], TARGET)
    scaled = _quantile([max(left, right) / spread for left, right, spread in misses], TARGET)
    tail_target = (1 + TARGET) / 2
    bank["methods"] = {DEFAULT_METHOD: {"lower_delta": symmetric, "upper_delta": symmetric, "scaled": False},
                       "scaled_endpoint": {"lower_delta": scaled, "upper_delta": scaled, "scaled": True},
                       "separate_tails": {"lower_delta": _quantile([entry[0] for entry in misses], tail_target),
                                          "upper_delta": _quantile([entry[1] for entry in misses], tail_target), "scaled": False}}
    bank["status"] = "ready"
    return bank


def build_calibration_bank(root, *, cutoff, environment="production"):
    """Stage a local training receipt for published analyst and challenger intervals."""
    at = timestamp(cutoff)
    # Persisted boxes and ledger receipts supply their own known-at times. The outer
    # report bank supplies ready-at separately so a late file cannot enter a final job.
    return fit_calibration(_replay(Path(root), at, environment), cutoff=at)


def calibrated_interval(minutes, bank, *, cutoff, method=DEFAULT_METHOD):
    """Return a calibrated interval and provenance, or no usable prior calibration."""
    if (not minutes or bank.get("version") != VERSION or bank.get("status") != "ready"
            or not all(_finite(minutes.get(key)) for key in ("p10", "p50", "p90", "sd"))):
        return None
    at = timestamp(cutoff)
    as_of = _game_date(at)
    if timestamp(bank["fit_cutoff"]) > at or bank["fit_through_game_day"] >= as_of:
        return None
    if not (estimate := bank["methods"].get(method)):
        return None
    scale = _spread(minutes["sd"]) if estimate["scaled"] else 1.
    lower = max(0., min(minutes["p50"], minutes["p10"] - scale * estimate["lower_delta"]))
    upper = min(MINUTES_LIMIT, max(minutes["p50"], minutes["p90"] + scale * estimate["upper_delta"]))
    return {"p10": lower, "p90": upper, "nominal_coverage": bank["nominal_coverage"],
            "method": method, "calibration_version": VERSION, "fit_cutoff": bank["fit_cutoff"],
            "fit_through_game_day": bank["fit_through_game_day"], "rows": bank["rows"], "game_days": bank["game_days"],
            "interpretation": "Empirical forecast interval adjusted using prior verified playing-time errors. Conditional on participation."}


def calibrate_context(contexts, bank, *, cutoff):
    """Copy staged minutes contexts with interval calibration and empirical support preserved."""
    output = {}
    for player, context in contexts.items():
        minutes = context.get("minutes")
        interval = calibrated_interval(minutes, bank, cutoff=cutoff)
        if interval is None:
            output[player] = context
            continue
        projected = minutes | {"raw_p10": minutes["p10"], "raw_p90": minutes["p90"],
                               "p10": interval["p10"], "p90": interval["p90"], "calibration": interval}
        if (shift := role_shift_estimate(minutes)) is not None:
            projected["experimental_role_shift"] = {"expected_minutes": shift, "reference_minutes": minutes["mean"],
                "status": "historical_research_only", "source": "Prior start-share and recent minutes moved in the same direction"}
        output[player] = context | {"minutes": projected}
    return output


def _metrics(rows, lower, upper):
    actual = np.asarray([row["actual"] for row in rows])
    lo, hi = np.asarray(lower), np.asarray(upper)
    lower_miss, upper_miss = np.maximum(lo - actual, 0), np.maximum(actual - hi, 0)
    score = hi - lo + (2 / (1 - TARGET)) * (lower_miss + upper_miss)
    return regression_metrics(actual, [row["mean"] for row in rows], lower=lo, upper=hi) | {
        "interval_score": float(np.mean(score)), "below_interval": float(np.mean(lower_miss > 0)),
        "above_interval": float(np.mean(upper_miss > 0))}


def benchmark(root, as_of, *, environment="production"):
    """Walk forward from a fixed five-date warmup, fitting each date only on prior labels."""
    at = timestamp(as_of)
    cases = _replay(Path(root), at, environment, ablations=True)
    by_day = defaultdict(list)
    for case in cases:
        by_day[case["day"]].append(case)
    held_out, folds = [], []
    for day, batch in sorted(by_day.items()):
        cutoff = min(timestamp(case["cutoff_at"]) for case in batch)
        bank = fit_calibration(cases, cutoff=cutoff, day=day)
        if bank["status"] != "ready":
            continue
        folds.append({"date": day, "train_rows": bank["rows"], "train_dates": bank["game_days"],
                      "known_through": bank["fit_through_game_day"], "test_rows": len(batch)})
        for case in batch:
            estimates = {method: calibrated_interval(case, bank, cutoff=case["cutoff_at"], method=method)
                         for method in TRIAL_METHODS}
            held_out.append(case | {"trial": estimates})
    if not held_out:
        return {"status": "no_matched_forward_test", "as_of": at.isoformat(), "external_requests": 0,
                "matched_rows": len(cases), "matched_dates": len(by_day), "folds": folds}

    def report(trials):
        raw = _metrics(trials, [row["p10"] for row in trials], [row["p90"] for row in trials])
        methods = {method: _metrics(trials, [row["trial"][method]["p10"] for row in trials],
                                    [row["trial"][method]["p90"] for row in trials]) for method in TRIAL_METHODS}
        changes = [int(row["trial"][DEFAULT_METHOD]["p10"] <= row["actual"] <= row["trial"][DEFAULT_METHOD]["p90"])
                   - int(row["p10"] <= row["actual"] <= row["p90"]) for row in trials]
        return {"v63": raw, "v64": methods[DEFAULT_METHOD], "interval_trials": methods,
                "game_dates": len({row["day"] for row in trials}),
                "paired_coverage_change_95pct": paired_day_bootstrap([row["day"] for row in trials], changes)}

    point_trials = {}
    for name in held_out[0]["point_trials"]:
        paired = np.asarray([abs(row["point_trials"][name] - row["actual"]) - abs(row["mean"] - row["actual"])
                             for row in held_out])
        point_trials[name] = regression_metrics([row["actual"] for row in held_out],
                                                [row["point_trials"][name] for row in held_out]) | {
            "paired_mae_change": float(paired.mean()), "paired_date_95pct": paired_day_bootstrap([row["day"] for row in held_out], paired),
            "changed_rows": sum(abs(row["mean"] - row["point_trials"][name]) > 1e-10 for row in held_out)}
    return {"status": "matched_walk_forward_locked_replay", "version": VERSION, "as_of": at.isoformat(), "external_requests": 0,
            "matched_rows": len(cases), "matched_dates": len(by_day), "folds": folds, "coverage_target": TARGET,
            "default_method": DEFAULT_METHOD, "scored": report(held_out), "point_trials": point_trials,
            "roles": {role: report([row for row in held_out if row["role"] == role]) for role in sorted({row["role"] for row in held_out})},
            "observed_lineups": dict(Counter(row["lineup"] for row in held_out)),
            "observed_availability": dict(Counter(row["availability"] for row in held_out)),
            "verified_rotation_rows": sum(row["rotation_observed"] for row in held_out),
            "verified_minutes_restriction_rows": sum(row["verified_restriction"] for row in held_out),
            "verified_injury_return_rows": sum(row["verified_injury_return"] for row in held_out),
            "scope": "Exact archived official player-game forecasts matched to final-box minutes. Only earlier game dates with "
                     "verified outcome receipts preceding the forecast cutoffs contribute calibration scores. Test dates must meet "
                     "the fixed minimum training sample. Coverage is empirical and conditional on participation. Point trials "
                     "are exploratory and production continues to use validated artifacts."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--as-of")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.root, args.as_of or utc_now())
    atomic_bytes(args.output, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
