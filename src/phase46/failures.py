"""Discover recurring discrepancies in revisioned, genuinely saved forecasts."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from src.phase1.storage import atomic_bytes, job_lock, timestamp, utc_now
from src.phase2.config import ServiceSettings
from src.phase2.ledger import Ledger
from src.phase3.deployment import paired_day_bootstrap
from src.phase44.errors import VERSION as ERROR_VERSION


MIN_DATES = 5
MIN_ROWS = 30
PREGAME_GROUPS = {
    "pregame_availability_uncertain", "confirmed_absent_teammate", "recent_team_change", "back_to_back",
    "usual_starter", "usual_reserve", "variable_starting_role", "projected_new_starter",
    "recent_under_15_minutes", "recent_15_to_under_25", "recent_25_plus_minutes",
    "under_15_prior_appearances", "probability_at_least_90_percent",
}
PLAYER_METRICS = {"minutes": 1.5, "fga": 1., "fg3a": .75, "fta": .75, "fg_pct": .05,
                  "fg3_pct": .05, "ft_pct": .05}
TEAM_METRICS = {"home_margin": 3., "total": 4.}


def failure_path(root, environment):
    return Path(root) / "phase46" / environment / "failures"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def _wire(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _capture(row, value):
    return {"game_id": row["game_id"], "date": row["game_date"], "box_revision": row["box_revision"],
            "snapshot_id": row["snapshot_id"], "prediction_id": row["prediction_id"], "player_id": row["player_id"],
            "value": value}


def _observations(records):
    binary, estimates, team_estimates = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for row in records:
        if row.get("status") != "evaluated" or row.get("outcome") not in (0, 1):
            continue
        flags = PREGAME_GROUPS.intersection(row.get("context_groups", ())) | {"all"}
        identity = row["game_id"], row["player_id"]
        if _finite(row.get("probability")):
            value = row["probability"] - row["outcome"]
            for flag in flags:
                scope = (row["target"], row["operator"], row["threshold"], row["model_version"], flag)
                binary[scope][identity] = _capture(row, value)
        for metric, estimate in row.get("measured", {}).items():
            value = estimate.get("actual_minus_expected")
            if not _finite(value):
                continue
            source = estimate.get("forecast_source", "saved projection")
            if metric in PLAYER_METRICS:
                for flag in flags - {"probability_at_least_90_percent"}:
                    estimates[metric, source, flag][identity] = _capture(row, value) | {
                        "source_model_version": row["model_version"]}
            elif metric in TEAM_METRICS:
                team_estimates[metric, source, "all"][row["game_id"]] = _capture(row, value)
    for scope, rows in binary.items():
        stat, operation, threshold, version, flag = scope
        yield {"kind": "probability_minus_outcome", "stat": stat, "scope": flag,
               "operator": operation, "threshold": threshold, "model_version": version}, list(rows.values()), .04
    for (metric, source, flag), rows in estimates.items():
        yield {"kind": "player_outcome_minus_projection", "stat": metric, "source": source, "scope": flag}, list(
            rows.values()), PLAYER_METRICS[metric]
    for (metric, source, flag), rows in team_estimates.items():
        yield {"kind": "game_outcome_minus_projection", "stat": metric, "source": source, "scope": flag}, list(
            rows.values()), TEAM_METRICS[metric]


def detect(records, *, minimum_rows=MIN_ROWS, minimum_dates=MIN_DATES):
    """Estimate predeclared residuals with date-clustered intervals and counterexamples."""
    qualified = []
    for scope, rows, tolerance in _observations(records):
        days = {item["date"] for item in rows}
        if len(rows) >= minimum_rows and len(days) >= minimum_dates:
            qualified.append((scope, rows, tolerance, sorted(days)))
    patterns = []
    for scope, rows, tolerance, days in sorted(qualified, key=lambda item: _wire(item[0])):
        ordered = sorted(rows, key=lambda item: (item["date"], item["game_id"], item["snapshot_id"], item["prediction_id"]))
        delta = [item["value"] for item in ordered]
        mean = sum(delta) / len(delta)
        interval = paired_day_bootstrap([item["date"] for item in ordered], delta, samples=1999,
                                       confidence=1 - .05 / len(qualified))
        direction = "positive" if mean > 0 else "negative"
        confidence = (interval["lower"] > 0 if mean > 0 else interval["upper"] < 0)
        if abs(mean) < tolerance or not confidence:
            continue
        examples = sorted(ordered, key=lambda item: item["value"], reverse=mean > 0)
        support = [item for item in examples if item["value"] * mean > 0]
        contrary = [item for item in reversed(examples) if item["value"] * mean <= 0]
        shape = scope | {"direction": direction}
        identity = sha256(_wire(shape)).hexdigest()[:24]
        patterns.append(shape | {
            "id": identity, "rows": len(rows), "games": len({row["game_id"] for row in rows}),
            "dates": len(days), "from": days[0], "through": days[-1], "mean_residual": mean,
            "simultaneous_interval": interval, "minimum_effect": tolerance,
            "frequency": {"supporting": len(support), "counterexamples": len(contrary)},
            "supporting_observations": support[:6], "counterexamples": contrary[:6],
            "affected_model_versions": sorted({row["source_model_version"] for row in rows
                                               if row.get("source_model_version")} |
                                              ({scope["model_version"]} if scope.get("model_version") else set())),
            "interpretation": "Repeated measured discrepancy conditional on its saved context.",
            "recommended_investigation": "Compare the same context in newly evaluated dates and on matching baselines.",
            "resolution": "review", "evidence_window": "genuine_prospective",
        })
    return {"tested_cohorts": len(qualified), "patterns": patterns, "minimum_rows": minimum_rows,
            "minimum_dates": minimum_dates}


def refresh_failures(settings, *, now=None, destination=None):
    """Record each changed evidence set as a new version and retain prior observations."""
    at = timestamp(now if now is not None else utc_now())
    root, environment = settings.phase1.root, settings.environment
    output = Path(destination) if destination else failure_path(root, environment)
    archive = root / "phase44" / environment / ERROR_VERSION / "games"
    ledger = Ledger(root, environment=environment)
    source = []
    records = []
    for item in ledger.official_evaluation_revisions():
        path = archive / item["game_id"] / f'{item["snapshot_id"]}-{item["box_revision"]}.json'
        if path.is_file():
            bundle = _read(path)
            rows = [row for row in bundle.get("records", ()) if row.get("evaluated_at") and timestamp(row["evaluated_at"]) <= at]
            if not rows:
                continue
            source.append(str(path.relative_to(archive)))
            records.extend(rows)
    source_key = sha256(_wire(sorted(source))).hexdigest()[:24]
    latest = output / "summary.json"
    previous = _read(latest)
    if previous.get("evidence_revision") == source_key:
        return previous

    findings = detect(records)
    with job_lock(output):
        previous = _read(latest)
        if (previous.get("evidence_revision") == source_key or
                previous.get("generated_at") and timestamp(previous["generated_at"]) > at):
            return previous
        last_known = {item["id"]: item for item in previous.get("patterns", ())}
        inactive = {item["id"]: item for item in previous.get("inactive_patterns", ())}
        active = {item["id"] for item in findings["patterns"]}
        for key in last_known.keys() - active:
            inactive[key] = last_known[key] | {"resolution": "awaiting reconfirmation"}
        for item in findings["patterns"]:
            identity = item["id"]
            original = last_known.get(identity) or inactive.pop(identity, {})
            item["first_identified_at"] = original.get("first_identified_at") or at.isoformat()
        result = findings | {"schema": "phase46-failure-patterns-1", "generated_at": at.isoformat(),
                              "source_revisions": sorted(source), "evidence_revision": source_key,
                              "analyzed_prediction_rows": len(records),
                              "inactive_patterns": sorted(inactive.values(), key=lambda item: item["id"])}
        version = output / "versions" / f"{source_key}.json"
        if not version.is_file():
            atomic_bytes(version, _wire(result))
        atomic_bytes(latest, _wire(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    result = refresh_failures(ServiceSettings.load(args.config, args.root), destination=args.destination)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
