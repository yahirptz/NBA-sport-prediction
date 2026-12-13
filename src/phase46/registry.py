"""Readiness and exact production scope for the existing statistical model registry."""

import argparse
from collections import defaultdict
from datetime import timedelta
import json
from pathlib import Path

from src.download_data import SEASONS
from src.phase1.storage import atomic_bytes, timestamp, utc_now
from src.phase2.config import ServiceSettings
from src.phase2.evaluation import model_versions
from src.phase2.ledger import Ledger
from src.phase2.targets import ACADEMIC_TARGETS, STATS, target_value
from src.phase3.config import LearningSettings
from src.phase3.deployment import ModelStore, PromotionPolicy
from src.phase3.distribution import SUPPORTED_TARGETS
from src.phase44.audit import _finite, _paired_brier, _pregame, _regression, classification_metrics
from src.phase44.shadow_minutes import MinutesShadow
from src.phase45.shadow import OpportunityShadow
from src.phase46.distribution_shadow import ALGORITHM as DISTRIBUTION_ALGORITHM, COMPARATOR, DistributionShadow
from src.phase46.distributions import MIN_PRIOR


PRODUCTION = "validated_production"
HISTORICAL = "historically_validated_challenger"
SHADOW = "prospective_challenger"
EXPERIMENTAL = "experimental_research"
UNAVAILABLE = "insufficient_evidence"

PLAYER_STATS = tuple(dict.fromkeys((*STATS, *SUPPORTED_TARGETS, "fg2m", "fg2a", "usage_pct")))
TEAM_STATS = ("moneyline", "spread", "game_total", "team_total", "home_score", "away_score")
DESCRIPTIONS = {
    PRODUCTION: "Validated production",
    HISTORICAL: "Historically validated challenger",
    SHADOW: "Prospective challenger",
    EXPERIMENTAL: "Experimental research",
    UNAVAILABLE: "Insufficient evidence",
}


def _read(path):
    try:
        return json.loads(Path(path).read_bytes())
    except FileNotFoundError:
        return {}


def registry_path(root, environment):
    return Path(root) / "phase46" / environment / "model-readiness.json"


def _quality(policy):
    return {
        "minimum_historical_rows": policy.min_rows, "minimum_historical_dates": policy.min_dates,
        "minimum_paired_prospective_rows": policy.min_shadow_rows, "minimum_paired_prospective_dates": policy.min_shadow_dates,
        "minimum_brier_improvement": policy.min_brier_improvement, "minimum_mae_improvement": policy.min_mae_improvement,
        "minimum_coverage": policy.min_coverage, "require_paired_prospective": policy.require_shadow,
    }


def _decision(decision):
    return {key: decision.get(key) for key in ("recorded_at", "champion_version", "historical", "shadow",
                                             "historical_qualified", "qualified", "reasons", "shadow_reasons")}


def _summary(rows):
    scored = [row for row in rows if row.get("evaluation_status") == "evaluated" and row.get("outcome") in (0, 1)]
    metrics = classification_metrics(scored)
    return {"captured": len(rows), "scored": len(scored), "dates": len({row["game_date"] for row in scored}),
            "games": len({row["game_id"] for row in rows}), "evaluated_coverage": len(scored) / len(rows) if rows else None,
            **{key: metrics.get(key) for key in ("brier", "log_loss", "roc_auc", "ece", "precision", "recall", "f1")}}


def _condition_key(row):
    return tuple(row[field] for field in ("snapshot_id", "player_id", "target", "operator", "threshold", "cutoff_at"))


def paired_distribution_progress(candidates, references):
    """Pair the archived challenger and box baseline on actual saved conditions."""
    matches, scoreable = 0, []
    for row in candidates:
        baseline = references.get((*_condition_key(row), row.get("paired_model_version")))
        if not baseline:
            continue
        matches += 1
        if (row["evaluation_status"] == baseline["evaluation_status"] == "evaluated"
                and row["box_revision"] == baseline["box_revision"]
                and row.get("outcome") in (0, 1) and row["outcome"] == baseline.get("outcome")
                and (row.get("actual") or {}).get("played") is True):
            scoreable.append((baseline, row))
    return {"matched_conditions": matches, "paired_brier": _paired_brier(scoreable),
            "matched_reference": _summary([ref for ref, _ in scoreable]),
            "matched_challenger": _summary([cand for _, cand in scoreable])}


def _summarize_projections(entries, stat):
    observed = []
    for row, forecast in entries:
        actual = row.get("actual") or {}
        if row["evaluation_status"] != "evaluated" or actual.get("played") is not True:
            continue
        result = target_value(stat, actual) if stat in STATS else actual.get(stat)
        if _finite(result) and _finite(forecast.get("expected")):
            observed.append(forecast | {"actual": result, "date": row["game_date"]})
    return {"captured": len(entries), "scored": len(observed), "dates": len({row["date"] for row in observed}),
            "games": len({row["game_id"] for row, _ in entries}), **_regression(observed)}


def readiness_for(registry, category, operator=None, threshold=None):
    """Look up the exact scope. A validated category alone never approves a different line."""
    entry = (registry.get("categories") or {}).get(category)
    if not entry:
        return EXPERIMENTAL if category in SUPPORTED_TARGETS or category in TEAM_STATS else UNAVAILABLE
    for model in entry["models"]:
        scope = model.get("supported_thresholds", ())
        for condition in scope:
            if condition["stat"] == category and condition["operator"] == operator and condition["threshold"] == threshold:
                return model["readiness"]
    return entry["readiness"] if operator is None else entry["custom_readiness"]


def _model_summary(manifest, observed, decisions, active, at):
    version = manifest["version"]
    decision = decisions.get(version, {})
    task, level = manifest["task"], manifest.get("threshold")
    readiness = (PRODUCTION if version in active else SHADOW if observed.get("captured")
                 else HISTORICAL if decision.get("historical_qualified") else EXPERIMENTAL)
    return {"identifier": manifest["algorithm"], "version": version, "target_key": manifest["target_key"],
            "task": task, "readiness": readiness, "production_eligible": version in active,
            "training_cutoff": manifest.get("training_cutoff"),
            "validation_cutoff": manifest.get("validation_end"),
            "registered_at": manifest.get("registered_at"),
            "calibration": manifest.get("calibration"),
            "fit_seconds": manifest.get("duration_seconds"),
            "training_rows": manifest.get("training_rows"), "validation_coverage": manifest.get("validation_coverage"),
            "historical": manifest.get("metrics", {}).get("validation"),
            "prospective": observed, "decision": _decision(decision),
            "supported_thresholds": ([{"stat": manifest["target"], "operator": ">=", "threshold": level}]
                                     if task == "classification" else []),
            "available_by": at.isoformat(),
            "limitations": ["Production approval applies to this exact scope."] if version in active else
                           ["Independent historical and prospective evidence is required for deployment."]}


def _dedicated_shadows(models, at, by_capture, projections, minute_summary, distribution_evidence):
    minutes = MinutesShadow(models).ready(at)
    opportunity = OpportunityShadow(models).ready(at)
    rows = defaultdict(list)
    if minutes:
        version = minutes["version"]
        proof = projections.get(("minutes", version), {}) | {"paired": minute_summary.get(version, {})}
        rows["minutes"].append({
            "identifier": minutes["algorithm"], "version": version, "task": "regression",
            "readiness": SHADOW, "production_eligible": False, "training_cutoff": minutes["provenance"]["fit_through"],
            "validation_cutoff": minutes["provenance"]["benchmark_holdout"][-1],
            "training_rows": minutes["provenance"]["fit_rows"], "calibration": "conditional quantiles",
            "registered_at": minutes["registered_at"], "prospective": proof, "supported_thresholds": [],
            "limitations": ["Minutes are conditional on playing.", "The prospective comparison uses matched played cases."],
        })
    if opportunity:
        version = opportunity["version"]
        for stat, threshold in (("reb", 5), ("ast", 3)):
            rows[stat].append({
                "identifier": opportunity["algorithm"], "version": version, "task": "classification",
                "readiness": SHADOW, "production_eligible": False, "training_cutoff": opportunity["fit_dates"][-1],
                "validation_cutoff": opportunity["historical_holdout_dates"][-1], "calibration": "shadow artifact",
                "historical": opportunity["comparison"].get(stat), "prospective": by_capture.get((stat, version), {}),
                "registered_at": opportunity["registered_at"],
                "supported_thresholds": [{"stat": stat, "operator": ">=", "threshold": threshold}],
                "limitations": ["Requires previously available, verified on-court opportunity records."],
            })
    distribution = DistributionShadow(models).ready(at)
    if distribution:
        version = distribution["version"]
        for stat, model in distribution["models"].items():
            progress = by_capture.get((stat, version), {})
            evidence = distribution_evidence.get((stat, version), {})
            rows[stat].append({
                "identifier": DISTRIBUTION_ALGORITHM, "version": version, "task": "classification",
                "readiness": SHADOW if progress.get("captured") else HISTORICAL, "production_eligible": False,
                "training_cutoff": distribution["fit_dates"][-1],
                "validation_cutoff": distribution["historical_holdout_dates"][-1],
                "calibration": model["calibration"]["method"], "registered_at": distribution["registered_at"],
                "historical": model["historical"], "prospective": progress | evidence,
                "supported_thresholds": [{"stat": stat, "operator": ">=", "threshold": line}
                                         for line in model["thresholds"]],
                "limitations": [f"At least {MIN_PRIOR} earlier appearances and positive recent minutes are required.",
                                "Captured on a bounded game rotation with an identical box-history reference."],
            })
    return rows


def build_registry(settings, *, now=None, model_directory=None):
    """Resolve live deployments and recent immutable forecasts without promoting any model."""
    at = timestamp(now if now is not None else utc_now())
    root, environment = settings.phase1.root, settings.environment
    model_directory = Path(model_directory or settings.model_directory)
    models = ModelStore(root, environment=environment)
    learning = LearningSettings.load(settings.learning_config)
    policy = PromotionPolicy(**learning.promotion)
    active = set(models.champions(at).values())
    decisions = {}
    for row in models.decisions():
        if timestamp(row["recorded_at"]) <= at:
            decisions.setdefault(row["version"], row)
    season_window = at.tz_convert(settings.phase1.timezone).date() - timedelta(days=60)
    ledger = Ledger(root, environment=environment)
    grouped = defaultdict(list)
    projections = defaultdict(dict)
    distribution_rows, distribution_references = defaultdict(list), {}
    for row in ledger.predictions(official_only=True, since=season_window):
        if (row["kind"] in {"model", "shadow"} or row["model_name"] == COMPARATOR) and timestamp(row["created_at"]) <= at and _pregame(row):
            if row.get("evaluated_at") and timestamp(row["evaluated_at"]) > at:
                row = row | {"evaluation_status": "awaiting_result"}
            if row["model_name"] == COMPARATOR:
                distribution_references[(*_condition_key(row), row["model_version"])] = row
                continue
            if row["model_name"] == DISTRIBUTION_ALGORITHM:
                distribution_rows[row["target"], row["model_version"]].append(row)
            grouped[row["target"], row["model_version"]].append(row)
            if row["kind"] != "model":
                continue
            context = row.get("context_features") or {}
            for key, forecasts in context.get("phase3_projections", {}).items():
                stat = key.split(":", 1)[-1]
                for forecast in forecasts:
                    if forecast["role"] in {"shadow", "champion"}:
                        projections[stat, forecast["version"]][row["snapshot_id"], row["player_id"]] = row, forecast
    captured = {key: _summary(sample) for key, sample in grouped.items()}
    projected = {key: _summarize_projections(list(entries.values()), key[0]) for key, entries in projections.items()}
    distribution_evidence = {key: paired_distribution_progress(sample, distribution_references)
                             for key, sample in distribution_rows.items()}
    reliability = _read(root / "phase44" / environment / "reliability-1" / "summary.json")
    recent_minutes = reliability.get("prospective_minutes_shadows", {}) if (
        reliability.get("generated_at") and timestamp(reliability["generated_at"]) <= at) else {}
    dedicated = _dedicated_shadows(models, at, captured, projected, recent_minutes, distribution_evidence)

    by_category = defaultdict(list)
    for manifest in [*(models.manifest(version) for version in sorted(active)), *models.challengers()]:
        if timestamp(manifest["registered_at"]) > at:
            continue
        key = manifest["target"], manifest["version"]
        source = projected if manifest["task"] == "regression" else captured
        model = _model_summary(manifest, source.get(key, {}), decisions, active, at)
        by_category[key[0]].append(model)
    for item in model_versions(model_directory):
        stat, version = item["target"], item["model_version"]
        key = stat, version
        level = ACADEMIC_TARGETS.get(stat)
        if level is None or stat in settings.targets and settings.targets[stat] != level:
            override = settings.targets.get(stat)
            if not isinstance(override, dict) or override.get("threshold") != level or override.get("operator", ">=") != ">=":
                continue
        if any(model["production_eligible"] and model["supported_thresholds"] ==
               [{"stat": stat, "operator": ">=", "threshold": level}] for model in by_category[stat]):
            continue
        by_category[stat].append({
            "identifier": item["model_name"], "version": version, "task": "classification", "role": "frozen_reference",
            "readiness": PRODUCTION, "production_eligible": True,
            "training_cutoff": SEASONS[2], "validation_cutoff": SEASONS[3],
            "calibration": "classifier probability",
            "historical": {"academic_selection_auc": item.get("validation_auc"),
                           "fit_seasons": SEASONS[:3], "holdout_season": SEASONS[4]},
            "prospective": captured.get(key, {}), "parameters": item.get("selected_parameters"),
            "supported_thresholds": [{"stat": stat, "operator": ">=", "threshold": level}],
            "limitations": ["Frozen validation applies to the stated threshold.",
                            "Other lines use a separately labeled distribution."],
        })
    categories = {}
    order = {key: i for i, key in enumerate(DESCRIPTIONS)}
    for stat in (*PLAYER_STATS, *TEAM_STATS, "joint"):
        entries = sorted([*by_category[stat], *dedicated[stat]], key=lambda row: order[row["readiness"]])
        fallback = EXPERIMENTAL if stat in SUPPORTED_TARGETS or stat in TEAM_STATS or stat == "joint" else UNAVAILABLE
        categories[stat] = {"readiness": entries[0]["readiness"] if entries else fallback,
                            "custom_readiness": fallback, "models": entries}
    return {"schema": "phase46-model-readiness-1", "generated_at": at.isoformat(), "environment": environment,
            "prospective_window_start": season_window.isoformat(), "quality_gates": _quality(policy),
            "registered_candidates": sum(len(items) for items in by_category.values()) - sum(
                item.get("role") == "frozen_reference" for group in by_category.values() for item in group),
            "adaptive_deployment_events": len([item for item in models.history() if timestamp(item["recorded_at"]) <= at]),
            "categories": categories}


def refresh_registry(settings, *, now=None, destination=None):
    report = build_registry(settings, now=now)
    path = Path(destination) if destination else registry_path(settings.phase1.root, settings.environment)
    atomic_bytes(path, json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    settings = ServiceSettings.load(arguments.config, arguments.root)
    report = refresh_registry(settings, destination=arguments.output)
    if not arguments.output:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
