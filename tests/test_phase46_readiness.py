from collections import defaultdict
from types import SimpleNamespace

from src.phase3.evidence import shadow_pairs
from src.phase46.failures import detect, refresh_failures
from src.phase46.registry import EXPERIMENTAL, PRODUCTION, readiness_for


def test_category_readiness_cannot_validate_a_different_threshold_or_operator():
    registry = {"categories": {"pts": {"readiness": PRODUCTION, "custom_readiness": EXPERIMENTAL,
                                       "models": [{"readiness": PRODUCTION, "supported_thresholds": [
                                           {"stat": "pts", "operator": ">=", "threshold": 20}]}]}}}
    assert readiness_for(registry, "pts", ">=", 20) == PRODUCTION
    assert readiness_for(registry, "pts", "<", 20) == EXPERIMENTAL
    assert readiness_for(registry, "pts", ">=", 30) == EXPERIMENTAL


def test_paired_production_evidence_requires_original_snapshot_and_exact_event():
    observed = {"snapshot_id": 23, "game_id": "one", "player_id": 7, "target": "reb",
                "operator": ">=", "threshold": 5, "outcome": 1, "box_revision": "verified",
                "game_date": "2026-12-12", "created_at": "2026-12-13T02:25:03+00:00",
                "cutoff_at": "2026-12-13T02:25:00+00:00", "scheduled_tipoff_at": "2026-12-13T02:30:00+00:00",
                "evaluated_at": "2026-12-13T05:00:00+00:00", "environment": "production"}
    challenger = observed | {"kind": "shadow", "model_version": "candidate", "probability": .8}
    wrong_direction = observed | {"kind": "model", "model_version": "champion", "probability": .1, "operator": "<"}
    wrong_cutoff = observed | {"kind": "model", "model_version": "champion", "probability": .2,
                               "cutoff_at": "2026-12-13T02:24:00+00:00"}
    wrong_revision = observed | {"kind": "model", "model_version": "champion", "probability": .3, "box_revision": "later"}
    same_scope = observed | {"kind": "model", "model_version": "champion", "probability": .6}
    manifest = {"target": "reb", "task": "classification", "target_key": "classification:reb:5",
                "version": "candidate"}
    groups = defaultdict(list, {manifest["target_key"]: [challenger, wrong_direction, wrong_cutoff, wrong_revision]})
    sample = [{"row": challenger, "classifications": groups}]
    assert shadow_pairs(sample, manifest, "champion").empty
    groups[manifest["target_key"]].append(same_scope)
    pairs = shadow_pairs(sample, manifest, "champion")
    assert pairs[["actual", "candidate", "champion"]].values.tolist() == [[1, .8, .6]]


def _error(index, *, day):
    y = int(index % 10 == 0)
    return {"status": "evaluated", "outcome": y, "probability": .7, "target": "ast", "operator": ">=",
            "threshold": 3, "game_date": f"2026-12-{day:02}", "game_id": f"game-{day}", "player_id": index,
            "prediction_id": 100 * day + index, "snapshot_id": day, "model_version": "frozen",
            "box_revision": "verified", "context_groups": ["usual_reserve", "observed_margin_20_plus"],
            "measured": {"minutes": {"actual_minus_expected": -3., "forecast_source": "projected minutes"},
                         "total": {"actual_minus_expected": -10., "forecast_source": "team totals"}}}


def test_failure_pattern_confidence_uses_independent_dates_and_preserved_counterexamples():
    rows = [_error(index, day=day) for day in range(1, 6) for index in range(12)]
    assert detect(rows[:48])["patterns"] == []
    patterns = detect(rows + rows)["patterns"]
    assert all(item["dates"] == 5 and item["scope"] != "observed_margin_20_plus" for item in patterns)
    reserve = next(item for item in patterns if item["stat"] == "ast" and item["scope"] == "usual_reserve")
    assert reserve["rows"] == 60 and reserve["frequency"] == {"supporting": 50, "counterexamples": 10}
    assert reserve["simultaneous_interval"]["lower"] > 0
    assert any(item["stat"] == "minutes" for item in patterns)
    assert all(item["stat"] != "total" for item in patterns)


def test_failure_snapshot_is_immutable_on_repeated_checkpoint(tmp_path):
    settings = SimpleNamespace(phase1=SimpleNamespace(root=tmp_path), environment="simulation")
    first = refresh_failures(settings, now="2026-12-12T14:00:00+00:00")
    second = refresh_failures(settings, now="2026-12-12T15:00:00+00:00")
    assert first == second
    assert len(tuple((tmp_path / "phase46" / "simulation" / "failures" / "versions").glob("*.json"))) == 1
