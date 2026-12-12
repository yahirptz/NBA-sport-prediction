import pytest

from src.phase44.audit import _players, _regression, _slate_report, classification_metrics


def test_probability_metrics_keep_saved_decision_and_empty_bands():
    scored = classification_metrics([
        {"outcome": 1, "probability": .95},
        {"outcome": 1, "probability": .70, "predicted_class": 0},
        {"outcome": 0, "probability": .35},
        {"outcome": 0, "predicted_class": 1},
        {"outcome": None, "probability": .99},
    ])
    assert scored["n"] == 4
    assert scored["n_probabilities"] == 3
    assert scored["precision"] == scored["recall"] == scored["negative_prediction_success"] == .5
    assert scored["balanced_accuracy"] == .5 and scored["roc_auc"] == scored["pr_auc"] == 1.
    assert [row["n"] for row in scored["reliability"]] == [0, 0, 0, 1, 0, 0, 0, 1, 0, 1]
    with pytest.raises(ValueError):
        classification_metrics([{"outcome": 1, "probability": 1.01}])


def test_interval_coverage_does_not_turn_missing_bounds_into_misses():
    scored = _regression([
        {"actual": 17., "expected": 15., "lower": 11., "upper": 19.},
        {"actual": 20., "expected": 18., "lower": 16., "upper": 19.},
        {"actual": 28., "expected": 26., "lower": None, "upper": None},
    ])
    assert scored["n"] == 3 and scored["mae"] == 2
    assert scored["interval_n"] == 2 and scored["interval_coverage"] == .5


def test_locked_audit_pairs_only_same_condition_and_excludes_late_capture():
    latest = {"game_id": "g", "player_id": 1, "target": "pts", "operator": ">=", "threshold": 20.,
              "game_date": "2026-12-10", "evaluation_status": "evaluated", "outcome": 1,
              "created_at": "2026-12-11T00:00:00Z", "cutoff_at": "2026-12-10T23:58:00Z",
              "actual_tipoff_at": "2026-12-11T00:01:00Z", "scheduled_tipoff_at": "2026-12-11T00:04:00Z",
              "availability": "unknown", "kind": "model", "model_name": "frozen", "model_version": "1",
              "probability": .8}
    recent = latest | {"kind": "baseline", "model_name": "historical_hit_rate", "probability": .4}
    weighted = recent | {"model_name": "weighted historical hit rate", "target": "fta", "threshold": 5.}
    shadow = weighted | {"kind": "shadow", "model_name": "count", "probability": .7}

    class Ledger:
        def predictions(self, *, official_only, since):
            assert official_only and since == "2026-12-10"
            return [latest, latest, recent, weighted, shadow,
                    latest | {"player_id": 2, "created_at": "2026-12-11T00:02:00Z"}]

    scored, _ = _players(Ledger(), "2026-12-10", "2026-12-10")
    assert scored["locked"] == 1 and scored["duplicate_production_rows_excluded"] == 1
    assert scored["nonprospective_rows_excluded"] == 1
    normalized = scored["comparison"]["baseline:historical_hit_rate"]["recorded"]
    assert normalized["paired_comparator_minus_production_brier"]["delta"] == pytest.approx(.32)
    assert normalized["paired_comparator_minus_production_brier"]["day_block_95_interval"] is None
    experimental = scored["comparison"]["shadow:count"]["1"]
    assert experimental["paired_production"]["n"] == 0
    assert experimental["paired_supplemental_baseline"]["challenger_minus_baseline_brier"]["delta"] == pytest.approx(-.27)


def test_combination_audit_keeps_the_first_previously_locked_condition_set():
    legs = [{"leg_id": leg, "tipoff_at": "2026-12-11T00:04:00Z", "market_type": "player_prop",
             "status": "lost", "probability": .6} for leg in ("a", "b")]
    first = {"created_at": "2026-12-11T00:00:00Z", "legs": legs, "game_ids": ["g"], "scope": "same_game",
             "market_group": "player_only", "probability": .4, "independence": .36, "status": "lost", "joint_hit": 0}
    later = first | {"created_at": "2026-12-11T00:01:00Z", "probability": .1}
    scored = _slate_report([first, later], {"g": "2026-12-10"})
    assert scored["duplicates_excluded"] == 1
    assert scored["scoreable_leg_occurrences"] == scored["distinct_scoreable_legs"] == 2
    assert scored["brier"] == pytest.approx(.16)
