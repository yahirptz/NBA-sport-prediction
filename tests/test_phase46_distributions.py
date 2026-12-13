from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from src.phase2.ledger import Ledger
from src.phase2.prediction import ForecastBatch
from src.phase3.deployment import ModelStore
from src.phase3.inference import AdaptivePredictor
from src.phase44.calibration import ProbabilityCalibrator
from src.phase46.distribution_shadow import ALGORITHM, COMPARATOR, DistributionShadow, capture_categories, stage
from src.phase46.distributions import CountDistribution, component_draws


def test_custom_count_thresholds_preserve_integer_push_and_complements():
    dist = CountDistribution.from_draws([[0, 0, 1, 3], [1, 1, 1, 2]])
    for line in (-1, 0, .5, 1, 1.5, 3, 4):
        parts = dist.probabilities(line)
        assert np.allclose(sum(parts.values()), 1)
        assert np.allclose(dist.chance(line, ">=") + dist.chance(line, "<"), 1)
        assert np.allclose(dist.chance(line, "<=") + dist.chance(line, ">"), 1)
    assert dist.chance(1, "=").tolist() == [.25, .75]
    assert dist.chance(1.5, "=").tolist() == [0, 0]
    assert dist.chance(1.5, ">").tolist() == [.25, .25]
    with pytest.raises(ValueError, match="integers"):
        CountDistribution.from_draws([[1, 1.1]])


def test_chronological_calibration_remains_a_count_distribution():
    dist = CountDistribution.from_draws([[0, 0, 0, 2], [1, 1, 1, 2]])
    calibrator = ProbabilityCalibrator("platt", "example", "2026-03-16", "2026-04-12", 900, (.2, .7))
    calibrated = dist.calibrated(calibrator, ["2026-10-22"] * 2, "example")
    assert np.allclose(calibrated.mass.sum(axis=1), 1)
    assert (calibrated.mass >= 0).all()
    assert calibrated.mass[0, 1] == 0
    assert calibrated.mass[1, 0] == 0
    assert not np.allclose(calibrated.mass, dist.mass)
    with pytest.raises(ValueError, match="strictly later"):
        dist.calibrated(calibrator, ["2026-04-12"] * 2, "example")
    with pytest.raises(ValueError, match="version"):
        dist.calibrated(calibrator, ["2026-10-22"] * 2, "another")


def test_simulated_components_remain_coherent_in_each_draw():
    attempts = {key: np.array([[0, 1, 2, 6], [1, 3, 5, 4]]) for key in ("fg2a", "fg3a", "fta")}
    conversion = {key: [.25, .7] for key in attempts}
    raw = np.arange(8).reshape(2, 4)
    outcomes = component_draws(attempts, conversion, oreb=raw, dreb=raw + 1, assists=raw + 2)
    for name in attempts:
        assert (outcomes[name[:-1] + "m"] <= attempts[name]).all()
    assert np.array_equal(outcomes["pts"], 2 * outcomes["fg2m"] + 3 * outcomes["fg3m"] + outcomes["ftm"])
    assert np.array_equal(outcomes["reb"], outcomes["oreb"] + outcomes["dreb"])
    assert np.array_equal(outcomes["pts_reb_ast"], outcomes["pts"] + outcomes["reb"] + outcomes["ast"])
    assert np.array_equal(outcomes["fga"], outcomes["fg2a"] + outcomes["fg3a"])


def test_capture_rotates_all_eligible_families_with_bounded_priority():
    available = {"fta", "ftm", "reb", "ast", "stl", "blk"}
    trials = [capture_categories(available, f"0022600{game}", 4) for game in range(340, 347)]
    assert all(row[:2] == ["fta", "ftm"] and len(set(row)) == 4 for row in trials)
    assert set.union(*(set(row) for row in trials)) == available


def _bundle():
    model = {"family": "poisson", "dispersion": 0., "columns": ["mean_fta_10"], "fill": [2.],
             "center": [2.], "scale": [1.], "weights": [.4], "intercept": 2.}
    calibration = ProbabilityCalibrator("platt", "fta123", "2026-03-16", "2026-04-12", 500, (.1, 1.))
    checked = {"selection_brier_change": -.003, "historical_holdout": {"brier_change": -.004},
               "calibration_events": 100, "calibration_non_events": 400, "test_events": 100, "test_non_events": 400}
    historical = {"test_rows": 500, "test_dates": 24, "selected_earlier": "count_poisson", "primary_threshold": 3,
                  "paired_against_box": {"paired_days_95": {"lower": -.012, "upper": -.001}, "brier_change": -.004},
                  "threshold_checks": {"3": checked, "5": checked | {"test_events": 10}}}
    return {"fta": {"model": model, "comparator": model | {"intercept": 1.7}, "thresholds": [3, 5],
                    "version_key": calibration.model_version, "calibration": asdict(calibration), "historical": historical}}


def test_staging_gates_lines_and_captures_matched_prospective_pairs(tmp_path):
    as_of = "2026-12-12T18:00Z"
    artifact = stage(tmp_path, _bundle(), environment="simulation", now=lambda: as_of)
    assert artifact["models"]["fta"]["thresholds"] == [3]
    assert stage(tmp_path, _bundle(), environment="simulation", now=lambda: "2026-12-12T18:01Z") == artifact
    empty = stage(tmp_path, {"fta": _bundle()["fta"] | {"thresholds": [5]}}, environment="simulation")
    assert empty["validation_status"] == "insufficient_evidence"
    model_store = ModelStore(tmp_path, environment="simulation")
    assert DistributionShadow(model_store).ready("2026-12-12T17:59Z") is None
    assert DistributionShadow(ModelStore(tmp_path)).ready(as_of) is None

    home, away = (1610612737, 1610612738)
    players = [{"player_id": key, "team_id": home, "opponent_id": away, "eligibility": "eligible", "predictions": []}
               for key in (10, 20)]
    original = ForecastBatch(players, "reference-hash", {})

    class Reference:
        def build(self, *args, **kwargs):
            return original

    frame = pd.DataFrame({"games_prior": [10, 1], "mean_minutes_10": [20, 6], "mean_fta_10": [3, 1]}, index=[10, 20])
    predictor = AdaptivePredictor(Reference(), model_store, build_features=lambda *args: frame)
    game = {"game_id": "0022600642", "season": "2026-27", "tipoff_at": "2026-12-12T22:00Z", "game_date": "2026-12-12",
            "status": "scheduled", "home_team_id": home, "away_team_id": away, "home_team": "ATL", "away_team": "BOS"}
    assert predictor.build(None, game, "2026-12-12T22:00Z") == original
    trial = predictor.build(None, game, "2026-12-12T18:30Z")
    assert len(trial.players[0]["predictions"]) == 2
    assert not trial.players[1]["predictions"]
    assert not original.players[0]["predictions"]
    assert not model_store.champions()

    ledger = Ledger(tmp_path, environment="simulation", now=lambda: pd.Timestamp("2026-12-12T18:30Z"))
    snapshot = ledger.save_snapshot(game, "final", trial.players, freshness={"data_cutoff_at": "2026-12-12T18:29Z"})
    reference, candidate = sorted(ledger.predictions(official_only=True), key=lambda row: row["kind"])
    for field in ("snapshot_id", "target", "operator", "threshold", "created_at", "cutoff_at", "features"):
        assert candidate[field] == reference[field]
    assert candidate["snapshot_id"] == snapshot
    assert candidate["model_name"] == ALGORITHM and reference["model_name"] == COMPARATOR
    assert candidate["paired_model_version"] == reference["model_version"] == f"{artifact['version']}:box"
    distribution = candidate["distribution"]
    assert sum(distribution[key] for key in ("under", "push", "over")) == pytest.approx(1)
    assert distribution["push"] + distribution["over"] == pytest.approx(candidate["probability"])

    ledger.now = lambda: pd.Timestamp("2026-12-13T01:00Z")
    final = game | {"status": "final", "actual_tipoff_at": game["tipoff_at"]}
    assert ledger.evaluate_game(final, [{"player_id": 10, "team_id": home, "played": True, "fta": 3}], "final-box") == 2
    assert {row["outcome"] for row in ledger.evaluations(official_only=True)} == {1}
