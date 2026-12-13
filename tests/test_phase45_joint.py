from datetime import date, timedelta

import numpy as np
import pytest

from src.phase42.slate import GameScenarios, SlateAnalysis, SlateLeg
from src.phase45.joint import LegObservation, MarginalCalibration, coherent_joint, score_thirds, shared_scenario_weights, shared_score_joint
from src.phase45.precision import adaptive_precision


CUTOFF = "2026-04-01T12:00:00Z"


def _bank(game, home_scores=None, away_scores=None, players=None):
    return GameScenarios(game, 11, 12, CUTOFF, home_scores, away_scores, players or {},
                         {pid: 11 if pid == 1 else 12 for pid in players or {}})


def _player(game, stat, threshold, operator=">"):
    return SlateLeg(game, "player_prop", stat, threshold, operator, player_id=1)


def _total(game, threshold, operator=">"):
    return SlateLeg(game, "game_total", threshold=threshold, operator=operator)


def test_common_scenario_weights_preserve_incompatible_and_nested_outcomes():
    points = np.array([5, 10, 15, 22, 23])
    model = SlateAnalysis([_bank("g", players={1: {"pts": points, "reb": [2, 5, 8, 5, 9]}})])
    low, high = _player("g", "pts", 10.5), _player("g", "pts", 20.5)
    opposite = _player("g", "pts", 10.5, "<")
    masks = np.column_stack((points > 10.5, points > 20.5, points < 10.5))
    weights = shared_scenario_weights(masks, [.8, .51, .19])
    assert weights.sum() == pytest.approx(1.)
    assert (weights > 0).all()
    assert masks[:, 0] @ weights > masks[:, 0].mean()
    assert coherent_joint(model, (low, opposite), {"g": weights})[0] == 0.
    for linkage in (0., .5, 1.):
        new, marginal = coherent_joint(model, (low, high), {"g": weights}, linkage=linkage)
        assert new == pytest.approx(min(marginal))
        assert new <= marginal[0]
        assert coherent_joint(model, (low, low, high), {"g": weights}, linkage=linkage)[0] == pytest.approx(new)


def test_unweighted_target_keeps_the_existing_scenario_distribution():
    masks = np.array([[0, 1], [1, 0], [1, 1], [1, 1], [0, 1]], dtype=bool)
    assert shared_scenario_weights(masks, masks.mean(axis=0)).tolist() == pytest.approx([.2] * 5)
    with pytest.raises(ValueError, match="aligned"):
        shared_scenario_weights(masks, [.5])


def test_shared_cross_game_factor_preserves_regime_mass_and_changes_aligned_conditions():
    home, away = [100, 103, 110, 118], [95, 101, 106, 109]
    analysis = SlateAnalysis([_bank("a", home, away), _bank("b", home, away)])
    regimes = {gid: score_thirds(bank) for gid, bank in analysis.games.items()}
    np.testing.assert_allclose(regimes["a"].mean(axis=1), [.25] * 4)
    np.testing.assert_allclose(regimes["a"].sum(axis=0), [1.] * 3)
    same = (_total("a", 210.5), _total("b", 210.5))
    mixed = same[0], _total("b", 210.5, "<")
    assert analysis.evaluate(same)["probability"] == pytest.approx(.25)
    assert .25 < shared_score_joint(analysis, same, regimes) <= .5
    assert 0 <= shared_score_joint(analysis, mixed, regimes) < .25


def test_calibration_ignores_duplicate_conditions_and_rejects_same_time_outcomes():
    known = []
    for offset in range(12):
        day = (date(2026, 1, 1) + timedelta(days=offset)).isoformat()
        for k in range(25):
            leg = _total(f"{offset:03d}-{k:02d}", k + 195.5)
            known.append(LegObservation(day, leg, .2 + k / 40, int(k > 12)))
    trained = MarginalCalibration([*known, *known])
    assert trained.pooled.rows == len(known)
    future = [LegObservation("2026-02-01", _total("new", k + 195.5), .2 + k / 40) for k in range(25)]
    assert np.all(np.diff(trained.targets(future)) >= 0)
    with pytest.raises(ValueError, match="later dates"):
        trained.targets(known)


def test_adaptive_budget_reuses_prefix_and_does_not_call_missing_hits_impossible():
    points = np.r_[np.repeat(11, 3), np.zeros(9_997)]
    analysis = SlateAnalysis([_bank("g", players={1: {"pts": points}})])
    rare = adaptive_precision(analysis, [_player("g", "pts", 10.5)], counts=(1_000, 5_000, 10_000), stop=False)
    assert [trial["hits_by_game"]["g"] for trial in rare["rounds"]] == [3, 3, 3]
    assert rare["rounds"][-1]["probability"] == pytest.approx(.0003)
    impossible_in_sample = adaptive_precision(analysis, [_player("g", "pts", 100)], counts=(1_000, 5_000, 10_000))
    assert impossible_in_sample["scored_draws_per_game"] < 10_000
    assert impossible_in_sample["rounds"][-1]["probability"] == 0
    assert impossible_in_sample["rounds"][-1]["sampling_interval"][1] > 0
