from datetime import date, timedelta

import numpy as np
import pytest

from src.phase42.slate import GameScenarios, SlateAnalysis, SlateLeg
from src.phase45.joint import LegObservation
from src.phase46.joint import TrustedMarginals, bounded_joint


def _player(gid, threshold, operator=">", *, player=1):
    return SlateLeg(gid, "player_prop", "pts", threshold, operator, player_id=player)


def _bank(gid):
    return GameScenarios(gid, 11, 12, "2026-04-01T12:00:00Z", [100, 100, 130, 130], [95, 101, 120, 121],
                         {1: {"pts": [5, 15, 25, 31]}, 2: {"pts": [12, 20, 24, 31]}}, {1: 11, 2: 11})


def test_joint_deduplicates_and_preserves_nested_conditions_with_weights():
    analysis = SlateAnalysis([_bank("a"), _bank("b")])
    lower, stronger = _player("a", 19.5), _player("a", 24.5)
    second = _player("b", 23.5, player=2)
    weights = {"a": np.array([.1, .2, .3, .4])}
    full = bounded_joint(analysis, [lower, stronger, stronger, second], weights)
    reduced = bounded_joint(analysis, [stronger, second], weights)
    assert full["linked"] == pytest.approx(reduced["linked"])
    assert full["half"] == pytest.approx(reduced["half"])
    assert full["bounds"][0] <= full["linked"] <= full["bounds"][1]
    assert full["linked"] == pytest.approx(.35)


def test_joint_rejects_known_contradictions_even_after_a_redundant_condition():
    analysis = SlateAnalysis([_bank("a"), _bank("b")])
    loose = _player("a", 15.5)
    strict = _player("a", 25.5)
    team_high = SlateLeg("b", "team_total", threshold=120, operator=">", team_id=11)
    game_low = SlateLeg("b", "game_total", threshold=120, operator="<")
    estimate = bounded_joint(analysis, [loose, strict, team_high, game_low])
    assert estimate["impossible"]
    assert estimate["linked"] == estimate["half"] == 0.
    assert estimate["bounds"] == (0., 0.)
    opposite = bounded_joint(analysis, [strict, _player("a", 25.5, "<")])
    assert opposite["impossible"] and opposite["half"] == 0


def test_joint_half_link_preserves_redundant_team_total_in_a_coherent_bank():
    bank = GameScenarios("a", 11, 12, "2026-04-01T12:00:00Z", [25, 27, 35, 35], [35, 36, 40, 41],
                         {1: {"pts": [5, 15, 31, 32]}}, {1: 11})
    analysis = SlateAnalysis([bank])
    estimate = bounded_joint(analysis, [_player("a", 31.5), SlateLeg("a", "team_total", threshold=30,
                                                                  operator=">", team_id=11)])
    assert estimate["linked"] == estimate["half"] == .25
    assert estimate["product"] == .125


def _observations(start):
    for offset in range(10):
        day = (start + timedelta(days=offset)).isoformat()
        for index in range(30):
            # The raw model is confidently incorrect in both classes.
            leg = _player(f"{day}-{index}", 15.5)
            yield LegObservation(day, leg, .7 + .2 * (index >= 15), int(index < 15))


def test_family_calibration_requires_independent_earlier_validation_and_future_targets():
    fits = list(_observations(date(2026, 1, 1)))
    check = list(_observations(date(2026, 2, 1)))
    with pytest.raises(ValueError, match="before separate"):
        TrustedMarginals(fits, fits)
    model = TrustedMarginals([*fits, *fits], check)
    assert model.evidence["player:pts"]["fit_rows"] == len(fits)
    assert set(model.models) == {"player:pts"}
    with pytest.raises(ValueError, match="after family validation"):
        model.targets(check)
    future = LegObservation("2026-03-01", _player("new", 15.5), .9)
    untouched = LegObservation("2026-03-01", SlateLeg("new", "game_total", threshold=220.5), .9)
    assert model.targets([future, untouched]).tolist() == pytest.approx([.5, .9], abs=.001)
