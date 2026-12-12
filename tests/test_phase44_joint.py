from datetime import date, timedelta

import numpy as np
import pytest

from src.phase42.slate import GameScenarios, SlateAnalysis, SlateLeg
from src.phase44.joint import _Selection, chronological_linkage, dependence_components


CUTOFF = "2026-03-01T16:00:00+00:00"


def _bank(players):
    return GameScenarios("g", 11, 12, CUTOFF, [110, 102, 109, 104], [103, 109, 103, 112],
                         players, {1: 11, 2: 12}, coupled_players=frozenset(players))


def _prop(player, stat, line):
    return SlateLeg("g", "player_prop", stat, line, player_id=player)


def test_dependence_comparison_preserves_same_player_box_and_opposing_player_marginals():
    analysis = SlateAnalysis([_bank({1: {"pts": [24, 22, 4, 5], "ast": [6, 5, 7, 1]},
                                     2: {"reb": [4, 5, 8, 9]}})])
    same_player = analysis.evaluate([_prop(1, "pts", 12), _prop(1, "ast", 4)])
    both = analysis.evaluate([_prop(1, "pts", 12), _prop(1, "ast", 4), _prop(2, "reb", 6)])
    assert dependence_components(analysis, same_player) == ((.5, .5),)
    assert dependence_components(analysis, both) == ((0., .25),)
    for linkage in (0., .25, .5, .75, 1.):
        short = _Selection("2026-03-01", 0, dependence_components(analysis, same_player), .375, 2, "", "")
        long = _Selection("2026-03-01", 0, dependence_components(analysis, both), .1875, 3, "", "")
        assert 0 <= long.probability(linkage) <= short.probability(linkage) <= .5


def test_team_outcomes_preserve_existing_score_dependence_in_the_detached_reference():
    analysis = SlateAnalysis([_bank({})])
    legs = [SlateLeg("g", "moneyline", team_id=11), SlateLeg("g", "game_total", threshold=212.5)]
    candidate = analysis.evaluate(legs)
    assert candidate["probability"] == .25
    assert dependence_components(analysis, candidate) == ((.25, .25),)


def test_impossible_player_shooting_vectors_are_rejected_before_combination_analysis():
    with pytest.raises(ValueError, match="two-point"):
        _bank({1: {"fgm": [8] * 4, "fga": [10] * 4, "fg3m": [2] * 4, "fg3a": [6] * 4}})
    with pytest.raises(ValueError, match="Made shots"):
        _bank({1: {"ftm": [5, 2, 7, 7], "fta": [6, 3, 7, 6]}})
    with pytest.raises(ValueError, match="points"):
        _bank({1: {"pts": [21] * 4, "fgm": [6] * 4, "fg3m": [1] * 4, "ftm": [2] * 4}})


def test_chronological_linkage_fits_only_earlier_game_days():
    entries = []
    for offset in range(20):
        day = (date(2026, 3, 1) + timedelta(days=offset)).isoformat()
        entries.extend(_Selection(day, int(i == 0), ((.5, .1),), .1, 2, "same_team", "player_only") for i in range(10))
    initial = chronological_linkage(entries)
    changed = [item if item.day < initial["holdout_window"][0] else
               _Selection(item.day, 1 - item.outcome, item.components, item.independent, item.length, item.scope, item.market_group)
               for item in entries]
    tested = chronological_linkage(changed)
    assert initial["fit_window"][-1] < initial["holdout_window"][0]
    assert initial["chosen_linkage"] == tested["chosen_linkage"] == 0.
    assert initial["earlier_brier_by_linkage"] == tested["earlier_brier_by_linkage"]
    assert not np.isclose(initial["holdout_selected"]["linked"]["observed_rate"],
                          tested["holdout_selected"]["linked"]["observed_rate"])
