from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.phase42.ledger import SlateLedger
from src.phase42.slate import (
    GameScenarios, SlateAnalysis, SlateLeg, combination_issues, game_scenarios, player_value,
)


NOW = datetime(2026, 12, 5, 20, tzinfo=timezone.utc)
HOME = [110, 105, 99, 97, 91, 108, 107, 106]
AWAY = [108, 106, 101, 92, 93, 100, 103, 106 + 1]


def game(game_id, home, away, delay=2, status="scheduled"):
    return {"game_id": game_id, "home_team_id": home, "away_team_id": away, "status": status,
            "tipoff_at": (NOW + timedelta(hours=delay)).isoformat()}


GAMES = [game("g1", 11, 12), game("g2", 21, 22, delay=4)]


def bank(game_, rows, ownership):
    return GameScenarios(game_["game_id"], game_["home_team_id"], game_["away_team_id"], NOW.isoformat(),
                         np.array(HOME), np.array(AWAY), rows, ownership,
                         coupled_players=frozenset(rows), scheduled_tipoff_at=game_["tipoff_at"], team_support=44)


def analysis():
    first = bank(GAMES[0], {1: {"pts": [23, 5, 12, 24, 11, 28, 26, 10], "fg3m": [3, 1, 0, 4, 1, 5, 2, 0]},
                            2: {"ast": [7, 2, 1, 6, 5, 8, 9, 6]}, 3: {"reb": [7, 3, 4, 8, 5, 4, 9, 3]}},
                 {1: 11, 2: 11, 3: 12})
    second = bank(GAMES[1], {4: {"pts": [17, 30, 27, 14, 22, 4, 24, 15], "ftm": [1, 5, 5, 3, 5, 0, 8, 2]}}, {4: 22})
    return SlateAnalysis([first, second])


def prop(game_id, player, stat, line, op=">"):
    return SlateLeg(game_id, "player_prop", stat, line, op, player_id=player)


def team(game_id, market, line=0, team_id=None, op=">"):
    return SlateLeg(game_id, market, threshold=line, operator=op, team_id=team_id)


def test_team_moneyline_spreads_and_totals_preserve_pair_relationships():
    model = analysis()
    home = model.individual(team("g1", "moneyline", team_id=11))["probability"]
    away = model.individual(team("g1", "moneyline", team_id=12))["probability"]
    assert home + away == 1
    negative = model.individual(team("g1", "spread", line=-2, team_id=11))
    positive = model.individual(team("g1", "spread", line=2, team_id=12))
    assert negative["probability"] == 3/8
    assert positive["probability"] == 4/8
    assert negative["push_probability"] == positive["push_probability"] == 1/8
    assert negative["loss_probability"] == positive["probability"]
    assert model.individual(team("g1", "spread", line=-2, team_id=11, op="fail_to_cover"))["probability"] == 4/8
    total = model.individual(team("g1", "game_total", line=208))
    assert total["push_probability"] == 1/8
    assert total["probability"] == 4/8
    assert model.individual(team("g1", "team_total", line=107, team_id=11))["push_probability"] == 1/8


def test_same_game_pairs_and_cross_game_probabilities_use_shared_scenarios():
    model = analysis()
    conditions = [prop("g1", 1, "pts", 19.5), prop("g1", 2, "ast", 5.5)]
    paired = model.evaluate(conditions)
    assert paired["scope"] == "same_team"
    assert paired["probability"] == .5 and paired["independence"] == .3125
    opponent = model.evaluate([conditions[0], prop("g1", 3, "reb", 5.5)])
    assert opponent["scope"] == "opposing_players"
    assert opponent["probability"] == 3 / 8
    mix = model.evaluate(conditions + [prop("g2", 4, "ftm", 4.5)])
    assert mix["probability"] == .5 * .5
    assert mix["cross_game_dependence_bounds"] == [0, .5]
    assert mix["scope"] == "cross_game"
    assert mix["probability"] <= min(leg["probability"] for leg in mix["legs"])
    mixed = model.evaluate(conditions + [prop("g2", 4, "ftm", 4.5), team("g2", "moneyline", team_id=21)])
    assert mixed["market_group"] == "mixed"
    assert len(mixed["legs"]) == 4


@pytest.mark.parametrize("conditions,why", [
    ([team("g1", "moneyline", team_id=11), team("g1", "moneyline", team_id=12)], "Contradictory"),
    ([team("g1", "moneyline", team_id=11), team("g1", "spread", -5, 11)], "Redundant"),
    ([team("g1", "team_total", 115, 11), team("g1", "team_total", 115, 12), team("g1", "game_total", 229.5, op="<")],
     "Contradictory"),
    ([prop("g1", 1, "pts", 12, ">="), prop("g1", 1, "fg3m", 4, ">=")], "Redundant"),
    ([prop("g1", 1, "pts", 30), prop("g1", 1, "pts", 20, "<")], "Contradictory"),
    ([prop("g1", 1, "pts", 30), prop("g1", 1, "pts", 30)], "Duplicate"),
])
def test_model_rejects_mathematically_invalid_or_redundant_legs(conditions, why):
    with pytest.raises(ValueError, match=why):
        analysis().evaluate(conditions)


def test_team_score_cap_and_player_assists_prove_cross_category_contradictions():
    conditions = [SlateLeg("g1", "player_prop", "pts", 41, ">=", 1, 11),
                  SlateLeg("g1", "player_prop", "ast", 11, ">=", 1, 11),
                  team("g1", "team_total", 60, 11, "<=")]
    assert "Contradictory" in combination_issues(conditions)[0]


def test_integrity_for_replay_donors_and_linked_game_environment():
    stats = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "pts", "game_id"]
    rows = [[5 + idx % 3, 10, 2, 4, idx % 7, idx % 7 + 2,
             2 * (5 + idx % 3) + 2 + idx % 7, f"prior{idx}"] for idx in range(20)]
    donor = {"columns": stats, "data": rows, "weights": [1/20] * 20, "own_games": 20, "pooled_games": 0}
    record = {"game": GAMES[0], "cutoff_at": NOW.isoformat(), "players": [
        {"player_id": 1, "team_id": 11, "donors": donor, "player_name": "First"},
        {"player_id": 2, "team_id": 11, "donors": donor, "player_name": "Second", "availability": "confirmed_unavailable"},
    ]}
    historical = {f"prior{idx}": 190 + idx for idx in range(20)}
    paired = np.column_stack((HOME, AWAY))
    game_ = game_scenarios(record, paired, samples=8, history=historical)
    again = game_scenarios(record, paired, samples=8, history=historical)
    assert game_.coupled_players == frozenset({1})
    assert 2 not in game_.players
    values = game_.players[1]
    assert np.all(values["ftm"] <= values["fta"])
    assert np.all(values["pts"] == 2 * values["fgm"] + values["fg3m"] + values["ftm"])
    assert np.array_equal(values["ftm"], again.players[1]["ftm"])
    assert player_value("fg2m", {"fgm": 7, "fg3m": 3}) == 4


def test_candidate_search_is_bounded_and_varies_combo_lengths(monkeypatch):
    model = analysis()
    universe = [prop("g1", 1, "pts", 19.5), prop("g1", 2, "ast", 5.5), prop("g1", 3, "reb", 5.5),
                team("g1", "moneyline", team_id=11), team("g1", "game_total", 205.5),
                prop("g2", 4, "ftm", 4.5), team("g2", "moneyline", team_id=21), team("g2", "game_total", 205.5)]
    count = 0
    evaluate = model.evaluate

    def measured(legs):
        nonlocal count
        count += 1
        return evaluate(legs)

    monkeypatch.setattr(model, "evaluate", measured)
    found = model.generate(universe, max_evaluations=40, min_probability=.04)
    assert 0 < count <= 40
    assert {len(row["legs"]) for row in found} == {2, 3, 4}
    assert {row["scope"] for row in found} & {"same_game", "same_team", "opposing_players"}
    assert any(row["scope"] == "cross_game" for row in found)


def test_single_game_search_evaluates_two_and_three_legs_with_a_four_leg_size_enabled():
    model = analysis()
    universe = [prop("g1", 1, "pts", 19.5), prop("g1", 2, "ast", 5.5), prop("g1", 3, "reb", 5.5)]
    found = model.generate(universe)
    assert {len(row["legs"]) for row in found} == {2, 3}
    assert {row["scope"] for row in found} == {"same_team", "opposing_players"}


def test_ledger_preserves_original_multi_game_pick_and_corrects_outcomes(tmp_path):
    clock = [NOW]
    local_now = lambda: clock[0]
    store = SlateLedger(tmp_path, now=local_now)
    legs = [prop("g1", 1, "pts", 19.5), team("g2", "spread", line=-2, team_id=21)]
    forecast = analysis().evaluate(legs)
    saved = store.save(GAMES, forecast)
    assert store.save(GAMES, forecast | {"probability": 0.0}) == saved
    assert saved["lock_at"] == "2026-12-05T22:00:00.000000+00:00"
    assert store.pending_games() == {"g1", "g2"}
    with pytest.raises(ValueError, match="shadow"):
        store.save(GAMES, forecast, mode="paper")
    clock[0] += timedelta(hours=5)
    first = GAMES[0] | {"status": "final", "home_score": 120, "away_score": 106}
    second = GAMES[1] | {"status": "final", "home_score": 108, "away_score": 106}
    pair = {"team_id": 11, "player_id": 1, "played": True, "pts": 27}
    assert store.settle(first, "v1", players=[pair]) == 1
    assert store.records()[0]["status"] == "partial"
    assert store.records()[0]["joint_hit"] is None
    reopened = SlateLedger(tmp_path, now=local_now)
    assert reopened.pending_games() == {"g2"}
    with pytest.raises(ValueError, match="earliest included tipoff"):
        reopened.save(GAMES, analysis().evaluate([*legs, prop("g1", 2, "ast", 5.5)]))
    assert reopened.settle(second, "v1") == 1
    assert reopened.records()[0]["status"] == "push"
    assert reopened.records()[0]["market_settlement"] == "unverified"
    assert reopened.settle(second | {"home_score": 109}, "v2") == 1
    event = reopened.records(history=True)[0]
    assert event["status"] == "won" and event["joint_hit"] == 1
    assert event["probability"] == forecast["probability"]
    assert event["created_at"] == saved["created_at"]
    assert [row["status"] for row in event["legs"][1]["result_history"]] == ["push", "won"]
    assert reopened.settle(second | {"home_score": 109}, "v2") == 0
    assert reopened.evaluated_revisions() == {"g1": "v1", "g2": "v2"}
    assert reopened.summary("shadow")["groups"]["scope:cross_game"]["scored"] == 1


def test_individual_free_throw_fixture_and_voids_remain_separate(tmp_path):
    clock = [NOW]
    store = SlateLedger(tmp_path, environment="simulation", now=lambda: clock[0])
    model = analysis()
    free_throws = prop("g2", 4, "ftm", 5, ">=")
    store.save(GAMES, model.individual(free_throws), mode="individual")
    store.save(GAMES, model.evaluate([prop("g1", 1, "pts", 19.5), free_throws]), mode="shadow")
    clock[0] += timedelta(hours=3)
    assert store.sync([GAMES[0] | {"status": "postponed"}]) == 1
    assert store.records(mode="shadow")[0]["status"] == "partial"
    clock[0] += timedelta(hours=3)
    final = GAMES[1] | {"status": "final"}
    assert store.settle(final, "fts1", players=[{"player_id": 4, "team_id": 22, "played": True, "ftm": 7}]) == 2
    assert store.records(mode="individual")[0]["status"] == "won"
    assert store.records(mode="shadow")[0]["status"] == "void"
    assert not SlateLedger(tmp_path).records()
    clock[0] += timedelta(hours=1)
    assert store.settle(final, "fts2", players=[{"player_id": 4, "team_id": 22, "played": False}]) == 2
    individual = store.records(mode="individual", history=True)[0]
    assert individual["status"] == "void"
    assert [row.get("actual_value") for row in individual["legs"][0]["result_history"]] == [7.0, None]


def test_rescheduled_game_after_restart_closes_only_the_original_occurrence(tmp_path):
    clock = [NOW]
    store = SlateLedger(tmp_path, now=lambda: clock[0])
    forecast = analysis().individual(team("g1", "moneyline", team_id=11))
    original = store.save([GAMES[0]], forecast, mode="individual")
    clock[0] += timedelta(hours=5)
    reopened = SlateLedger(tmp_path, now=lambda: clock[0])
    revised = GAMES[0] | {"tipoff_at": (NOW + timedelta(days=1, hours=2)).isoformat()}
    assert reopened.sync([revised]) == 1
    saved = reopened.save([revised], forecast, mode="individual", cutoff_at=clock[0])
    assert original["id"] != saved["id"]
    assert reopened.pending_games() == {"g1"}
    clock[0] += timedelta(days=1)
    assert reopened.settle(revised | {"status": "final", "home_score": 108, "away_score": 102}, "rescheduled") == 1
    by_id = {row["id"]: row for row in reopened.records(mode="individual")}
    assert by_id[original["id"]]["status"] == "void"
    assert by_id[original["id"]]["legs"][0]["reason"] == "rescheduled_to_another_game_day"
    assert by_id[saved["id"]]["status"] == "won"
