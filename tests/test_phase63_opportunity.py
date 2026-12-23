import numpy as np
import pandas as pd
import pytest

from src.phase63.opportunity import RECIPE, _prior, simulate_game


CUTOFF = "2026-12-22T21:00:00Z"
GAME = {"game_id": "0022600470", "game_date": "2026-12-22", "tipoff_at": "2026-12-22T23:00:00Z",
        "home_team_id": 100, "away_team_id": 200}
PROFILE = {"games": 20, "observed_box_minutes": 550., "minute_mean": 28., "minute_sd": 4.8,
           "per_minute": {"pts": .77, "reb": .25, "ast": .18, "fgm": .28, "fga": .57, "fg3m": .10,
                          "fg3a": .24, "ftm": .12, "fta": .18, "oreb": .05, "dreb": .2}}
LEAGUE = {"games": 20, "pace": 97., "pace_sd": 5.8, "pts": 112., "fgm": 40., "fga": 88., "fg3m": 14.,
          "fg3a": 37., "ftm": 18., "fta": 23., "oreb": 10., "dreb": 32., "ast": 25., "home_half_gap": 1.3,
          "allowed_fga": 89., "allowed_fg3a": 36., "allowed_fgm": 41., "allowed_fg3m": 13.,
          "allowed_fta": 22., "allowed_ftm": 17., "allowed_pts": 112., "opp_fga": 87., "opp_fgm": 40.}


@pytest.fixture
def inputs():
    roster = [{"player_id": i, "team_id": team, "cutoff_at": CUTOFF, "availability": "questionable" if i == 1 else None}
              for team, base in ((100, 0), (200, 20)) for i in range(base + 1, base + 10)]
    players = {f"{row['team_id']}:{row['player_id']}": PROFILE.copy() for row in roster}
    players["100:2"]["play_by_play"] = {"games": 8, "observed_on_court_minutes": 241.,
                                         "per_minute": {"team_missed_fga": 1.05, "opponent_missed_fga": 1.15,
                                                        "teammate_fgm": .85}}
    bank = {"recipe": RECIPE, "source_cutoff": "2026-12-22T20:00:00Z", "ready_at": "2026-12-22T20:04:00Z",
            "known_through": "2026-12-21", "version": "fixture-1", "league": LEAGUE, "players": players,
            "teams": {"100": LEAGUE, "200": LEAGUE},
            "periods": {"games": 240, "league": [.29, .25, .26, .20],
                        "teams": {"100": {"shares": [.32, .25, .23, .20], "games": 22}}}}
    return roster, bank


def test_same_regulation_draws_reconcile_every_level_and_shot_opportunity(inputs):
    roster, bank = inputs
    result = simulate_game(roster, GAME, bank, samples=256)
    again = simulate_game(roster, GAME, bank, samples=256)
    first_half = result.draws("h1", "game_total", 0)
    second_half = result.draws("h2", "game_total", 0)
    full = result.draws("full_game", "game_total", 0)
    assert np.array_equal(first_half + second_half, full)
    assert np.array_equal(full, again.draws("full_game", "game_total", 0))
    assert np.array_equal(result.draws("q1", "team_total", 100) + result.draws("q1", "team_total", 200),
                          result.draws("q1", "game_total", 0))
    assert result.draws("q1", "team_total", 100).mean() > result.draws("q4", "team_total", 100).mean()
    assert result.draws("q1", "game_total", 0).min() >= 0
    for team, ids in ((100, range(1, 10)), (200, range(21, 30))):
        summaries = result.game["trace"][str(team)]
        named = sum(result.players[player]["pts"] for player in ids)
        assert np.allclose(summaries["team_minutes"], 240.)
        assert np.array_equal(named + summaries["reserve_points"], result.teams[team])
        assert (summaries["assists"] <= summaries["field_goals"]).all()
    home, away = result.game["trace"]["100"], result.game["trace"]["200"]
    assert (home["team_rebounds"] + away["team_rebounds"] <= home["missed_shots"] + away["missed_shots"]).all()
    assert np.array_equal(result.draws("full_game", "pts_reb_ast", 1),
                          sum(result.draws("full_game", stat, 1) for stat in ("pts", "reb", "ast")))
    assert 0 < result.probability("full_game", "pts_reb_ast", 1, ">=", 28) < 1


def test_scenarios_exclude_confirmed_absences_and_distinguish_proxies(inputs):
    roster, bank = inputs
    original = simulate_game(roster, GAME, bank, samples=256, minute_overrides={2: {"expected": 32, "sd": 6}})
    scenario = simulate_game(roster, GAME, bank, samples=256, participation={1: False})
    assert original.evidence["1"]["availability"] == "questionable"
    assert original.evidence["1"]["lineup_status"] == "unreported"
    assert original.evidence["1"]["lineup_confirmed"] is False
    assert original.evidence["1"]["participation_condition"] == "if_active"
    assert original.evidence["1"]["projected_minutes"]["p10"] < original.evidence["1"]["projected_minutes"]["p90"]
    assert original.evidence["2"]["verified_historical_exposure"]["games"] == 8
    assert "estimated_teammate_makes_while_on_court" in original.evidence["2"]["opportunity_proxies"]
    assert "potential assists" in original.evidence["2"]["direct_tracking_unavailable"]
    assert "1" not in scenario.evidence
    roster[0]["availability"] = "confirmed_unavailable"
    confirmed = simulate_game(roster, GAME, bank, samples=256, participation={1: True})
    assert "1" not in confirmed.evidence
    assert confirmed.probability("q1", "pts", 1, ">=", 5) is None


def test_no_period_forecasts_without_verified_history_and_no_unsafe_clock(inputs):
    roster, bank = inputs
    full_only = simulate_game(roster, GAME, bank | {"periods": {}}, samples=64)
    assert full_only.draws("full_game", "game_total", 0) is not None
    assert full_only.draws("q1", "game_total", 0) is None
    assert simulate_game(roster, GAME, bank | {"ready_at": "2026-12-22T21:00:01Z"}, samples=64) is None
    assert simulate_game(roster, GAME, bank | {"known_through": "2026-12-22"}, samples=64) is None
    assert simulate_game(roster, GAME | {"actual_tipoff_at": "2026-12-22T20:59:00Z"}, bank, samples=64) is None
    with pytest.raises(ValueError, match="draw count"):
        simulate_game(roster, GAME, bank, samples=9999)


def test_historical_filter_requires_both_prior_game_day_and_on_time_receipt():
    data = pd.DataFrame({"game_date": ["2026-12-20", "2026-12-21", "2026-12-22", "2026-12-23"],
                         "available_at": ["2026-12-22T20:00:00Z", "2026-12-22T23:00:00Z",
                                          "2026-12-22T20:00:00Z", "2026-12-22T20:00:00Z"],
                         "game_id": ["verified", "late", "same_day", "future"]})
    assert _prior(data, pd.Timestamp(CUTOFF), days=15).game_id.tolist() == ["verified"]
