"""Temporal and pairing safeguards for V6.1 research comparisons."""
import numpy as np
import pandas as pd

from src.phase61.benchmark import _forecast_scenarios, _lagged_profile, _position_allowed, _travel_context, _trial


def test_matchup_ignores_own_outcome_and_every_result_from_the_same_day():
    rows = pd.DataFrame({"game_id": ["a", "b", "c", "d"], "player_id": [1] * 4, "opponent": ["BOS"] * 4,
                         "game_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-02", "2026-01-03"]),
                         "actual_pts": [12, 20, 40, 99], "actual_reb": [4, 9, 3, 15], "actual_ast": [2, 5, 2, 10]})
    replay, columns = _lagged_profile(rows, ["player_id", "opponent"], "matchup", 8, 1)
    assert columns == ("matchup_pts", "matchup_reb", "matchup_ast")
    assert np.isnan(replay.iloc[0].matchup_pts)
    assert list(replay.matchup_pts.iloc[1:]) == [12., 12., 21.]


def test_simulation_uses_intact_scenarios_and_identical_marginals_for_independence():
    donors = pd.DataFrame({"context": [25.] * 20, "points": [10] * 10 + [25] * 10,
                           "rebounds": [2] * 10 + [8] * 10})
    query = pd.Series({"context": 25., "points": 25., "rebounds": 8.})
    pair = {"both": ("points", 20, "rebounds", 5)}
    result = _forecast_scenarios(donors, query, ["context"], pair, np.random.default_rng(61))["both"]
    assert result["actual"] == 1
    assert np.isclose(result["conditional_independence"], .25)
    assert np.isclose(result["conditional_exact_joint"], .5)
    assert np.isclose(result["raw_empirical_joint"], .5)
    assert .46 < result["conditional_2048_draws"] < .54


def test_feature_comparison_reports_missing_inputs_and_uses_matched_rows():
    seed = pd.DataFrame({"game_date": pd.date_range("2025-12-01", periods=12),
                         "outcome": [0, 1] * 6,
                         "base": [0., 1.] * 6,
                         "new": [None, None, 0., 1., 0., 1., 0., 1., 0., 1., 0., 1.]})
    holdout = seed.assign(game_date=pd.date_range("2026-01-01", periods=12))
    result = _trial(seed, holdout, ["base"], ["new"], minimum=(5, 5, 5, 5))
    assert result["status"] == "research_only"
    assert result["fit_rows"] == result["covered_holdout_rows"] == 10
    assert result["matched_baseline"]["n"] == result["candidate"]["n"] == 10
    assert _trial(seed, holdout, ["base"], ["absent"])["status"] == "unavailable"


def test_position_profile_excludes_post_cutoff_results_and_roster_changes():
    days = ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
    saved = pd.DataFrame({"game_id": ["a", "b", "c", "d"], "game_date": days, "player_id": [1] * 4,
                          "team_id": [10] * 4, "opponent_id": [11] * 4, "target": ["pts"] * 4,
                          "threshold": [20] * 4, "actual_value": [20., 30., 90., 100.], "actual_minutes": [30.] * 4,
                          "cutoff_at": pd.to_datetime([f"{day}T12:00:00Z" for day in days], utc=True),
                          "evaluated_at": pd.to_datetime(["2026-01-01T23:00:00Z", "2026-01-02T23:00:00Z",
                                                          "2026-01-04T13:00:00Z", "2026-01-04T20:00:00Z"], utc=True)})
    roster = pd.DataFrame({"team_id": [10, 10], "player_id": [1, 1], "position": ["F", "G"],
                           "position_source": ["nba_roster", "nba_roster"],
                           "retrieved_at": ["2025-12-31T18:00:00Z", "2026-01-04T13:00:00Z"]})
    profile = _position_allowed(saved, roster).set_index("game_id")
    assert profile.loc["d", "position"] == "F"
    assert profile.loc["d", "opponent_listed_position_per36"] == 30.
    assert np.isnan(profile.loc["b", "opponent_listed_position_per36"])


def test_arena_distance_uses_only_schedule_receipts_visible_at_lock():
    clock = pd.Timestamp("2026-01-04T12:00:00Z")
    saved = pd.DataFrame({"game_id": ["next"], "game_date": ["2026-01-04"], "team_id": [1], "cutoff_at": [clock]})
    games = pd.DataFrame({"game_id": ["last", "next", "next"], "game_date": ["2026-01-03", "2026-01-04", "2026-01-04"],
                          "home_team_id": [1, 3, 3], "away_team_id": [2, 1, 1], "status": ["final", "scheduled", "final"],
                          "retrieved_at": ["2026-01-03T23:00:00Z", "2026-01-04T10:00:00Z", "2026-01-04T23:00:00Z"],
                          "venue_latitude": [0., 0., 0.], "venue_longitude": [0., 1., 90.]})
    result = _travel_context(saved, games)
    assert np.isclose(result.arena_distance_km.iloc[0], 111.1949, atol=.0001)
