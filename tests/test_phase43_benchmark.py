"""Check that replay outcomes cannot leak into benchmark input cohorts."""
import numpy as np
import pandas as pd

from src.phase43.benchmark import _lagged_role_context, _score_experiment


def test_role_features_never_include_the_current_or_future_game():
    days = pd.date_range("2025-10-21", periods=7)
    history = pd.DataFrame({
        "game_id": [f"history-{i}" for i in range(7)], "player_id": 1, "game_date": days,
        "opponent": "BOS", "games_prior": 12, "mean_minutes_10": 30, "mean_ast_10": 7,
        "mean_reb_10": 3, "mean_fga_10": 10, "actual_minutes": 30, "actual_reb": 3, "actual_ast": 4,
        "actual_pts": [10, 10, 10, 10, 10, 100, 180],
    })
    scored = _lagged_role_context(history)
    assert pd.isna(scored.loc[4, "opponent_role_pts_per36"])
    assert scored.loc[5, "opponent_role_pts_per36"] == 12.
    assert scored.loc[6, "opponent_role_pts_per36"] == 30.


def test_calibration_with_many_rows_on_two_earlier_slates_stays_unavailable():
    frame = pd.DataFrame({
        "game_date": np.repeat(["2026-12-06", "2026-12-08"], 100), "outcome": np.tile([0, 1], 100),
        "forecast_logit": np.tile([-.7, .7], 100),
    })
    result = _score_experiment(frame, frame, ["forecast_logit"])
    assert result["status"] == "insufficient_evidence"
    assert result["fit_dates"] == 2
