import numpy as np
import pandas as pd

from src.phase46.team import _dated_windows, _draw_recent_pair, _home_frequency


def test_team_training_and_residual_dates_exclude_late_publications():
    days = pd.date_range("2025-10-01", periods=61).repeat(4)
    frame = pd.DataFrame({"game_date": days, "feature_cutoff": days.tz_localize("UTC") + pd.Timedelta(hours=13),
                          "available_at": days.tz_localize("UTC") + pd.Timedelta(days=1, hours=6)})
    frame.loc[0, "available_at"] = pd.Timestamp("2025-11-19T05:00:00Z")
    frame.loc[235, "available_at"] = pd.Timestamp("2025-11-30T14:00:00Z")
    fit, residual, held = _dated_windows(frame, pd.Timestamp("2025-11-30"), pd.Timestamp("2025-11-30"))
    assert 0 not in fit.index
    assert 235 not in residual.index
    assert fit.available_at.max() < residual.feature_cutoff.min()
    assert residual.available_at.max() < held.feature_cutoff.min()


def test_recency_sampling_keeps_paired_residuals_and_has_reproducible_scores():
    center = [110, 90]
    draws = _draw_recent_pair(center, np.array([[-10, -9], [10, 9], [20, 18]]), [0, .85, .15], 1000, 46)
    assert {tuple(row) for row in draws} == {(120, 99), (130, 108)}
    np.testing.assert_array_equal(draws, _draw_recent_pair(center, np.array([[-10, -9], [10, 9], [20, 18]]),
                                                         [0, .85, .15], 1000, 46))
    tied = _draw_recent_pair([100, 100], np.array([[0, 0]]), [1.], 100, 46)
    assert set(tied[:, 0] - tied[:, 1]) == {-1, 1}


def test_home_frequency_excludes_same_day_late_and_other_site_games():
    history = pd.DataFrame({"game_date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-03"]),
                            "available_at": pd.to_datetime(["2026-01-02T05:00:00Z", "2026-01-02T06:00:00Z",
                                                           "2026-01-03T15:00:00Z", "2026-01-03T05:00:00Z"]),
                            "home_pts": [112, 90, 95, 100], "away_pts": [105, 99, 105, 104],
                            "neutral_site": [False, True, False, False]})
    held = pd.DataFrame({"game_date": [pd.Timestamp("2026-01-03")],
                         "feature_cutoff": [pd.Timestamp("2026-01-03T13:00:00Z")], "neutral_site": [False]})
    assert _home_frequency(history, held).tolist() == [2 / 3]
