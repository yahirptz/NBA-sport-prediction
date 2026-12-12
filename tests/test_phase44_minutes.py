import numpy as np
import pandas as pd

from src.phase3.training import TrainingConfig
from src.phase44.minutes import (ROLE_COLUMNS, MinutesDistribution, _actual_participation, _availability_scores,
                                 expanding_projection)


def _fixture(days=60, players=8):
    count = days * players
    anchors = np.tile(np.arange(players) * 5. + 8., days)
    frame = pd.DataFrame({column: anchors for column in ROLE_COLUMNS})
    frame["game_date"] = np.repeat(pd.date_range("2026-01-01", periods=days), players)
    frame["game_id"] = np.repeat([str(i) for i in range(days)], players)
    frame["player_id"] = np.tile(np.arange(1, players + 1), days)
    frame["games_prior"] = np.arange(count) / players + 5
    frame["actual_minutes"] = anchors + np.sin(np.arange(count) * .73) * 7
    return frame


def test_minutes_distributions_preserve_quantiles_duration_and_unknown_roles():
    fit = _fixture(days=10)
    fitted = MinutesDistribution.fit(fit, fit.mean_minutes_10)
    players = pd.DataFrame({"mean_minutes_10": [1., 21., 49., np.nan], "games_prior": [1, 50, 60, 0]})
    summary = fitted.predict(players, [1., 25., 49., 16.], maximum=48)
    assert summary.minutes_lower.between(0., 48.).all()
    assert summary.minutes_upper.between(0., 48.).all()
    assert (summary.minutes_lower <= summary.minutes_median).all()
    assert (summary.minutes_median <= summary.minutes_upper).all()
    assert summary.minutes_mean.between(0., 48.).all()
    assert summary.minutes_over_48_probability.eq(0.).all()
    assert summary.minutes_reduced_probability.iloc[0] == 0.
    assert summary.minutes_expanded_probability.iloc[2] == 0.
    assert pd.isna(summary.minutes_reduced_probability.iloc[3])
    longer = fitted.predict(players, [1., 25., 49., 16.], maximum=53)
    assert longer.minutes_over_48_probability.iloc[2] > 0.


def test_minutes_out_of_fold_only_uses_preceding_labels():
    frame = _fixture()
    parameters = dict(folds=5, first_date="2026-01-01", final_holdout="2026-02-22")
    config = TrainingConfig(threads=1, min_fit_rows=24)
    projected, windows = expanding_projection(frame, config, **parameters)
    changed = frame.copy()
    changed.loc[changed.game_date.ge("2026-02-22"), "actual_minutes"] = 60.
    alternate, _ = expanding_projection(changed, config, **parameters)
    assert {window["kind"] for window in windows} == {"oof", "final_holdout"}
    assert all(window["fit_through"] < window["calibration_from"] <= window["labels_through"]
               < window["first_predicted"] for window in windows)
    assert not projected.duplicated(["game_id", "player_id"]).any()
    pd.testing.assert_frame_equal(projected, alternate)


def test_nonparticipation_requires_the_matching_verified_box_and_team():
    players = pd.DataFrame({"game_id": ["g", "g", "g"], "player_id": [1, 2, 3], "team_id": [1, 1, 2],
                            "revision": ["r", "r", "r"], "played": [True, False, True], "minutes": [30, 0, 12]})
    records = pd.DataFrame({"game_id": ["g"] * 5, "player_id": [1, 2, 3, 4, 2], "team_id": [1] * 5,
                            "box_revision": ["r", "r", "r", "r", "other"], "game_date": ["2026-12-10"] * 5,
                            "availability": ["missing", "confirmed_unavailable", "missing", "missing", "missing"]})
    actual = _actual_participation(players, records)
    report = _availability_scores(actual)
    assert report["roster_records"] == 5
    assert report["verified_participation"] == 2
    assert report["unresolved"] == 3
    assert report["out_of_sample"] is None
    assert next(row for row in report["by_status"] if row["designation"] == "confirmed_unavailable")["played"] == 0
