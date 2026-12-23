"""V6.2 training, weighting and calibration must precede every tested date."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.phase62.models import THRESHOLD, date_folds, historical_trials, locked_replay, optimal_weights, predict_calibration, shrink_missing


def test_every_game_day_stays_in_a_single_walk_forward_partition():
    days = pd.date_range("2025-10-01", periods=90)
    frame = pd.DataFrame({"game_date": np.repeat(days, 3)})
    folds = list(date_folds(frame, days[44], folds=3))
    assert len(folds) == 3
    assert sum(fold["test"].sum() for fold in folds) == 46 * 3
    assert not (np.stack([fold["test"] for fold in folds]).sum(axis=0) > 1).any()
    for masks in folds:
        dates = [frame.loc[mask, "game_date"] for mask in masks.values()]
        assert all(cut.min() > prior.max() for prior, cut in zip(dates[:-1], dates[1:], strict=True))
        assert all(cut.value_counts().eq(3).all() for cut in dates)


def test_calibrators_and_missing_information_shrink_return_supported_probabilities():
    forecast = np.tile([.1, .5, .9], 90)
    actual = np.tile([0, 0, 1], 90)
    for method in ("sigmoid", "isotonic"):
        probabilities = predict_calibration(forecast, actual, np.array([.2, .8]), method)
        assert 0 <= probabilities[0] < probabilities[1] <= 1
        assert np.isnan(predict_calibration(forecast[:10], actual[:10], [.4], method)).all()
    shrink = shrink_missing([.02, .99, .99], [True, True, False])
    assert np.allclose(shrink, [.14, .8675, .99])
    weights = optimal_weights(np.array([[.9, .1], [.1, .9]]), [1, 0])
    assert np.isclose(weights.sum(), 1) and weights[0] > .99


def test_historical_holdout_outcomes_cannot_change_weights_or_probability_buckets(tmp_path: Path):
    class FixedEstimate:
        def __init__(self, probability):
            self.probability = probability

        def fit(self, frame, labels):
            assert list(frame) == ["home", "games_prior"]
            return self

        def predict_proba(self, frame):
            prob = np.full(len(frame), self.probability)
            return np.column_stack((1 - prob, prob))

    n = 90 * 14
    days = pd.date_range("2025-10-01", periods=90)
    frame = pd.DataFrame({"game_date": np.repeat(days, 14), "game_id": np.repeat(np.arange(90), 14),
                          "player_id": np.tile(np.arange(14), 90), "home": np.arange(n) % 2,
                          "games_prior": np.arange(n) + 5})
    for market, line in THRESHOLD.items():
        frame[f"actual_{market}"] = np.where(np.arange(n) % 3 > 0, line, line - 1)
    models = {"low": lambda: FixedEstimate(.35), "high": lambda: FixedEstimate(.75)}
    first = historical_trials(frame, {}, tmp_path, first_holdout=days[60], folds=1, models=models)
    changed = frame.copy()
    for market, line in THRESHOLD.items():
        changed.loc[changed.game_date.ge(days[60]), f"actual_{market}"] = line
    second = historical_trials(changed, {}, tmp_path, first_holdout=days[60], folds=1, models=models)
    before, after = first["pts"], second["pts"]
    assert before["folds"] == after["folds"]
    label = "weighted_rolling_ensemble"
    assert before["approaches"][label]["reliability"][0]["forecast"] == after["approaches"][label]["reliability"][0]["forecast"]
    assert before["approaches"][label]["brier"] != after["approaches"][label]["brier"]


def test_locked_replay_excludes_late_box_results_from_earlier_calibration(tmp_path, monkeypatch):
    days = pd.date_range("2026-12-01T20:00:00Z", periods=12)
    rows = pd.DataFrame([
        {"game_date": day.date().isoformat(), "game_id": str(index), "target": "pts",
         "player_id": player, "probability": .55 + player % 4 / 10, "actual": player % 2,
         "model_version": "fixture-v1", "availability": "confirmed_available", "lineup": "unknown",
         "created_at": day, "evaluated_at": day + pd.Timedelta(days=3) if player % 2 else day + pd.Timedelta(hours=3)}
        for index, day in enumerate(days) for player in range(40)
    ])
    monkeypatch.setattr("src.phase62.models._locked_rows", lambda path, at: rows)
    touch = tmp_path / "fixture.sqlite3"
    touch.touch()
    report = locked_replay(touch, days[-1] + pd.Timedelta(days=4))
    checked = report["markets"]["pts"]
    assert checked["rows"] == checked["missing_context_rows"] == 160
    assert all(fold["calibration_rows_known_before_first_forecast"] == 140 for fold in checked["folds"])
    assert checked["approaches"]["production_sigmoid"] == {"n": 0}
