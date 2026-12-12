from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.phase42.config import IntelligenceSettings
from src.phase42.service import IntelligenceEngine
from src.phase43.context import _adjust_patterns, _discovery
from src.phase44.calibration import METHODS, ProbabilityCalibrator, calibration_diagnostics, fit_calibrator
from src.phase44.components import ATTEMPTS, COUNTS, MAKES, ComponentModel, threshold_probability
from src.phase44.errors import reliability_row


@pytest.mark.parametrize("method", METHODS)
def test_monotone_calibration_round_trip_is_out_of_time_and_version_bound(method, tmp_path):
    p = np.tile(np.linspace(0, 1, 20), 15)
    dates = pd.Series(np.repeat(pd.date_range("2026-01-01", periods=15), 20))
    y = np.random.default_rng(12).binomial(1, .2 + .6 * p)
    model = fit_calibrator(method, p, y, dates, model_version="fixed")
    model.save(tmp_path / "a.json")
    model = ProbabilityCalibrator.load(tmp_path / "a.json")
    ordered = np.linspace(0, 1, 100)
    later = ["2026-02-01"] * len(ordered)
    result = model.apply(ordered, model_version="fixed", observation_dates=later)
    assert np.all(np.diff(result) >= -1e-12) and min(result) >= 0 and max(result) <= 1
    with pytest.raises(ValueError, match="version"):
        model.apply(ordered, model_version="different", observation_dates=later)
    with pytest.raises(ValueError, match="later"):
        model.apply(p, model_version="fixed", observation_dates=dates)
    with pytest.raises(ValueError, match="Insufficient"):
        fit_calibrator(method, p[:20], y[:20], dates[:20], model_version="fixed")
    assert sum(bucket["n"] for bucket in calibration_diagnostics(y, p)["probability_bands"]) == len(y)


def test_count_draws_are_coherent_reproducible_and_monotonic_with_missing_history():
    expected = {stat: lambda x: np.full(len(x), 5.0) for stat in (*ATTEMPTS, *COUNTS)}
    model = ComponentModel(expected, dict(zip(MAKES, (.49, .34, .74))), dict.fromkeys(expected, .20))
    inputs = pd.DataFrame({"minutes_mean": [13., 35., np.nan], "minutes_lower": [5., 27., np.nan],
                           "minutes_upper": [20., 41., np.nan], "games_prior": [2, 10, 0]})
    stats = model.sample(inputs, samples=250)
    replay = model.sample(inputs, samples=250)
    assert all(np.array_equal(values, replay[stat]) for stat, values in stats.items())
    assert all(np.all(stats[made] <= stats[attempts]) for attempts, made in zip(ATTEMPTS, MAKES, strict=True))
    assert np.array_equal(stats["pts"], 2 * stats["fg2m"] + 3 * stats["fg3m"] + stats["ftm"])
    assert np.array_equal(stats["pts_reb_ast"], stats["pts"] + stats["reb"] + stats["ast"])
    assert all(np.all(stat >= 0) for stat in stats.values())
    assert np.all(stats["minutes"] <= 48)
    assert np.all(threshold_probability(stats["pts"], 20, ">=") <= threshold_probability(stats["pts"], 15, ">="))
    chances = [threshold_probability(stats["pts"], 20, direction) for direction in (">", "<", "=")]
    np.testing.assert_allclose(sum(chances), np.ones(3))


def test_mistakes_keep_opportunity_and_conversion_distinct_and_exclude_nonparticipants():
    row = {"game_id": "g", "game_date": "2026-01-01", "player_id": 1, "snapshot_id": 2, "prediction_id": 3,
           "model_version": "v", "cutoff_at": "2026-01-01T22:00:00Z", "evaluated_at": "later", "box_revision": "r",
           "target": "pts", "threshold": 20, "operator": ">=", "probability": .80, "predicted_class": 1,
           "outcome": 0, "brier": .64, "actual_value": 12, "evaluation_status": "evaluated",
           "actual": {"played": True, "minutes": 24, "pts": 12, "fga": 15, "fgm": 4}}
    player = {"projections": {"minutes": {"mean": 32, "lower": 28, "upper": 37},
                              "fga": {"mean": 16, "lower": 12, "upper": 21}, "fgm": {"mean": 8}}}
    measured = reliability_row(row, player)["measured"]
    assert measured["minutes"]["interval_result"] == "below"
    assert measured["fga"]["interval_result"] == "within"
    assert measured["fg_pct"]["kind"] == "conversion"
    assert measured["fg_pct"]["actual_minus_expected"] == pytest.approx(4/15 - .5)
    assert "rebound_chances" not in measured
    inactive = row | {"actual": {"played": False}, "outcome": None, "evaluation_status": "void"}
    assert reliability_row(inactive, player)["measured"] == {}


def test_direction_repeating_with_a_weak_holdout_stays_exploratory():
    groups = [[], []]
    for i, day in enumerate(pd.date_range("2023-11-01", periods=120)):
        group = i % 2
        outcome = i < 96 and group == 0 or i >= 96 and i % 5 == 0 and group == 0
        groups[group].append({"game_date": str(day.date()), "outcome": "hit" if outcome else "miss"})
    test = _discovery(*groups, .5)
    assert test["holdout_direction_repeated"]
    _adjust_patterns([{"test": test}])
    assert test["holm_p_value"] < .05 and test["holdout_holm_p_value"] > .05
    assert not test["repeated_at_5_percent"]

def test_automatic_advanced_recovery_honors_daily_limit_and_prediction_guard(tmp_path):
    batches = []
    advanced = SimpleNamespace(collect_published=lambda *args, **options: batches.append((args, options)) or {"events": 4})
    now = datetime(2026, 12, 11, 22, tzinfo=timezone.utc)
    engine = IntelligenceEngine(tmp_path, IntelligenceSettings(auto_collect_advanced=True), advanced=advanced, now=lambda: now)
    assert engine.collect(None, (), recover=True, deadline=now) is None
    result = engine.collect(None, (), recover=True, deadline=now + timedelta(minutes=3))
    assert result == {"events": 4}
    assert len(batches) == 1 and batches[0][0] == ("2026-27",)
    assert batches[0][1]["limit"] == 80 and batches[0][1]["already_locked"]
    assert engine.collect(None, (), recover=True) is None
    assert engine.collect(None, (), recover=True, local_day=date(2026, 12, 12)) == {"events": 4}
