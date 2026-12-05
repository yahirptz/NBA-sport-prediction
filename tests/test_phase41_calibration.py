"""Tests for shadow-only joint reliability research."""
import json

import numpy as np
import pandas as pd
import pytest

from src.phase4.calibration import (
    CANDIDATES, REPORT_PATH, VERSION, ResearchCalibrator, _bounds, _check_partitions, _evaluate,
    read_calibration_report,
)
from src.phase4.joint import PropLeg


def _cohort(start):
    generator = np.random.default_rng(42)
    days = pd.date_range(start, periods=12)
    probabilities = np.linspace(.1, .98, 48)
    labels = generator.random(len(probabilities)) < (.03 + .8 * probabilities)
    entries = []
    legs = (PropLeg("pts", ">", 20.5), PropLeg("ast", ">", 3.5))
    for i, (p, actual) in enumerate(zip(probabilities, labels, strict=True)):
        entries.append({"day": days[i // 4], "game_id": f"game-{i}", "player_id": i % 12, "legs": legs,
                        "leg_count": len(legs), "leg_hits": (1, 1) if actual else (i % 2, (i + 1) % 2),
                        "marginals": (p + .1 * (1 - p), p + .35 * (1 - p)), "actual": int(actual), "raw": p,
                        "effective_n": 20 + i % 30, "minutes_sd": 4 + i % 7})
    return pd.DataFrame.from_records(entries)


def test_calibration_uses_strictly_disjoint_game_dates():
    fitting, choosing, held_out = (_cohort(start) for start in ("2023-11-01", "2024-11-01", "2025-11-01"))
    _check_partitions(fitting, choosing, held_out)
    with pytest.raises(ValueError, match="disjoint"):
        _check_partitions(fitting, choosing, choosing)
    with pytest.raises(ValueError, match="both outcome classes"):
        _check_partitions(fitting, choosing, held_out.assign(actual=1))


@pytest.mark.parametrize("method", CANDIDATES)
def test_calibration_outputs_valid_bounded_shadow_estimates(method):
    fit = ResearchCalibrator.fit(method, _cohort("2023-11-01"))
    holdout = _cohort("2025-11-01")
    estimates, bounded_share = fit.probabilities(holdout)
    np.testing.assert_array_equal(estimates, fit.probabilities(holdout)[0])
    assert (0 <= estimates).all() and (estimates <= 1).all()
    assert 0 <= bounded_share <= 1
    if fit.marginal is None:
        lower, upper = np.asarray([_bounds(row) for row in holdout.marginals]).T
        assert (estimates >= lower).all() and (estimates <= upper).all()
    assert fit.artifact()["status"] == "experimental research"
    scored = _evaluate(holdout, fit)
    assert scored["overall"]["n"] == len(holdout)
    assert scored["overall"]["brier_difference_from_raw"]["clusters"] == 12
    assert scored["original_high_probability_cohort"]["n"] == int(holdout.raw.ge(.90).sum())


def test_optional_report_reader_ignores_invalid_or_missing_reports(tmp_path):
    path = tmp_path / REPORT_PATH
    assert read_calibration_report(tmp_path) is None
    path.parent.mkdir(parents=True)
    path.write_text("damaged local JSON", encoding="utf-8")
    assert read_calibration_report(tmp_path) is None
    report = {"version": VERSION, "promoted": False}
    path.write_text(json.dumps(report), encoding="utf-8")
    assert read_calibration_report(tmp_path) == report
