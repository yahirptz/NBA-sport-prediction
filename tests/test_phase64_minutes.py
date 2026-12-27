"""Dated coverage calibration for conditional playing time."""

from datetime import date, timedelta

from src.phase64.minutes import _confirmed_workload, calibrate_context, calibrated_interval, fit_calibration, role_shift_estimate


FORECAST = "2026-12-20T23:30:00Z"
MINUTES = {"mean": 28., "p10": 24., "p50": 27., "p90": 32., "sd": 4., "support": [24., 32.], "weights": [.5, .5]}


def _scores():
    first = date(2026, 12, 12)
    return [MINUTES | {"day": (first + timedelta(days=day)).isoformat(), "available_at": "2026-12-19T10:00:00Z",
                      "actual": observed} for day in range(5) for observed in (20., 26., 27., 28., 36.)]


def test_calibration_uses_only_earlier_dates_with_labels_preceding_cutoff():
    originals = _scores()
    bank = fit_calibration(originals, cutoff=FORECAST, minimum_rows=1, minimum_dates=1)
    invalid = [MINUTES | {"day": "2026-12-20", "available_at": "2026-12-20T10:00:00Z", "actual": 77.},
               MINUTES | {"day": "2026-12-17", "available_at": FORECAST, "actual": 77.},
               MINUTES | {"day": "2026-12-17", "available_at": "2026-12-21T03:00:00Z", "actual": 77.}]
    checked = fit_calibration(originals + invalid, cutoff=FORECAST, minimum_rows=1, minimum_dates=1)
    assert checked == bank
    assert checked["rows"] == 25 and checked["game_days"] == 5
    assert checked["fit_through_game_day"] == "2026-12-16"


def test_wider_calibrated_interval_preserves_distribution_and_unknown_status():
    bank = fit_calibration(_scores(), cutoff=FORECAST, minimum_rows=1, minimum_dates=1)
    original = {99: {"minutes": MINUTES, "lineup": {"status": "unknown"}},
                100: {"minutes": None, "availability": "confirmed_unavailable"}}
    revised = calibrate_context(original, bank, cutoff=FORECAST)
    projected = revised[99]["minutes"]
    assert (projected["p10"], projected["p90"]) == (20., 36.)
    assert (projected["raw_p10"], projected["raw_p90"]) == (24., 32.)
    assert (projected["mean"], projected["p50"]) == (28., 27.)
    assert projected["support"] == MINUTES["support"] and projected["weights"] == MINUTES["weights"]
    assert projected["calibration"]["nominal_coverage"] == .8
    assert revised[99]["lineup"]["status"] == "unknown"
    assert revised[100]["minutes"] is None
    assert original[99]["minutes"]["p10"] == 24.


def test_unready_or_late_bank_never_revises_minutes():
    too_small = fit_calibration(_scores(), cutoff=FORECAST)
    ready = fit_calibration(_scores(), cutoff=FORECAST, minimum_rows=1, minimum_dates=1)
    assert too_small["status"] == "insufficient_history"
    assert calibrated_interval(MINUTES, too_small, cutoff=FORECAST) is None
    assert calibrated_interval(MINUTES, ready, cutoff="2026-12-20T22:00:00Z") is None


def test_interval_remains_physically_possible_when_calibration_margin_is_large():
    exaggerated = [case | {"actual": 75.} for case in _scores()]
    bank = fit_calibration(exaggerated, cutoff=FORECAST, minimum_rows=1, minimum_dates=1)
    interval = calibrated_interval(MINUTES, bank, cutoff=FORECAST)
    assert interval["p10"] == 0.
    assert interval["p90"] == 75.


def test_point_challenger_requires_matched_role_and_workload_direction():
    base = MINUTES | {"minutes_mean_by_window": {"3": 35.}}
    assert role_shift_estimate(base) is None
    assert role_shift_estimate(base | {"recent_start_share_change": -.5}) is None
    trial = base | {"recent_start_share_change": .5}
    assert role_shift_estimate(trial) == 30.1
    bank = fit_calibration(_scores(), cutoff=FORECAST, minimum_rows=1, minimum_dates=1)
    revised = calibrate_context({99: {"minutes": trial}}, bank, cutoff=FORECAST)[99]["minutes"]
    assert revised["mean"] == 28.
    assert revised["experimental_role_shift"]["expected_minutes"] == 30.1


def test_workload_evidence_requires_two_clocks_and_confirmation():
    evidence = {"status": "confirmed", "minutes_cap": 25, "source": "fixture",
                "published_at": "2026-12-20T22:00:00Z", "retrieved_at": "2026-12-20T22:01:00Z"}
    assert _confirmed_workload({"workload_evidence": evidence}, FORECAST) == evidence
    late = evidence | {"retrieved_at": "2026-12-20T23:31:00Z"}
    assert _confirmed_workload({"workload_evidence": late}, FORECAST) == {}
    projected = evidence | {"status": "projected"}
    assert _confirmed_workload({"workload_evidence": projected}, FORECAST) == {}
