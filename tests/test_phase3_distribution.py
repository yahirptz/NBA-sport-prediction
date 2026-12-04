"""Validate chronological and statistical guarantees of coherent donor simulation."""
import math

import numpy as np
import pandas as pd
import pytest

from src.phase3.distribution import OutcomeDistribution, benchmark_joint, history_from_view


def box(player, day, *, high=False, **changes):
    date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)
    values = {
        "game_id": f"{day:04}", "game_date": date, "player_id": player,
        "played": True, "minutes": 30.5 if high else 15,
        "pts": 22 if high else 4, "reb": 10 if high else 2, "ast": 10 if high else 1,
        "stl": int(high), "blk": int(high), "tov": 2, "fga": 14 if high else 6,
        "fgm": 8 if high else 2, "fg3a": 5 if high else 2, "fg3m": 4 if high else 0,
        "ftm": 2 if high else 0, "fta": 3 if high else 0, "home": day % 2 == 0,
        "opponent_id": 100,
    }
    return values | changes


def history(days=35):
    return pd.DataFrame([box(player, day, high=day % 2 == 0) for player in (1, 2) for day in range(days)])


def test_threshold_partition_monotonicity_and_supported_statistics():
    forecast = OutcomeDistribution.fit(history(), cutoff="2026-03-01T18:00Z").forecast(1)
    whole = forecast.threshold("pts", 22, ">=")
    assert whole["push"] > 0
    assert whole["over"] + whole["under"] + whole["push"] == pytest.approx(1)
    assert whole["probability"] == pytest.approx(whole["over"] + whole["push"])
    half = forecast.threshold("pts", 21.5, "<=")
    assert half["push"] == 0
    assert half["probability"] == pytest.approx(half["under"])
    assert forecast.threshold("pts", 22, ">=")["probability"] <= forecast.threshold("pts", 20, ">=")["probability"]
    for selector in (("unavailable", 2, ">"), ("pts", float("nan"), ">"), ("pts", -1, ">"), ("pts", 4, "==")):
        with pytest.raises(ValueError):
            forecast.threshold(*selector)
    for stat in ("fga", "fta", "stl_blk", "pts_reb_ast", "double_double", "triple_double"):
        result = forecast.summary(stat)
        assert 0 <= result["lower"] <= result["median"] <= result["upper"]


def test_correlated_simulations_keep_logical_and_statistical_relationships():
    forecast = OutcomeDistribution.fit(history(), cutoff="2026-03-01T18:00Z").forecast(1)
    simulated = forecast.simulate(5_000, seed=10)
    pd.testing.assert_frame_equal(simulated, forecast.simulate(5_000, seed=10))
    assert np.all(simulated.to_numpy() >= 0)
    assert simulated.fg3m.le(simulated.fgm).all()
    assert simulated.fgm.le(simulated.fga).all()
    assert simulated.pts.eq(2 * simulated.fgm + simulated.fg3m + simulated.ftm).all()
    assert simulated.pts_reb_ast.eq(simulated.pts + simulated.reb + simulated.ast).all()
    assert simulated.double_double.eq(simulated.reb.ge(10)).all()
    assert forecast.correlations().loc["pts", "reb"] == pytest.approx(1)
    assert math.isnan(forecast.correlations().loc["tov", "pts"])
    marginal = forecast.threshold("pts", 20, ">=")["probability"]
    joint = forecast.joint([("pts", ">=", 20), ("reb", ">=", 5)])
    assert joint == pytest.approx(marginal)
    assert joint > marginal**2
    with pytest.raises(ValueError):
        forecast.simulate(100_001)
    with pytest.raises(ValueError):
        forecast.joint([("pts", ">=", 20)])


def test_gate_on_prior_known_dates_and_embargo_nocturnal_results():
    records = [
        *[box(1, day) for day in range(6)],
        box(1, 6, high=True, observed_at="2026-01-08T15:00Z"),
        box(1, 7, high=True),
        box(1, 8, high=True, observed_at="2026-01-10T08:00"),  # Ambiguous provenance is not allowed.
        box(1, 9, high=True, played=False),
        box(1, 10, pts=100),  # Invalid shooting line.
        box(1, 30, high=True),
    ]
    model = OutcomeDistribution.fit(pd.DataFrame(records), cutoff="2026-03-01T18:00Z")
    early = model.forecast(1, cutoff="2026-01-08T10:00Z")
    assert early.own_games == 6  # Before the corrected high game publishes.
    before_morning = model.forecast(1, cutoff="2026-01-09T10:00Z")
    assert before_morning.own_games == 7  # The date-only January 8 game is still embargoed.
    after_morning = model.forecast(1, cutoff="2026-01-09T11:00Z")
    assert after_morning.own_games == 8
    later = model.forecast(1, cutoff="2026-01-20T18:00Z")
    assert later.own_games == 8
    with pytest.raises(ValueError, match="knowledge boundary"):
        model.forecast(1, cutoff="2026-03-02T10:00Z")


def test_sparse_players_borrow_prior_donors_but_guard_unknown_players():
    support = pd.DataFrame([box(1, i) for i in range(5)] + [
        box(2, i, high=i % 2 == 0) for i in range(15)
    ])
    model = OutcomeDistribution.fit(support, cutoff="2026-03-01T18:00Z")
    forecast = model.forecast(1)
    assert forecast.quality["own_games"] == 5
    assert forecast.quality["pooled_games"] == 15
    assert forecast.quality["conditional_on_participation"] is True
    with pytest.raises(ValueError, match="Insufficient verified history"):
        model.forecast(3)


def test_source_view_chooses_latest_eligible_revision_as_a_complete_game():
    tables = {
        "players": pd.DataFrame([box(1, 1, revision="seed"), box(2, 1, revision="seed"),
                                 box(1, 1, high=True, revision="revision2")]),
        "box_versions": pd.DataFrame([
            dict(game_id="0001", revision="seed", retrieved_at="2026-03-01T02:00Z"),
            dict(game_id="0001", revision="revision2", retrieved_at="2026-01-06T02:00Z"),
        ]),
    }

    class View:
        def read(self, name):
            return tables[name]

    old = history_from_view(View(), "2026-01-05T02:00Z")
    new = history_from_view(View(), "2026-01-07T02:00Z")
    assert old.pts.tolist() == [4, 4]
    assert new.pts.tolist() == [22]


def test_walk_forward_benchmark_reports_coverage_thresholds_and_baselines():
    result = benchmark_joint(history(), start="2026-01-20", end="2026-01-31", cutoff="2026-03-01T18:00Z")
    assert result["forecasted"] == result["sampled"] == 24
    assert result["coverage"] == 1
    methods = result["joint"]["pts20_reb5"]
    for name in ("conditioned", "historical_joint", "independence_reference"):
        assert methods[name]["n"] == 24
        assert sum(item["n"] for item in methods[name]["calibration"]) == 24
        assert 0 <= methods[name]["brier"] <= 1
    assert methods["conditioned"]["brier"] < methods["independence_reference"]["brier"]
    difference = result["joint_brier_differences"]["pts20_reb5"]["independence_reference"]
    assert difference["low"] <= difference["estimate"] <= difference["high"]
    assert difference["clusters"] == 12
    assert result["thresholds"]["pts>19.5"]["n"] == 24
    assert result["projections"]["minutes"]["interval_coverage"] > .5
