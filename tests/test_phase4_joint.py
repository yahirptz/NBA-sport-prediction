"""Phase 4 shared simulation, combination logic and walk-forward evaluation."""
import pandas as pd
import pytest

from src.phase3.distribution import OutcomeDistribution
from src.phase4.benchmark import benchmark_joint
from src.phase4.joint import (
    PHASE3_METHOD, PHASE4_METHOD, SIMULATION_COUNTS, JointAnalysis, PropLeg,
    combination_issues, generate_combinations,
)

CUTOFF = "2026-03-01T18:00Z"


def _history(days=45):
    rows = []
    for day in range(days):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)
        for player in (1, 2):
            high = (day + player) % 2 == 0
            rows.append({
                "game_id": f"g{day}", "game_date": date, "player_id": player,
                "played": True, "minutes": 31.5 if high else 15., "pts": 22 if high else 4,
                "reb": 10 if high else 2, "ast": 8 if high else 1,
                "stl": int(high), "blk": int(high), "tov": 3 if high else 1,
                "fga": 14 if high else 6, "fgm": 8 if high else 2,
                "fg3a": 5 if high else 2, "fg3m": 4 if high else 0,
                "ftm": 2 if high else 0, "fta": 3 if high else 0,
                "home": day % 2 == 0, "opponent_id": 100,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def forecast():
    return OutcomeDistribution.fit(_history(), cutoff=CUTOFF).forecast(1)


def test_simulation_counts_coherence_and_determinism(forecast):
    for count in SIMULATION_COUNTS:
        analysis = JointAnalysis(forecast, simulations=count, seed=7)
        sample = analysis.sample
        assert len(sample) == count
        assert sample.pts_reb_ast.eq(sample.pts + sample.reb + sample.ast).all()
        assert sample.pts.eq(2 * sample.fgm + sample.fg3m + sample.ftm).all()
        assert sample.fg3m.le(sample.fgm).all() and sample.fgm.le(sample.fga).all()
        assert sample.ftm.le(sample.fta).all()
        assert sample.fg3m.le(sample.fg3a).all() and sample.fg3a.le(sample.fga).all()
        pd.testing.assert_frame_equal(sample, JointAnalysis(forecast, simulations=count, seed=7).sample)
    with pytest.raises(ValueError, match="simulation count"):
        JointAnalysis(forecast, simulations=100)
    with pytest.raises(ValueError, match="Seed"):
        JointAnalysis(forecast, seed=-1)


def test_joint_and_marginals_use_one_shared_draw(forecast):
    analysis = JointAnalysis(forecast, game_id="game-17")
    start_sample = analysis.sample
    result = analysis.evaluate([{"stat": "pts", "operator": "gte", "threshold": 20}, ("reb", ">=", 5)])
    assert analysis.sample is start_sample
    assert result["player_id"] == 1 and result["game_id"] == "game-17"
    assert result["simulations"] == 10_000
    assert result["status"] == "shadow"
    assert result["probability"] > result["independence"]
    assert result["probability"] == result["leg_details"][0]["probability"] == result["leg_details"][1]["probability"]
    assert result["phase3_joint"] == pytest.approx(forecast.joint([("pts", ">=", 20), ("reb", ">=", 5)]))
    assert result["mc_interval"][0] <= result["probability"] <= result["mc_interval"][1]
    assert result["donor_interval"][0] <= result["model_probability"] <= result["donor_interval"][1]
    assert result["effective_n"] <= forecast.own_games
    reference = JointAnalysis(forecast, method=PHASE3_METHOD).evaluate(result["legs"])
    assert reference["status"] == "reference"
    assert reference["model_probability"] == pytest.approx(result["phase3_joint"])


def test_push_settlement_partitions_strict_and_inclusive_events(forecast):
    analysis = JointAnalysis(forecast)
    threshold = analysis.threshold("pts", 22, ">")
    assert threshold["over"] + threshold["under"] + threshold["push"] == pytest.approx(1)
    assert threshold["push_probability"] > 0
    assert analysis.threshold("pts", 22, ">=")["push_probability"] == 0
    assert analysis.threshold("pts", 22.5, ">")["push_probability"] == 0
    assert analysis.threshold("pts", 19.5, ">")["probability"] >= analysis.threshold("pts", 25, ">")["probability"]
    reduced = analysis.evaluate([("pts", "over", 22), ("reb", "at_least", 5)])
    all_void = analysis.evaluate([("pts", "over", 22), ("reb", "over", 10)])
    losing_push = analysis.evaluate([("pts", "over", 22), ("reb", "<", 9.5)])
    assert reduced["settlement"]["reduced"] > 0
    assert reduced["settlement"]["win"] == 0
    assert all_void["settlement"]["all_void"] > 0
    assert all_void["settlement"]["reduced"] == 0
    for result in (reduced, all_void):
        assert sum(result["settlement"].values()) == pytest.approx(1)
        assert result["push_probability"] == pytest.approx(1 - result["settlement"]["lose"])
    assert losing_push["settlement_any_push"] > 0 and losing_push["push_probability"] == 0
    assert losing_push["settlement"]["lose"] == 1


def test_reject_contradictions_and_redundancy_keep_meaningful_overlap():
    assert combination_issues([("pts", ">", 25.5), ("pts", "<", 20.5)]) == ("Contradictory statistical conditions",)
    assert combination_issues([("pts", ">=", 20), ("pts", ">=", 25)]) == ("Redundant statistical conditions",)
    assert combination_issues([("pts", ">", 24.5), ("pts", ">=", 25)]) == ("Redundant statistical conditions",)
    assert combination_issues([("pts", ">=", 20), ("reb", ">=", 7), ("pts_reb_ast", "<=", 26)])
    assert combination_issues([("pts", ">=", 20), ("reb", ">=", 7), ("pts_reb_ast", ">=", 27)])
    assert not combination_issues([("pts", ">=", 20), ("reb", ">=", 7), ("pts_reb_ast", ">=", 35)])
    assert combination_issues([("fg3m", ">=", 5), ("pts", "<=", 12)]) == ("Contradictory statistical conditions",)
    assert combination_issues([("pts", ">=", 15), ("fg3m", ">=", 5)]) == ("Redundant statistical conditions",)
    assert not combination_issues([("minutes", ">=", 35.5), ("minutes", "<=", 35.5)])
    assert combination_issues([("minutes", ">=", 35.5), ("minutes", "<", 35.5)])
    with pytest.raises(ValueError, match="Unsupported statistic"):
        PropLeg("bench_points", ">", 5)
    with pytest.raises(ValueError, match="finite"):
        PropLeg("pts", ">", float("nan"))


def test_reject_legs_from_any_other_game_or_player(forecast):
    analysis = JointAnalysis(forecast, game_id="only-game")
    points = PropLeg("pts", ">=", 20).to_dict() | {"player_id": 1, "game_id": "only-game"}
    rebounds = PropLeg("reb", ">=", 5).to_dict() | {"player_id": 1, "game_id": "only-game"}
    assert analysis.evaluate([points, rebounds])["probability"] > 0
    with pytest.raises(ValueError, match="same game and player"):
        analysis.evaluate([points | {"player_id": 8}, rebounds | {"player_id": 8}])
    with pytest.raises(ValueError, match="same game and player"):
        analysis.generate([points, rebounds | {"game_id": "other-game"}])
    with pytest.raises(ValueError, match="same game and player"):
        generate_combinations([points, rebounds | {"player_id": 8}])


def test_generation_filters_and_respects_length_and_quality_limits(forecast):
    analysis = JointAnalysis(forecast)
    legs = [("pts", ">=", 20), ("pts", ">", 21.5), ("reb", ">=", 5), ("ast", ">=", 3),
            ("fg3m", ">=", 2), ("pts_reb_ast", ">", 35.5)]
    groups = generate_combinations(legs, leg_counts=(2, 3, 4))
    assert {len(group) for group in groups} == {2, 3, 4}
    assert all(not combination_issues(group) for group in groups)
    outputs = analysis.generate(iter(legs), leg_counts=(2, 3, 4), max_combinations=3)
    assert [len(out["legs"]) for out in outputs] == [2, 3, 4]
    assert analysis.generate(legs, min_own_games=60) == []
    assert analysis.generate(legs, max_donor_interval_width=.005) == []
    overlap = analysis.evaluate([("pts_reb_ast", ">", 35.5), ("pts", ">=", 20)])
    assert overlap["overlapping_statistics"] is True


def test_minutes_observed_support_and_calibrated_bounds(forecast):
    analysis = JointAnalysis(forecast)
    summary = analysis.minutes()
    assert 0 <= summary["lower"] <= summary["base_lower"] <= summary["median"]
    assert summary["median"] <= summary["base_upper"] <= summary["upper"]
    assert summary["calibration_n"] >= 15
    assert summary["validation_status"] == "shadow"
    assert analysis.player_summary()["conditional_on_participation"]
    assert analysis.correlations().loc["minutes", "pts"] == pytest.approx(1)
    sparse = OutcomeDistribution.fit(_history(10), cutoff=CUTOFF).forecast(1)
    assert JointAnalysis(sparse).minutes()["method"] == "empirical_donors"


def test_walk_forward_supports_all_requested_methods_and_leg_counts():
    result = benchmark_joint(_history(), start="2026-01-20", end="2026-02-10", cutoff=CUTOFF,
                             max_queries=14, simulations=5_000)
    assert result["forecasted"] == result["sampled"] == 14
    assert result["unique_players"] == 2
    assert result["coverage"] == 1
    for group in result["by_leg_count"].values():
        for method in (PHASE3_METHOD, "historical_joint", "independence", PHASE4_METHOD, "phase4_simulated"):
            details = group[method]
            assert details["n"] > 0 and 0 <= details["brier"] <= 1
            assert sum(bin_["n"] for bin_ in details["calibration"]) == details["n"]
    assert result["selected"]["n"] > 0
    assert result["joint_brier_differences"]["all"][PHASE3_METHOD]["clusters"] >= 5
    assert result["context_comparison"]["recent_minutes_only"]["n"] == result["all"][PHASE4_METHOD]["n"]
    assert result["convergence"]["50000"]["evaluated_combinations"] == 14 * 4
