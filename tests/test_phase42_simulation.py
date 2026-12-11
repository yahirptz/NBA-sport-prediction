import requests

from src.phase42.simulation import simulate_phase42


def test_economy_worker_replays_two_games_end_to_end_with_isolated_evidence(tmp_path, monkeypatch):
    def unexpected_request(*args, **kwargs):
        raise AssertionError("The deterministic simulation made a live HTTP request")

    monkeypatch.setattr(requests.Session, "request", unexpected_request)
    report = simulate_phase42(tmp_path)
    assert report["api_mode"] == "economy"
    assert len(report["game_ids"]) == 2
    assert report["fixture_requests"].count("schedule") == 1
    assert report["fixture_requests"].count("scoreboard") == 2
    assert report["availability_refreshes"] >= 2
    assert "uncertain" in report["pregame_availability_states"]
    assert report["team_feature_count"] >= 10
    assert set(report["forecast_markets"]) == {"player_prop", "moneyline", "spread", "game_total", "team_total"}
    assert report["slate_individual_evaluated"] == report["individual_predictions"] > 0
    assert report["cross_player_shadow_combinations"] > 0
    assert report["mixed_shadow_combinations"] > 0
    assert report["partially_settled_after_first_game"] == report["cross_game_shadow_combinations"] > 0
    assert report["shadow"]["scored"] == report["frozen_shadow_combinations"] > 0
    assert report["original_probabilities_immutable"] and report["earliest_tipoff_lock_verified"]
    assert set(report["official_box_revisions"]) == set(report["game_ids"])
    completed = next(run for run in report["training_runs"] if run["status"] == "completed")
    assert completed["new_games"] == 2 and completed["new_appearances"] > 0 and completed["dataset_prepared"]
    assert completed["team_candidate_validation"] == "experimental"
    assert completed["comparisons"][0]["historical_rows"] > 0
    assert report["frozen_original_no_promotion"]
    assert report["qualified_paper_combinations"] == report["production_records"] == 0
