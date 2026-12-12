from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.phase2.prediction import FEATURE_SCHEMA
from src.phase3.distribution import JointForecast
from src.phase4.analysis import AnalysisStore
from src.phase4.config import RecommendationPolicy
from src.phase4.recommendations import (RecommendationEvidence, _frozen_evidence, assess_player, policy_record,
                                         select_recommendations, snapshot_recommendations)
from src.phase4.simulation import simulate_phase4

CUTOFF = pd.Timestamp("2026-12-04T21:00:00Z")
GAME = {"game_id": "0022600101", "tipoff_at": "2026-12-05T00:00:00+00:00"}
PLAYER = {"player_id": 100, "player_name": "Fixture player", "team": "ATL", "team_id": 1, "opponent": "BOS",
          "opponent_id": 2, "availability": "confirmed_available", "state": "analyzed"}
FORECASTS = [
    {"target": "pts", "operator": ">=", "threshold": 20, "model_version": "pts-champion", "probability": .73, "kind": "model"},
    {"target": "reb", "operator": ">=", "threshold": 5, "model_version": "reb-shadow", "probability": .99, "kind": "shadow"},
    {"target": "unknown-statistic", "operator": ">=", "threshold": 5, "model_version": "bad", "probability": .97, "kind": "model"},
]
FRESHNESS = {"phase3_models": [{"version": "pts-champion", "role": "champion", "target_key": "classification:pts:20"}]}


def _forecast():
    frame = pd.DataFrame({"day": pd.date_range("2026-11-01", periods=20),
                          "minutes": [30., 32., 34., 31., 33.] * 4,
                          "pts": [19, 20, 21, 28, 24] * 4, "reb": [4, 5, 7, 6, 8] * 4,
                          "ast": [2, 5, 4, 6, 5] * 4})
    return JointForecast(frame, np.full(len(frame), 1 / len(frame)), CUTOFF.isoformat(), 100, len(frame), 0)


def _assess(player=PLAYER, *, policy=None, predictions=None, freshness=FRESHNESS, recent=None):
    source = {"predictions": FORECASTS if predictions is None else predictions,
              "context_features": {"opponent_points_allowed_10": 113.5, "phase3_projections": {
                  "regression:pts": [{"role": "champion", "expected": 23.1, "version": "pts-estimate"}],
                  "regression:ast": [{"role": "shadow", "expected": 4.9, "version": "ast-estimate"}],
              }}}
    return assess_player(player, source, _forecast(), GAME, CUTOFF, freshness, policy or RecommendationPolicy(),
                         {"pts": [19.5], "ast": [3.5], "unsupported": [4.5]}, recent=recent)


def test_discovery_preserves_validation_tiers_and_observed_support():
    rows = _assess()
    eligible = [row for row in rows if row["eligible"]]
    assert [row["validation_status"] for row in eligible] == ["champion", "shadow", "empirical_research"]
    champion, shadow, empirical = eligible
    assert champion["ranking_score"] < shadow["ranking_score"] or champion["probability"] < shadow["probability"]
    assert [row["model_version"] for row in select_recommendations([{"individual_predictions": rows}], RecommendationPolicy())] == [
        "pts-champion", "reb-shadow", empirical["model_version"]]
    assert champion["projection"]["expected"] == 23.1 and empirical["projection"] is None
    assert champion["recent_hits"] == 8 and champion["recent_sample_size"] == 10
    assert champion["historical_hits"] == 16 and champion["sample_size"] == 20
    assert next(row for row in champion["recent_values"] if row["value"] == 20)["hit"]
    assert any("113.5" in reason for reason in champion["reasons"])
    assert champion["uncertainty_interval"][0] < .8 < champion["uncertainty_interval"][1]
    assert champion["probability"] == .73 and champion["historical_hit_rate"] == .8


def test_exclusions_and_no_forced_candidates():
    policy = RecommendationPolicy()
    assert not _assess(PLAYER | {"availability": "confirmed_unavailable"})
    uncertain = _assess(PLAYER | {"availability": "questionable", "data_warnings": ["stale_roster"]})
    assert all(not row["eligible"] and {"participation_uncertain", "stale_roster"} <= set(row["selection_reasons"])
               for row in uncertain)
    missing = _assess(PLAYER | {"availability": "missing"}, policy=replace(policy, require_availability_evidence=True))
    assert all("insufficient_availability_evidence" in row["selection_reasons"] for row in missing)
    unsupported = replace(policy, empirical_research=False, include_shadows=False)
    assert _assess(policy=unsupported, predictions=FORECASTS[1:]) == []
    assert not select_recommendations([{"individual_predictions": uncertain}], policy)


def test_recent_calibration_and_role_uncertainty_are_auditable():
    key = ("pts-champion", "pts", ">=", 20)
    rows = _assess(recent={key: {"source": "genuine_prospective", "n": 250, "ece": .25}})
    assert not rows[0]["eligible"] and "poor_model_calibration" in rows[0]["selection_reasons"]
    rows = _assess(freshness={})
    unverified = next(row for row in rows if row["model_version"] == "pts-champion")
    assert unverified["validation_status"] == "unverified"
    assert policy_record(RecommendationPolicy()) != policy_record(RecommendationPolicy(min_history=20))


def test_historical_holdout_matches_artifact_and_cutoff(tmp_path):
    version = next(version for stat, version in _frozen_evidence() if stat == "pts")
    evidence = RecommendationEvidence(tmp_path, "production", RecommendationPolicy())
    prediction = FORECASTS[0] | {"model_version": version, "feature_schema": FEATURE_SCHEMA}
    assert evidence.historical(prediction, CUTOFF)["n"] == 26648
    assert evidence.historical(prediction, pd.Timestamp("2026-01-01T23:59:00Z")) == {}
    assert evidence.historical(prediction | {"threshold": 25}, CUTOFF) == {}


def test_recent_evidence_uses_latest_result_known_at_cutoff(tmp_path):
    base = FORECASTS[0] | {"snapshot_id": 1, "prediction_id": 1, "game_date": "2026-12-02",
                           "evaluated_at": "2026-12-03T03:00:00Z", "outcome": 1, "evaluation_status": "evaluated"}
    correction = base | {"outcome": 0, "evaluated_at": "2026-12-05T02:00:00Z"}

    class FixtureLedger:
        def evaluation_revisions(self):
            return {"game": "revision"}

        def evaluations(self, **options):
            assert options["official_only"] and options["history"] and options["model_only"]
            return [base, base | {"prediction_id": 2}, correction]

    evidence = RecommendationEvidence(tmp_path, "production", RecommendationPolicy(min_calibration_sample=2))
    evidence.ledger = FixtureLedger()
    key = ("pts-champion", "pts", ">=", 20)
    assert evidence.recent(CUTOFF)[key]["n"] == 2
    assert evidence.recent(CUTOFF)[key]["observed_rate"] == 1.
    assert evidence.recent(pd.Timestamp("2026-12-05T03:00:00Z"))[key]["observed_rate"] == .5


def test_existing_snapshots_can_display_only_matching_local_inputs():
    donor = _forecast()
    record = {"snapshot_id": 1, "cutoff_at": CUTOFF.isoformat(), "game": GAME, "freshness": FRESHNESS,
              "players": [PLAYER | {"donors": {"data": donor.draws.to_numpy().tolist(), "columns": donor.draws.columns.tolist(),
                                             "weights": donor.weights.tolist(), "own_games": len(donor.draws), "pooled_games": 0}}]}
    saved = FORECASTS[0] | {"game_id": GAME["game_id"], "snapshot_id": 1, "player_id": PLAYER["player_id"]}
    policy = RecommendationPolicy(empirical_research=False)
    assert not snapshot_recommendations(record, policy, [saved | {"snapshot_id": 2}])
    rows = snapshot_recommendations(record, policy, [saved])
    assert rows[0]["retrospective_display"]
    assert snapshot_recommendations(record | {"recommendations": []}, policy, [saved]) == []


def test_autonomous_fixture_persists_eligible_individual_recommendations(tmp_path):
    result = simulate_phase4(tmp_path)
    record = AnalysisStore(result["simulation_directory"], environment="simulation").game(result["game_id"])
    rows = record["recommendations"]
    assert rows and record["recommendation_policy"]["version"].startswith("phase4.1")
    assert {player["team"] for player in record["players"] if player.get("individual_predictions")} == {"ATL", "BOS"}
    assert all(row["eligible"] and row["cutoff_at"] == record["cutoff_at"] for row in rows)
    assert not any(row["availability"] in {"confirmed_unavailable", "uncertain"} for row in rows)

    # Saved model and game evidence can be browsed with all HTTP transports blocked.
    script = f"""
from dataclasses import replace
from datetime import timedelta
import streamlit as st
from src.court.data import DashboardData
from src.court.discovery import render_predictions, render_combinations
from src.phase2.config import ServiceSettings
settings = replace(ServiceSettings.load(root={result['simulation_directory']!r}), environment='simulation')
data = DashboardData(settings, now='2026-12-04T00:26:00Z')
pregame = data.analyses.game({result['game_id']!r})['game']
data.slate = lambda: [pregame]
page = st.selectbox('Test page', ['Predictions', 'Combinations', 'In progress'])
if page == 'Predictions':
    render_predictions(data)
elif page == 'In progress':
    data.now = data.now + timedelta(hours=8)
    data.slate = lambda: [pregame | {{'status': 'in_progress'}}]
    render_predictions(data, game_id=pregame['game_id'])
else:
    render_combinations(data, game_id={result['game_id']!r}, player_id={rows[0]['player_id']!r}, legs='pts:>=:20|reb:>=:5')
"""
    with (patch("requests.sessions.Session.send", side_effect=AssertionError("Dashboard interactions must stay local")) as send,
          patch.object(JointForecast, "simulate", autospec=True, side_effect=JointForecast.simulate) as simulation):
        app = AppTest.from_string(script, default_timeout=15).run()
        assert not app.exception
        assert any(heading.value == "Player Predictions" for heading in app.subheader)
        assert any(row["player_name"] in str(card.proto) for row in rows for card in app.get("html"))
        app.selectbox[0].set_value("In progress").run()
        assert not app.exception
        assert any("Games past tipoff" in item.value for item in app.caption)
        assert any(row["player_name"] in str(card.proto) for row in rows for card in app.get("html"))
        app.selectbox[0].set_value("Combinations").run()
        assert not app.exception
        assert any(heading.value == "Observed combination history" for heading in app.subheader)
        threshold = next(field for field in app.number_input if field.label == "Threshold for leg 1")
        threshold.set_value(19.5).run()
        assert not app.exception and not send.called and simulation.call_count == 1
