"""Verify Phase 4 pages against isolated recorded player data."""
from datetime import datetime, timedelta, timezone

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.phase1.storage import ParquetStore
from src.phase3.distribution import OutcomeDistribution
from src.phase4.analysis import PropEngine
from src.phase4.config import PropSettings
from src.phase4.dashboard import SECTIONS
from test_phase4_joint import _history

NOW = datetime(2026, 3, 1, 18, tzinfo=timezone.utc)


def _app(root):
    return AppTest.from_string(
        "from src.phase2.config import ServiceSettings\n"
        "from src.phase4.dashboard import render_phase4\n"
        f"render_phase4(ServiceSettings.load(root={str(root)!r}))"
    ).run()


def _section(app, subtitle):
    app.selectbox(key="p4_section").set_value(subtitle).run()
    assert not app.exception, subtitle
    assert app.subheader[0].value == subtitle


def test_empty_phase4_views_render_without_external_data(tmp_path, monkeypatch):
    monkeypatch.setattr("src.phase4.dashboard.utc_now", lambda: NOW)
    app = _app(tmp_path)
    for section in SECTIONS:
        _section(app, section)


def test_saved_players_analyzer_distribution_and_profile(tmp_path, monkeypatch):
    monkeypatch.setattr("src.phase4.dashboard.utc_now", lambda: NOW)
    tipoff = (NOW + timedelta(hours=2)).isoformat()
    game = {"game_id": "dash-game", "tipoff_at": tipoff, "season": "2025-26", "status": "scheduled",
            "home_team": "BOS", "away_team": "NYK"}
    history = _history().assign(revision="seed", player_name=lambda frame: frame.player_id.map(
        {1: "Known Player", 2: "Prior Opponent"}), opponent="NYK")
    view = ParquetStore(tmp_path)
    view.append({"players": history, "games": pd.DataFrame([game]),
                 "box_versions": pd.DataFrame({"game_id": history.game_id.unique(), "revision": "seed",
                                               "retrieved_at": NOW.isoformat()})})
    engine = PropEngine(tmp_path, PropSettings(), now=lambda: NOW)
    predictor = OutcomeDistribution.fit(history, cutoff=NOW)
    player = {"player_id": 1, "player_name": "Known Player", "team": "BOS", "opponent": "NYK",
              "home": True, "team_id": 100, "opponent_id": 200, "availability": "confirmed_available",
              "eligibility": "eligible", "context_features": {"phase3_projections": {"regression:minutes": [
                  {"expected": 28.5, "median": 29., "lower": 19., "upper": 35., "role": "champion",
                   "version": "minutes-test"},
              ]}}}
    out = player | {"player_id": 2, "player_name": "Unavailable Player", "availability": "confirmed_unavailable",
                    "eligibility": "excluded", "reason": "confirmed_unavailable"}
    known = engine._player(game, player, predictor, [], pd.Timestamp(NOW), "phase4_regularized_joint", {})
    unavailable = engine._player(game, out, predictor, [], pd.Timestamp(NOW), "phase4_regularized_joint", {})
    engine.analyses.save({"snapshot_id": 1, "game": game, "stage": "initial", "cutoff_at": NOW.isoformat(),
                          "players": [known, unavailable], "simulations": 10_000,
                          "method": "phase4_regularized_joint"})
    app = _app(tmp_path)
    assert not app.exception
    roster = next(item.value for item in app.dataframe if "Minutes estimate" in item.value)
    assert roster["Minutes estimate"].tolist()[0] == 28.5
    unavailable = roster.loc[roster.Player.eq("Unavailable Player")].iloc[0]
    assert unavailable["Status"] == "Excluded" and pd.isna(unavailable["Expected points"])
    _section(app, "Combination Analyzer")
    assert len([metric for metric in app.metric if metric.label == "Joint probability"]) == 1
    assert next(metric.value for metric in app.metric if metric.label == "Recorded combined market odds") == "Unavailable"
    app.selectbox(key="p4_combination_count").set_value(4).run()
    assert not app.exception
    assert len(app.number_input) == 4
    app.selectbox(key="p4_combination_1_stat").set_value("pts").run()
    assert any("Redundant statistical conditions" in warning.value for warning in app.warning)
    _section(app, "Probability Distributions")
    assert "Prediction interval" in [metric.label for metric in app.metric]
    _section(app, "Correlations")
    assert "Joint probability" in [metric.label for metric in app.metric]
    _section(app, "Player Profile")
    assert any("Date" in item.value for item in app.dataframe)
