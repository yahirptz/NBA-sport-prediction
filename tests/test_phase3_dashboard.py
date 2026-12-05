"""Exercise learning and player dashboard screens without external requests."""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.phase1.storage import ParquetStore
from src.phase2.ledger import Ledger
from src.phase3.dashboard import SECTIONS


def _app(root):
    return AppTest.from_string(
        "from src.phase2.config import ServiceSettings\n"
        "from src.phase3.dashboard import render_phase3\n"
        f"render_phase3(ServiceSettings.load(root={str(root)!r}))"
    ).run()


def test_phase3_sections_render_with_empty_store(tmp_path):
    app = _app(tmp_path)
    for section in SECTIONS:
        app.get("button_group")[0].set_value(section).run()
        assert not app.exception, section
        assert app.subheader[0].value == section


def test_preexisting_app_keeps_all_phase2_tabs():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py")
    app.query_params["view"] = "research"
    app.run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Overview", "Upcoming Games", "Player Prediction", "Model Comparison",
                                              "External Validation", "Reliability and Limitations", "Data Status",
                                              "Autonomous Engine", "Phase 3", "Phase 4"]


def test_saved_projection_and_coherent_simulation_render(tmp_path, monkeypatch):
    now = datetime(2026, 12, 3, 23, tzinfo=timezone.utc)
    monkeypatch.setattr("src.phase3.dashboard.utc_now", lambda: now)
    game = {"game_id": "0022600500", "season": "2026-27", "game_date": "2026-12-03",
            "tipoff_at": (now + timedelta(hours=2)).isoformat(), "status": "scheduled",
            "home_team": "ATL", "away_team": "BOS", "home_team_id": 1610612737, "away_team_id": 1610612738}
    appearances = []
    for offset in range(1, 13):
        day = (now - timedelta(days=offset)).date().isoformat()
        high = offset % 2 == 1
        appearances.append({"game_id": f"prior-{offset}", "game_date": day, "player_id": 111,
                            "player_name": "Saved Player", "season": "2026-27", "played": True,
                            "minutes": 34 if high else 19, "pts": 23 if high else 4,
                            "reb": 7 if high else 1, "ast": 4 if high else 1, "fg3m": 3 if high else 0,
                            "stl": 1, "blk": 1, "tov": 2, "fgm": 10 if high else 2, "fga": 16 if high else 4,
                            "fg3a": 5 if high else 0, "ftm": 0, "fta": 0, "opponent": "BOS", "home": high})
    ParquetStore(tmp_path).append({"games": pd.DataFrame([game]), "players": pd.DataFrame(appearances)})
    forecast = {"target": "pts", "threshold": 20, "model_name": "boosting", "model_version": "fixture-classifier",
                "feature_schema": "academic-1", "feature_columns": ["sample"], "features": {"sample": 1},
                "probability": .72, "predicted_class": 1, "classification_cutoff": .5}
    estimates = {"regression:minutes": [{"expected": 34.5, "median": 35.0, "lower": 28.0, "upper": 39.0,
                                        "role": "champion", "version": "fixture-minutes", "interval_level": .8}]}
    Ledger(tmp_path, now=lambda: now).save_snapshot(game, "initial", [
        {"player_id": 111, "player_name": "Saved Player", "team_id": 1610612737, "opponent_id": 1610612738,
         "availability": "uncertain", "eligibility": "eligible", "predictions": [forecast],
         "context_features": {"phase3_projections": estimates}},
        {"player_id": 112, "player_name": "Unavailable Player", "team_id": 1610612738, "opponent_id": 1610612737,
         "availability": "confirmed_unavailable", "eligibility": "excluded", "reason": "confirmed_unavailable"},
    ])
    app = _app(tmp_path)
    assert not app.exception
    assert any("Point estimate" in item.value and 34.5 in item.value["Point estimate"].tolist()
               and "mean" in item.value["Estimate type"].tolist() for item in app.dataframe)
    assert any("Model version" in item.value and "fixture-minutes" in item.value["Model version"].tolist()
               for item in app.dataframe)
    app.selectbox(key="phase3_forecast_player").set_value(112).run()
    assert not app.exception
    assert any("Forecast unavailable" in item.value for item in app.info)
    assert not any(metric.label == "Over" for metric in app.metric)
    app.get("button_group")[0].set_value("Experimental Simulation").run()
    assert not app.exception
    assert any(metric.label == "Conditioned joint probability" for metric in app.metric)
    assert any(metric.label == "Observed prior joint hit rate" for metric in app.metric)


def test_training_control_uses_the_explicit_local_worker(tmp_path, monkeypatch):
    spawned = []
    monkeypatch.setattr("src.phase3.dashboard._launch_training", lambda root, destination: spawned.append((root, destination)))
    app = _app(tmp_path)
    app.get("button_group")[0].set_value("Training Controls").run()
    assert not app.exception and not spawned
    app.button(key="phase3_train").click().run()
    assert not app.exception
    assert spawned == [(tmp_path, tmp_path / "phase3")]
