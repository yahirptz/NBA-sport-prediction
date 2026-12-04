"""Smoke-test the dashboard without starting an external collector."""
from datetime import datetime, timedelta, timezone
import json

from streamlit.testing.v1 import AppTest

from src.phase2.dashboard import SECTIONS


def test_engine_dashboard_sections_render_on_an_empty_store(tmp_path):
    code = (
        "from src.phase2.config import ServiceSettings\n"
        "from src.phase2.dashboard import render_engine\n"
        f"render_engine(ServiceSettings.load(root={str(tmp_path)!r}))"
    )
    for section in SECTIONS:
        app = AppTest.from_string(code).run()
        assert not app.exception
        picker = app.get("button_group")[0]
        picker.set_value(section).run()
        assert not app.exception, section


def test_engine_usage_displays_local_report_without_network(tmp_path):
    code = (
        "from src.phase2.config import ServiceSettings\n"
        "from src.phase2.dashboard import render_engine\n"
        f"render_engine(ServiceSettings.load(root={str(tmp_path)!r}))"
    )
    (tmp_path / "automation.json").write_text(json.dumps({"pending_jobs": [{
        "game_id": "0022600500", "stage": "initial",
        "due_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
    }]}))
    app = AppTest.from_string(code).run()
    app.get("button_group")[0].set_value("API Usage").run()
    assert not app.exception
    assert {tile.label: tile.value for tile in app.metric}["Requests today"] == "0"
    assert any("Game" in table.value and "0022600500" in table.value["Game"].tolist() for table in app.dataframe)


def test_dashboard_displays_saved_forecast_and_excluded_player(tmp_path, monkeypatch):
    import pandas as pd
    from src.phase1.storage import ParquetStore
    from src.phase2.ledger import Ledger

    now = datetime(2026, 12, 3, 23, tzinfo=timezone.utc)
    monkeypatch.setattr("src.phase2.dashboard.utc_now", lambda: now)
    team, opponent = 1610612737, 1610612738
    game = {"game_id": "0022600500", "season": "2026-27", "game_date": "2026-12-03",
            "tipoff_at": (now + timedelta(hours=2)).isoformat(), "status": "scheduled",
            "home_team": "ATL", "away_team": "BOS", "home_team_id": team, "away_team_id": opponent}
    ParquetStore(tmp_path).append({"games": pd.DataFrame([game])})
    Ledger(tmp_path, now=lambda: now).save_snapshot(game, "initial", [
        dict(player_id=111, player_name="Saved Player", team_id=team, opponent_id=opponent,
             availability="uncertain", eligibility="eligible", predictions=[dict(
                 target="pts", threshold=20, model_name="boosting", model_version="fixture",
                 feature_schema="academic-1", feature_columns=["sample"], features={"sample": 1},
                 probability=.72, predicted_class=1, classification_cutoff=.5)]),
        dict(player_id=112, player_name="Unavailable Player", team_id=opponent, opponent_id=team,
             availability="confirmed_unavailable", eligibility="excluded", reason="confirmed_unavailable"),
    ])
    code = ("from src.phase2.config import ServiceSettings\nfrom src.phase2.dashboard import render_engine\n"
            f"render_engine(ServiceSettings.load(root={str(tmp_path)!r}))")
    app = AppTest.from_string(code).run()
    assert not app.exception
    assert any("Probability" in item.value and .72 in item.value["Probability"].tolist() for item in app.dataframe)
    assert any("Player" in item.value and "Unavailable Player" in item.value["Player"].tolist() for item in app.dataframe)
