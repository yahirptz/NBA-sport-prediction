"""Verify primary navigation and mode changes through the local Streamlit app."""
from pathlib import Path

import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

from src.court.app import PAGES
from src.phase1.storage import ParquetStore
from src.phase2.config import ServiceSettings, current_api_mode


def _app(root, *, now="2026-12-04T22:00:00Z"):
    return AppTest.from_string(
        "from src.court.app import render_app\n"
        "from src.phase2.config import ServiceSettings\n"
        f"render_app(ServiceSettings.load(root={str(root)!r}), now={now!r})\n",
        default_timeout=20,
    )


def test_primary_pages_and_api_mode_run_locally(tmp_path, monkeypatch):
    external = []

    def reject_http(_session, request, **_kwargs):
        external.append(request.url)
        raise AssertionError("Opening a dashboard page must not make a provider request")

    monkeypatch.setattr(requests.Session, "send", reject_http)
    app = _app(tmp_path).run()
    assert not app.exception
    assert app.title[0].value == "NBA Overview"
    navigation = app.radio(key="cp_navigation")
    assert navigation.options == list(PAGES.values())
    for page in PAGES:
        app.radio(key="cp_navigation").set_value(page).run()
        assert not app.exception, page
        assert app.query_params.get("view", "overview") == page
    app.selectbox(key="cp_api_mode_choice").set_value("balanced")
    next(button for button in app.button if button.label == "Save API mode").click().run()
    assert current_api_mode(ServiceSettings.load(root=tmp_path)) == "balanced"
    assert not external


def test_default_entry_point_opens_basketball_overview():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    assert not app.exception
    assert app.title[0].value == "NBA Overview"
    assert "Research archive" not in app.radio(key="cp_navigation").options


def test_cup_championship_appears_with_forecast_context(tmp_path, monkeypatch):
    game = {"game_id": "0062600001", "home_team": "BOS", "away_team": "SAN", "status": "scheduled",
            "tipoff_at": "2026-12-12T01:00:00Z", "venue_name": "Hinkle Fieldhouse", "game_type": "cup_final",
            "neutral_site": True}
    monkeypatch.setattr("src.court.data.cached_cup_finals", lambda root, season: [game])
    app = _app(tmp_path, now="2026-12-11T23:00:00Z").run()
    assert not app.exception
    markup = " ".join(card.proto.body for card in app.get("html"))
    assert "NBA Cup Championship" in markup
    assert '<span>Games today</span><strong class="">1</strong>' in markup
    assert "No games in today’s saved schedule" not in markup
    assert "Awaiting analysis" in markup

    app.query_params["view"] = "games"
    app.query_params["game"] = game["game_id"]
    app.run()
    assert not app.exception
    assert any("Hinkle Fieldhouse" in item.value for item in app.caption)
    assert any("models validated on regular-season games" in item.value for item in app.caption)
    assert any("nba.com/game/0062600001" in str(item.proto) for item in app.get("link_button"))

    ParquetStore(tmp_path).append({"games": pd.DataFrame([game | {"status": "final", "home_score": 103, "away_score": 112}])})
    app.run()
    assert not app.exception
    markup = " ".join(card.proto.body for card in app.get("html"))
    assert '<strong class="cp-score-team">112</strong>' in markup
    assert '<strong class="cp-score-team">103</strong>' in markup
