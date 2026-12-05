"""Verify primary navigation and mode changes through the local Streamlit app."""
from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest

from src.court.app import PAGES
from src.phase2.config import ServiceSettings, current_api_mode


def _app(root):
    return AppTest.from_string(
        "from src.court.app import render_app\n"
        "from src.phase2.config import ServiceSettings\n"
        f"render_app(ServiceSettings.load(root={str(root)!r}), now='2026-12-04T22:00:00Z')\n",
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
