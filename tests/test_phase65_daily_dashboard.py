"""Verify the local daily forecasts, research and performance routes."""

from streamlit.testing.v1 import AppTest


NOW = "2026-12-27T18:00:00Z"
DAY = "2026-12-27"
GAME = {"game_id": "0022600446", "status": "scheduled", "tipoff_at": "2026-12-27T20:30:00Z",
        "away_team": "BOS", "home_team": "NYK"}
LEG = {"game_id": GAME["game_id"], "team_id": 1610612738, "team": "BOS", "player_id": 1628369,
       "player_name": "Jayson Tatum", "market_type": "player_prop", "period": "q1", "stat": "pts",
       "operator": ">", "threshold": 4.5, "tipoff_at": GAME["tipoff_at"]}


def _app(root, *, tab=None, focus=None):
    app = AppTest.from_string(f"""
from src.court.app import render_app
from src.phase2.config import ServiceSettings
render_app(ServiceSettings.load(root={str(root)!r}), now={NOW!r})
""", default_timeout=30)
    app.query_params.update({"view": "daily-predictions", "day": DAY})
    if tab:
        app.query_params["tab"] = tab
    if focus:
        app.query_params["focus"] = focus
    return app.run()


def _publication():
    return {"id": "frozen", "legs": [LEG], "analyst": "Statistical engine", "status": "pending", "probability": .64,
            "published_at": NOW, "cutoff_at": NOW, "lock_at": GAME["tipoff_at"], "model_version": "fixture",
            "research": {"method": "Local phase history", "conditions": [{"evidence": {"baseline": {"hits": 2, "n": 3, "rate": 2 / 3},
                "logs": [{"game_date": "2026-12-25", "game_id": "0022600440", "value": 6, "outcome": "hit", "source": "Fixture"}],
                "transitions": [{"label": "Following one under", "hits": 1, "n": 1, "rate": 1., "logs": []}]},
                "supports": ["Recorded sample supports the threshold"], "risks": ["The player had an earlier short rotation"]}]}}


def test_forecast_cards_and_research_filter(tmp_path, monkeypatch):
    published = _publication()
    launches = []
    monkeypatch.setattr("src.phase65.slate.scan", lambda *args, **kwargs: {"games": [GAME], "candidates": [published]})
    monkeypatch.setattr("src.phase65.slate.start_research", lambda *args, **kwargs: launches.append(args[1]))
    monkeypatch.setattr("src.phase65.archive.DailyArchive.history", lambda *args, **kwargs: [published])
    app = _app(tmp_path, focus="frozen")
    assert not app.exception
    markup = " ".join(card.proto.body for card in app.get("html"))
    assert markup.count("cp-daily-card\"") == 1
    assert "Jayson Tatum" in markup
    assert "OVER 4.5 Points" in markup and "64.0%" in markup
    assert "Price unavailable" in markup
    assert "Recorded sample supports the threshold" in markup
    assert "short rotation" in markup
    expected = next(button for button in app.button if button.label == "Run Daily Research")
    assert not expected.disabled
    assert not launches
    expected.click().run()
    assert not app.exception and [str(day) for day in launches] == [DAY]
    app.selectbox(key="cp_daily_price").set_value("Verified +100 to +200").run()
    assert not app.exception
    assert any("No forecasts match these filters" in card.proto.body for card in app.get("html"))


def test_history_and_performance_calendar(tmp_path, monkeypatch):
    publication = _publication() | {"status": "lost", "slate_date": DAY,
                                    "settlement": {"legs": [{"status": "lost", "actual_value": 3}]}}
    monkeypatch.setattr("src.phase65.archive.DailyArchive.history", lambda *args, **kwargs: [publication])
    history = _app(tmp_path, tab="history")
    assert not history.exception
    markup = " ".join(card.proto.body for card in history.get("html"))
    assert "Actual 3" in markup and "Lost" in markup
    performance = _app(tmp_path, tab="performance")
    assert not performance.exception
    markup = " ".join(card.proto.body for card in performance.get("html"))
    assert "Flat-stake paper units" in markup and "Research results by date" in markup
    assert 'aria-label="2026-12-27, 0–1"' in markup
    assert any(heading.value == "Probability calibration" for heading in performance.subheader)
