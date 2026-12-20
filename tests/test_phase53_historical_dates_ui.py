"""Tracker UI regressions for prior-day entry and calendar-only corrections."""
from datetime import date

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.phase1.storage import ParquetStore, timestamp
from src.phase53.store import BetStore


AFTER_MIDNIGHT = "2026-12-20T00:25:26-06:00"


def _tracker_app(root, **params):
    app = AppTest.from_string(f"""
from dataclasses import replace
from src.court.app import render_app
from src.phase2.config import ServiceSettings

render_app(replace(ServiceSettings.load(root={str(root)!r}), environment="simulation"), now={AFTER_MIDNIGHT!r})
""")
    app.query_params["view"] = "bet-tracker"
    for name, value in params.items():
        app.query_params[name] = value
    return app.run()


def _calendar_markup(app):
    return " ".join(element.proto.body for element in app.get("html"))


@pytest.mark.parametrize(("preset", "wager_day", "event_hint"), [
    ("Yesterday", 19, ""),
    ("Custom Date", 17, " on 2026-12-19"),
])
def test_prior_day_bet_entered_and_settled_after_midnight(tmp_path, preset, wager_day, event_hint):
    store = BetStore(tmp_path, environment="simulation", now=lambda: AFTER_MIDNIGHT)
    store.set_opening_balance("100")
    ParquetStore(tmp_path).append({"games": pd.DataFrame([
        {"game_id": "prior", "status": "final", "tipoff_at": "2026-12-20T02:30:00+00:00",
         "home_team_id": 1610612741, "home_team": "CHI", "away_team_id": 1610612738, "away_team": "BOS"},
        {"game_id": "current", "status": "scheduled", "tipoff_at": "2026-12-21T01:00:00+00:00",
         "home_team_id": 1610612741, "home_team": "CHI", "away_team_id": 1610612752, "away_team": "NYK"},
    ])})

    app = _tracker_app(tmp_path, tab="quick")
    mode = next(radio for radio in app.radio if radio.label == "Wager date")
    assert mode.options == ["Today", "Yesterday", "Custom Date"]
    mode.set_value(preset).run()
    if preset == "Custom Date":
        next(widget for widget in app.date_input if widget.label == "Custom wager date").set_value(date(2026, 12, wager_day))
    app.text_area(key="bt-add-text").set_value(f"FanDuel NBA: Chicago Bulls ML{event_hint} $20 @ +135")
    app.button(key="bt-add-review").click().run()
    next(button for button in app.button if button.label == "Save bet").click().run()
    assert not app.exception and not app.error

    wager, = store.wagers()
    identity = wager["id"]
    assert wager["wager_date"] == f"2026-12-{wager_day}"
    assert wager["legs"][0]["event_date"] == "2026-12-19"
    assert wager["legs"][0]["game_id"] == "prior"
    assert timestamp(wager["entered_at"]) == timestamp(AFTER_MIDNIGHT)
    assert timestamp(wager["placed_at"]).tz_convert("America/Chicago").date() == date(2026, 12, wager_day)
    app.selectbox(key=f"bt-{identity}-state").select("lost")
    app.button(key=f"bt-{identity}-return-save").click().run()
    assert not app.exception and not app.error
    assert app.success[0].value == "Bet settled."
    settled = store.wager(identity)
    assert timestamp(settled["payment"]["settled_at"]) == timestamp(AFTER_MIDNIGHT)
    assert settled["payment"]["amount_cents"] == 0

    calendar = _tracker_app(tmp_path, tab="calendar")
    assert 'aria-label="2026-12-19 -$20.00 1 settled"' in _calendar_markup(calendar)
    assert 'aria-label="2026-12-20 No bets"' in _calendar_markup(calendar)
    next(radio for radio in calendar.radio if radio.label == "Date basis").set_value("settlement")
    next(button for button in calendar.button if button.label == "Apply filters").click().run()
    assert 'aria-label="2026-12-19 No bets"' in _calendar_markup(calendar)
    assert 'aria-label="2026-12-20 -$20.00 1 settled"' in _calendar_markup(calendar)

    prior = store.snapshot()["balances"]
    receipts = store.evaluation_history(identity)
    edit = _tracker_app(tmp_path, tab="history", ticket=identity)
    next(widget for widget in edit.date_input if widget.label == "Calendar date override").set_value(date(2026, 12, 18))
    next(button for button in edit.button if button.label == "Save calendar date").click().run()
    assert not edit.exception and not edit.error
    assert store.wager(identity) == settled | {"calendar_date": "2026-12-18"}
    assert store.evaluation_history(identity) == receipts
    assert store.snapshot()["balances"] == prior
    assert 'aria-label="2026-12-18 -$20.00 1 settled"' in _calendar_markup(_tracker_app(tmp_path, tab="calendar"))

    next(button for button in edit.button if button.label == "Use event date").click().run()
    assert store.wager(identity) == settled
    assert store.evaluation_history(identity) == receipts
    assert store.snapshot()["balances"] == prior
