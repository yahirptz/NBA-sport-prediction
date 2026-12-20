"""Synthetic UI checks for displaying mixed results and closing recorded market positions."""
from streamlit.testing.v1 import AppTest

from src.phase53.store import BetStore


PLACED = "2026-12-19T16:00:00-06:00"
OBSERVED = "2026-12-19T20:05:00-06:00"


def tracker_app(root, **params):
    app = AppTest.from_string(f"""
from dataclasses import replace
from src.court.app import render_app
from src.phase2.config import ServiceSettings

render_app(replace(ServiceSettings.load(root={str(root)!r}), environment="simulation"), now={OBSERVED!r})
""")
    app.query_params["view"] = "bet-tracker"
    for key, value in params.items():
        app.query_params[key] = value
    return app.run()


def seed_mixed_wager(root):
    store = BetStore(root, environment="simulation")
    store.open_account("fanduel", "100", opened_at="2026-12-18T12:00:00-06:00")
    legs = [
        {"sport": "NBA", "market": "pts", "threshold": "24.5", "operator": ">",
         "player_id": 1641705, "player_name": "Victor Wembanyama", "game_id": "0022600390"},
        {"sport": "NFL", "market": "moneyline", "threshold": "0", "operator": ">", "team": "Kansas City Chiefs"},
        {"sport": "NCAAF", "market": "moneyline", "threshold": "0", "operator": ">", "team": "Alabama Crimson Tide"},
        {"sport": "SOCCER", "market": "moneyline", "threshold": "0", "operator": ">", "team": "Arsenal"},
        {"sport": "TENNIS", "market": "moneyline", "threshold": "0", "operator": ">", "player_name": "Carlos Alcaraz"},
    ]
    record = store.save_wager({"platform": "fanduel", "kind": "parlay", "sport": "MIXED", "stake": "20",
                               "placed_at": PLACED, "legs": [leg | {"event_date": "2026-12-19"} for leg in legs]})
    store.record_evaluation(record["id"], "initial-grades", [
        {"status": "won", "actual_value": 28, "source": "synthetic"},
        {"status": "lost", "source": "synthetic"},
        {"status": "push", "source": "synthetic"},
        {"status": "void", "source": "synthetic"},
        {"status": "pending_verification", "source": "synthetic"},
    ], status="pending_verification", evaluated_at=OBSERVED)
    return record["id"]


def test_mixed_ticket_renders_each_sport_and_result(tmp_path):
    identity = seed_mixed_wager(tmp_path)
    app = tracker_app(tmp_path, tab="history")
    assert not app.exception
    markup = " ".join(item.proto.body for item in app.get("html"))
    for subject, sport in [
        ("Victor Wembanyama", "NBA"), ("Kansas City Chiefs", "NFL"), ("Alabama Crimson Tide", "College football"),
        ("Arsenal", "Soccer"), ("Carlos Alcaraz", "Tennis"),
    ]:
        assert subject in markup and sport in markup
    assert markup.count('class="bt-leg-result"') == 5
    assert "Actual 28" in markup and "Awaiting result" in markup
    assert "Settle Bet" in markup and "action=settle" in markup
    assert BetStore(tmp_path, environment="simulation").wager(identity)["payment"] is None


def test_record_and_resolve_market_position(tmp_path):
    store = BetStore(tmp_path, environment="simulation")
    store.open_account("fanduel", "100", opened_at="2026-12-18T12:00:00-06:00")
    app = tracker_app(tmp_path, tab="quick", record="market")
    assert not app.exception
    app.selectbox(key="bt-position-new-platform").select("polymarket")
    app.text_input(key="bt-position-new-title").set_value("Will the sample market resolve Yes?")
    app.text_input(key="bt-position-new-price").set_value("64¢")
    app.text_input(key="bt-position-new-shares").set_value("25")
    app.button(key="bt-position-new-save").click().run()
    assert not app.exception and not app.error
    position, = store.wagers()
    assert position["market_position"]["side"] == "yes"
    assert position["stake_cents"] == 1600

    identity = position["id"]
    app.query_params["action"] = "settle"
    app.run()
    app.selectbox(key=f"bt-{identity}-basis").select("Confirmed Yes")
    app.button(key=f"bt-{identity}-return-save").click().run()
    assert not app.exception and not app.error
    payment = store.wager(identity)["payment"]
    assert payment["amount_cents"] == 2500 and payment["status"] == "won" and not payment["automatic"]
    balance = store.snapshot()["balances"]["combined"]
    assert balance["net_profit_cents"] == 900 and balance["pending_stake_cents"] == 0


def test_lost_settlement_returns_to_history_with_verified_zero(tmp_path):
    identity = seed_mixed_wager(tmp_path)
    app = tracker_app(tmp_path, tab="history", ticket=identity, action="settle")
    app.selectbox(key=f"bt-{identity}-state").select("lost").run()
    assert app.text_input(key=f"bt-{identity}-return").value == ""
    app.button(key=f"bt-{identity}-return-save").click().run()
    assert not app.error and not app.exception
    assert [message.value for message in app.success] == ["Bet settled."]
    assert not app.query_params.get("ticket")
    assert app.subheader[0].value == "Bet History"
    markup = " ".join(item.proto.body for item in app.get("html"))
    assert 'bt-record-status bt-negative">Lost' in markup
    store = BetStore(tmp_path, environment="simulation")
    assert store.wager(identity)["payment"]["amount_cents"] == 0
    assert store.snapshot()["balances"]["combined"]["pending_stake_cents"] == 0


def test_settlement_requires_sqlite_readback_before_success(tmp_path, monkeypatch):
    identity = seed_mixed_wager(tmp_path)
    monkeypatch.setattr(BetStore, "settle_manually", lambda *args, **kwargs: True)
    app = tracker_app(tmp_path, tab="history", ticket=identity, action="settle")
    app.selectbox(key=f"bt-{identity}-state").select("lost")
    app.button(key=f"bt-{identity}-return-save").click().run()
    assert not app.exception and not app.success
    assert "Could not verify the settlement" in app.error[0].value
    assert app.query_params["ticket"] == identity
