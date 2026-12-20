"""Historical tracking dates and cash receipts use independent date bases."""
from contextlib import closing
from datetime import datetime
from decimal import Decimal
import sqlite3
from zoneinfo import ZoneInfo

import pytest

from src.phase53.analytics import calendar_day, calendar_summary
from src.phase53.imports import csv_records
from src.phase53.store import BetStore, DB_VERSION


ZONE = ZoneInfo("America/Chicago")
ENTRY = datetime(2026, 12, 20, 0, 15, tzinfo=ZONE)
PLACED = datetime(2026, 12, 19, 17, 0, tzinfo=ZONE)
LATE_TIP = "2026-12-20T04:30:00+00:00"


def record(store, *legs, **fields):
    return store.save_wager({"platform": "fanduel", "placed_at": PLACED, "stake": "10",
                             "kind": "single" if len(legs) == 1 else "parlay", "legs": list(legs), **fields})


def selection(team="San Antonio Spurs", **fields):
    return {"sport": "NBA", "market": "moneyline", "team": team, "operator": ">", "threshold": 0, **fields}


def test_entry_after_midnight_settles_on_event_date_by_default(tmp_path):
    store = BetStore(tmp_path, now=lambda: ENTRY)
    store.set_opening_balance(100, opened_at=PLACED)
    wager = record(store, selection(tipoff_at=LATE_TIP, event_date="2026-12-19"), event_date="2026-12-19")
    identity = wager["id"]
    assert store.snapshot()["settings"]["zone"] == "America/Chicago"
    assert wager["wager_date"] == "2026-12-19" and wager["calendar_date"] is None
    assert datetime.fromisoformat(wager["entered_at"]) == ENTRY
    assert datetime.fromisoformat(wager["placed_at"]) == PLACED
    assert calendar_summary(store.snapshot(), 2026, 12)["days"]["2026-12-19"]["pending"] == 1
    assert store.settle_manually(identity, status="won", amount="25")

    reopened = BetStore(tmp_path, now=lambda: ENTRY)
    saved = reopened.wager(identity)
    assert datetime.fromisoformat(saved["payment"]["settled_at"]) == ENTRY
    on_event = calendar_summary(reopened.snapshot(), 2026, 12)
    on_settlement = calendar_summary(reopened.snapshot(), 2026, 12, date_basis="settlement")
    assert list(on_event["days"]) == ["2026-12-19"]
    assert list(on_settlement["days"]) == ["2026-12-20"]
    assert on_event["total"]["pnl_cents"] == on_settlement["total"]["pnl_cents"] == 1500
    assert on_event["total"]["pnl_units"] == Decimal(3)
    assert reopened.reconcile()["balanced"]


def test_last_event_and_manual_calendar_date_do_not_change_cash_history(tmp_path):
    store = BetStore(tmp_path, now=lambda: ENTRY)
    wager = record(store, selection(tipoff_at=LATE_TIP, event_date="2026-12-19"),
                   selection("Boston Celtics", event_date="2026-12-20"), event_date="2026-12-19")
    identity = wager["id"]
    assert calendar_day(wager, ZONE).isoformat() == "2026-12-20"
    assert store.settle_manually(identity, status="lost")
    ledger = store.evaluation_history(identity)
    wallet = store.snapshot()["balances"]
    assert ledger["payments"][0]["amount_cents"] == 0

    store.set_calendar_date(identity, "2026-11-30")
    store.set_calendar_date(identity, "2026-11-30")
    assert store.wager(identity)["record_revision"] == wager["record_revision"]
    assert calendar_summary(store.snapshot(), 2026, 11)["days"]["2026-11-30"]["pnl_cents"] == -1000
    assert calendar_summary(store.snapshot(), 2026, 12)["total"]["settled"] == 0
    assert list(calendar_summary(store.snapshot(), 2026, 12, date_basis="settlement")["days"]) == ["2026-12-20"]

    with pytest.raises(ValueError):
        store.set_calendar_date(identity, "2026-11-31")
    store.set_calendar_date(identity, None)
    assert list(calendar_summary(store.snapshot(), 2026, 12)["days"]) == ["2026-12-20"]
    assert store.evaluation_history(identity) == ledger
    assert store.snapshot()["balances"] == wallet


def test_v4_migration_preserves_receipts_and_csv_dates(tmp_path):
    root = tmp_path / "original"
    store = BetStore(root, now=lambda: ENTRY)
    store.set_opening_balance("100", opened_at=PLACED)
    store.cash_transaction("deposit", amount="20", at=PLACED)
    wager = record(store, selection(tipoff_at=LATE_TIP))
    assert store.settle_manually(wager["id"], status="lost")
    ledger = store.evaluation_history(wager["id"])
    previous = store.snapshot()
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("DROP TABLE wager_imports")
        for column in ("entered_at", "wager_date", "calendar_date"):
            db.execute(f"ALTER TABLE wagers DROP COLUMN {column}")
        db.execute("PRAGMA user_version=4")
        db.commit()
        backup = db.serialize()

    restored = BetStore(tmp_path / "restored", now=lambda: ENTRY)
    restored.restore_bytes(backup)
    result = restored.wager(wager["id"])
    assert result["placed_at"] == wager["placed_at"]
    assert result["wager_date"] == "2026-12-19" and result["entered_at"] is None
    assert restored.evaluation_history(wager["id"]) == ledger
    assert restored.snapshot()["transactions"] == previous["transactions"]
    assert restored.snapshot()["balances"] == previous["balances"]
    with closing(sqlite3.connect(restored.path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (DB_VERSION,)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)

    restored.set_calendar_date(wager["id"], "2026-12-18")
    imported = BetStore(tmp_path / "imported", now=lambda: ENTRY)
    assert imported.import_wagers(csv_records(restored.export_csv().encode())) == {"imported": 1, "duplicates": 0}
    saved, = imported.wagers()
    assert saved["entered_at"] is None and saved["wager_date"] == "2026-12-19" and saved["calendar_date"] == "2026-12-18"
