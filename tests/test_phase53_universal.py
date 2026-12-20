from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import json
import sqlite3

from src.phase53.analytics import calendar_summary, performance
from src.phase53.store import DB_VERSION, LEGACY_SCHEMA, BetStore


NOW = datetime(2026, 12, 19, 18, tzinfo=timezone.utc)


def _legacy_file(path):
    path.parent.mkdir(parents=True)
    first = (NOW - timedelta(days=12)).isoformat()
    second = (NOW - timedelta(days=6)).isoformat()
    placed = (NOW - timedelta(days=2)).isoformat()
    finished = (NOW - timedelta(days=1)).isoformat()
    selection = {"label": "Placed NBA ticket", "sport": "NBA", "market": "custom", "period": "full_game",
                 "operator": ">=", "threshold": "0", "manual": True}
    link = {"run_id": "paper-study", "forecast_id": "paper-id", "matched_legs": 1}
    with sqlite3.connect(path) as db:
        db.executescript(LEGACY_SCHEMA)
        db.execute("PRAGMA user_version=1")
        db.execute("UPDATE configuration SET unit_cents=1000 WHERE key=1")
        db.executemany("INSERT INTO unit_history(at,unit_cents) VALUES(?,?)", [(first, 500), (second, 1000)])
        db.executemany("INSERT INTO platforms VALUES(?,?,?)", [("chalkboard", "Chalkboard", "pickem"),
                                                               ("fanduel", "FanDuel", "sportsbook")])
        db.executemany("INSERT INTO accounts VALUES(?,?,?)", [("chalkboard", 10000, first), ("fanduel", 6000, second)])
        movements = [("transfer", "fanduel", "chalkboard", 4000), ("withdrawal", "chalkboard", None, 1500),
                     ("deposit", "fanduel", None, 2000), ("cash_bonus", "fanduel", None, 500),
                     ("promo_credit", "chalkboard", None, 700)]
        for kind, platform, destination, amount in movements:
            db.execute("INSERT INTO cash_events VALUES(?,?,?,?,?,?,?,?,?)",
                       (kind, kind, kind, platform, destination, amount, placed, "Original note", "original-ref"))
        db.executemany("INSERT INTO wagers(id,platform,sport,kind,stake_cents,unit_cents,placed_at,note,research_link,"
                       "fingerprint,import_hash) VALUES(?,?,?,?,?,?,?,?,?,?,?)", [
            ("settled", "fanduel", "NBA", "single", 1000, 500, placed, "Existing research", json.dumps(link),
             "legacy-settled", sha256(b"slip").hexdigest()),
            ("pending", "chalkboard", "NBA", "pickem", 1500, 1000, placed, "Pending stake", None,
             "legacy-pending", None),
        ])
        for identity in ("settled", "pending"):
            db.execute("INSERT INTO wager_legs VALUES(?,?,?)", (identity, 0, json.dumps(selection)))
        db.execute("INSERT INTO evaluations(wager_id,record_revision,revision,status,evaluated_at,legs) VALUES(?,?,?,?,?,?)",
                   ("settled", 1, "result", "won", finished, '[{"status":"won"}]'))
        db.executemany("INSERT INTO payments(wager_id,revision,amount_cents,status,settled_at,recorded_at,source,automatic) "
                       "VALUES(?,?,?,?,?,?,?,?)", [("settled", "first-result", 3000, "won", finished, finished, "rule", 1),
                                                   ("settled", "corrected", 2200, "corrected", finished, finished, "manual", 0)])
    return selection, link


def test_migration_keeps_receipts_units_and_transfers_exactly_once(tmp_path):
    store = BetStore(tmp_path, now=lambda: NOW)
    selection, link = _legacy_file(store.path)
    snapshot = store.snapshot()
    bankroll = snapshot["balances"]["combined"]
    assert snapshot["bankroll"]["starting_cents"] == bankroll["starting_cents"] == 16000
    assert bankroll["recorded_cents"] == 18200 and bankroll["available_cents"] == 16700
    assert bankroll["pending_stake_cents"] == 1500 and bankroll["net_profit_cents"] == 1200
    assert bankroll["profit_units"] == Decimal("2.4") and bankroll["promotion_cents"] == 700
    assert len(snapshot["accounts"]) == 2 and len(snapshot["transactions"]) == 5
    transfer = next(row for row in snapshot["transactions"] if row["kind"] == "transfer")
    assert transfer["platform"] == "fanduel" and transfer["to_platform"] == "chalkboard"
    assert store.import_exists(sha256(b"slip").hexdigest())
    settled = store.wager("settled")
    assert settled["legs"] == [selection] and settled["research_link"] == link
    assert settled["unit_cents"] == 500 and settled["potential_total_cents"] is None
    assert len(store.evaluation_history("settled")["payments"]) == 2
    assert settled["evaluation"]["revision"] == "result" and settled["payment"]["revision"] == "corrected"
    assert calendar_summary(snapshot, 2026, 12)["total"]["pnl_cents"] == 1200
    filtered = performance(snapshot, filters={"platform": ["chalkboard"]}, now=NOW)
    assert filtered["timeline"][-1]["recorded_cents"] == 18200
    assert filtered["lifetime"]["pnl_cents"] == 0
    assert store.reconcile()["balanced"]
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == DB_VERSION
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    assert store.snapshot() == snapshot


def test_restoring_a_legacy_backup_migrates_only_the_new_copy(tmp_path):
    original = BetStore(tmp_path / "original", now=lambda: NOW)
    _legacy_file(original.path)
    copy = BetStore(tmp_path / "restored", now=lambda: NOW)
    copy.restore_bytes(original.path.read_bytes())
    assert copy.snapshot()["bankroll"]["starting_cents"] == 16000
    assert copy.snapshot()["balances"]["combined"]["recorded_cents"] == 18200
    assert copy.reconcile()["balanced"]
    with sqlite3.connect(original.path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1


def test_concurrent_first_access_migrates_each_old_receipt_once(tmp_path):
    store = BetStore(tmp_path, now=lambda: NOW)
    _legacy_file(store.path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: store.snapshot()["balances"]["combined"], range(4)))
    assert all(result["recorded_cents"] == 18200 and result["pending_stake_cents"] == 1500 for result in results)
    assert store.reconcile()["cash_events"] == 5


def test_potential_return_is_editable_without_affecting_recorded_cash(tmp_path):
    store = BetStore(tmp_path, now=lambda: NOW)
    store.set_opening_balance("100", opened_at=NOW - timedelta(days=5))
    store.configure(unit="5")
    placed = NOW - timedelta(hours=4)
    record = {"platform": "chalkboard", "sport": "NBA", "kind": "pickem", "stake_units": "1.25",
              "placed_at": placed, "multiplier": "2.5", "potential_total": "15.63",
              "legs": [{"market": "pts", "operator": ">", "threshold": 21.5, "label": "Example player"}]}
    wager = store.save_wager(record)
    assert store.snapshot()["accounts"] == []
    assert wager["stake_cents"] == 625 and wager["unit_cents"] == 500
    pending = store.snapshot()["balances"]["combined"]
    assert pending["available_cents"] == 9375 and pending["net_profit_cents"] == 0
    assert store.record_return(wager["id"], "14.00", status="won", settled_at=NOW)
    store.configure(unit="10")
    edited = store.save_wager(record | {"potential_total": "14.25"}, wager_id=wager["id"])
    assert edited["potential_total_cents"] == 1425 and edited["record_revision"] == 1
    assert edited["payment"]["amount_cents"] == 1400 and edited["unit_cents"] == 500
    assert "potential_total_cents" in store.export_csv()
    totals = store.snapshot()["balances"]["combined"]
    assert totals["recorded_cents"] == 10775 and totals["available_cents"] == 10775
    assert totals["net_profit_cents"] == 775 and totals["profit_units"] == Decimal("1.55")
    first = store.cash_transaction("deposit", amount="9.00", reference="credit")
    assert store.cash_transaction("deposit", amount="9.00", reference="credit") == first
    store.cash_transaction("withdrawal", amount="2.75")
    second = store.save_wager(record | {"platform": "fanduel", "kind": "single"})
    assert second["stake_cents"] == 1250 and second["unit_cents"] == 1000
    store.set_opening_balance("110")
    store.set_opening_balance("110")
    totals = store.snapshot()["balances"]["combined"]
    assert totals["recorded_cents"] == 12400 and totals["available_cents"] == 11150
    assert totals["net_profit_cents"] == 775 and totals["profit_units"] == Decimal("1.55")
    assert store.reconcile()["balanced"]
