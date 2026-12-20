"""Persistent manual settlement and financially safe repair of old tracker records."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import sqlite3

import pytest

from src.phase53.analytics import calendar_summary
from src.phase53.store import BetStore, DB_VERSION


PLACED = datetime(2026, 12, 15, 17, tzinfo=timezone.utc)
SETTLED = PLACED + timedelta(days=1)
NOW = SETTLED + timedelta(days=2)


def _tracker(root):
    store = BetStore(root, now=lambda: NOW)
    store.set_opening_balance("100", opened_at=PLACED)
    store.configure(unit="5")
    return store


def _ticket(store, event):
    return store.save_wager({
        "platform": "fanduel", "kind": "single", "stake": "10", "placed_at": PLACED,
        "odds": "+150", "payout_terms": {"confirmed": True}, "legs": [{
            "sport": "NFL", "team": "Kansas City Chiefs", "provider_event_id": event,
            "market": "moneyline", "operator": ">", "threshold": 0,
        }],
    })


def _check_totals(store, *, current, available, pending, pnl, units):
    combined = store.snapshot()["balances"]["combined"]
    assert combined["recorded_cents"] == current
    assert combined["available_cents"] == available
    assert combined["pending_stake_cents"] == pending
    assert combined["net_profit_cents"] == pnl
    assert combined["profit_units"] == Decimal(units)
    assert store.reconcile()["balanced"]


def test_lost_with_no_amount_stays_settled_and_corrections_count_once(tmp_path):
    store = _tracker(tmp_path)
    identity = _ticket(store, "303")["id"]
    store.configure(unit="20")
    assert store.settle_manually(identity, status="lost", settled_at=SETTLED)

    reopened = BetStore(tmp_path, now=lambda: NOW + timedelta(days=1))
    row = reopened.wager(identity)
    assert row["manual_status"] == row["payment"]["status"] == "lost"
    assert row["payment"]["amount_cents"] == 0 and row["payment"]["automatic"] == 0
    assert datetime.fromisoformat(row["payment"]["settled_at"]) == SETTLED
    assert not reopened.settle_manually(identity, status="lost", amount="")
    _check_totals(reopened, current=9000, available=9000, pending=0, pnl=-1000, units="-2")
    day = calendar_summary(reopened.snapshot(), 2026, 12, date_basis="settlement")["days"][SETTLED.date().isoformat()]
    assert (day["settled"], day["pending"], day["pnl_cents"], day["pnl_units"]) == (1, 0, -1000, Decimal("-2"))

    assert reopened.record_evaluation(identity, "temporary-missing-final", [{"status": "open"}], status="open",
                                      automatic_return={"invalidate": True})
    assert reopened.wager(identity)["manual_status"] == "lost"
    assert reopened.wager(identity)["payment"]["amount_cents"] == 0
    assert len(reopened.evaluation_history(identity)["payments"]) == 1

    with pytest.raises(ValueError, match="actual return"):
        reopened.settle_manually(identity, status="won")
    assert reopened.wager(identity)["manual_status"] == "lost"
    assert reopened.settle_manually(identity, status="won", amount="25")
    assert not reopened.settle_manually(identity, status="won", amount="25.00")
    assert reopened.record_evaluation(identity, "verified-loss", [{"status": "lost"}], status="lost",
                                      automatic_return={"amount": 0, "status": "lost", "source": "fixture"})
    corrected = reopened.wager(identity)
    assert corrected["manual_status"] == corrected["payment"]["status"] == "won"
    assert corrected["payment"]["amount_cents"] == 2500
    assert datetime.fromisoformat(corrected["payment"]["settled_at"]) == SETTLED
    assert [row["amount_cents"] for row in reopened.evaluation_history(identity)["payments"]] == [0, 2500]
    _check_totals(reopened, current=11500, available=11500, pending=0, pnl=1500, units="3")
    day = calendar_summary(reopened.snapshot(), 2026, 12, date_basis="settlement")["days"][SETTLED.date().isoformat()]
    assert (day["settled"], day["pending"], day["pnl_cents"], day["pnl_units"]) == (1, 0, 1500, Decimal("3"))


@pytest.mark.parametrize("restore", [False, True], ids=["reopen", "restore-backup"])
def test_v3_repairs_only_current_lost_slips_missing_actual_returns(tmp_path, restore):
    original = _tracker(tmp_path / "original")
    movement = original.cash_transaction("deposit", amount="12", at=PLACED)
    missing, retract, confirmed, other = [_ticket(original, str(index))["id"] for index in range(501, 505)]
    assert original.settle_manually(missing, status="lost", amount=0, settled_at=SETTLED)
    assert original.record_evaluation(retract, "old-payout", [{"status": "won"}], status="won",
                                      automatic_return={"amount": 25, "status": "won", "source": "fixture"})
    assert original.settle_manually(retract, status="lost", amount=0, settled_at=SETTLED)
    assert original.settle_manually(confirmed, status="lost", amount="2.00", settled_at=SETTLED)
    assert original.settle_manually(other, status="lost", amount=0, settled_at=SETTLED)
    assert original.settle_manually(other, status="won", amount="25", settled_at=SETTLED + timedelta(hours=1))
    old_confirmed = original.wager(confirmed)["payment"]

    # Recreate rows left by v3 when the form omitted the returned amount.
    with closing(sqlite3.connect(original.path)) as db, db:
        db.execute("DELETE FROM payments WHERE wager_id IN (?,?)", (missing, other))
        db.execute("UPDATE payments SET amount_cents=NULL,status='corrected',source='automatic_correction',automatic=1 "
                   "WHERE wager_id=? AND amount_cents=0", (retract,))
        db.execute("DROP TABLE wager_imports")
        for column in ("entered_at", "wager_date", "calendar_date"):
            db.execute(f"ALTER TABLE wagers DROP COLUMN {column}")
        db.execute("PRAGMA user_version=3")
        db.commit()
        backup = db.serialize()

    reopened = BetStore(tmp_path / ("restored" if restore else "original"), now=lambda: NOW)
    if restore:
        reopened.restore_bytes(backup)
    snapshot = reopened.snapshot()
    assert {row["id"] for row in snapshot["wagers"]} == {missing, retract, confirmed, other}
    assert [row["id"] for row in snapshot["transactions"]] == [movement]
    assert snapshot["bankroll"]["starting_cents"] == 10000 and snapshot["settings"]["unit_cents"] == 500
    for identity in (missing, retract):
        row = reopened.wager(identity)
        assert row["manual_status"] == row["payment"]["status"] == "lost"
        assert row["payment"]["amount_cents"] == 0 and row["payment"]["automatic"] == 0
        assert datetime.fromisoformat(row["payment"]["settled_at"]) == SETTLED
    assert reopened.wager(confirmed)["payment"] == old_confirmed
    assert reopened.wager(other)["manual_status"] == "won" and reopened.wager(other)["payment"] is None
    assert [row["amount_cents"] for row in reopened.evaluation_history(missing)["payments"]] == [0]
    assert [row["amount_cents"] for row in reopened.evaluation_history(retract)["payments"]] == [2500, None, 0]
    _check_totals(reopened, current=8400, available=7400, pending=1000, pnl=-2800, units="-5.6")
    history = calendar_summary(snapshot, 2026, 12, date_basis="settlement")["days"][SETTLED.date().isoformat()]
    assert (history["settled"], history["pnl_cents"]) == (3, -2800)
    with closing(sqlite3.connect(reopened.path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (DB_VERSION,)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
