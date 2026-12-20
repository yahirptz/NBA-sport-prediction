"""V6 imported ticket identity, original terms, and financial persistence."""
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from src.phase53.analytics import calendar_summary
from src.phase53.store import BetStore


ZONE = ZoneInfo("America/Chicago")
NOW = "2026-12-20T06:15:00Z"
PLACED = "2026-12-19T23:30:00Z"


def _slip(*, platform="fanduel", stake="10", **source):
    return {"platform": platform, "kind": "parlay", "placed_at": PLACED, "stake": stake,
            "odds": "+250", "potential_total": "31.25", "legs": [
                {"sport": "NBA", "market": "pts", "player_name": "Victor Wembanyama",
                 "operator": ">", "threshold": "19.5", "event_date": "2026-12-19"},
                {"sport": "NFL", "market": "moneyline", "team": "Kansas City Chiefs",
                 "operator": ">", "threshold": "0", "event_date": "2026-12-19"}], **source}


def test_overlapping_screenshot_sources_are_unique_and_keep_original_receipt(tmp_path):
    store = BetStore(tmp_path, now=lambda: NOW)
    store.set_opening_balance("100")
    receipt = store.save_wager(_slip(import_hash="a" * 64, import_fingerprints=["b" * 64, "c" * 64]))
    existing = BetStore(tmp_path, now=lambda: NOW)
    assert existing.import_exists("d" * 64, "c" * 64)
    assert not existing.import_exists("d" * 64)
    with pytest.raises(ValueError, match="already recorded"):
        existing.save_wager(_slip(stake="18", import_hash="d" * 64, import_fingerprints=["c" * 64]))
    assert existing.wagers() == [receipt]
    assert not existing.import_exists("d" * 64)

    assert existing.settle_manually(receipt["id"], status="lost")
    checked = BetStore(tmp_path, now=lambda: NOW)
    daily = calendar_summary(checked.snapshot(), 2026, 12)["days"]
    assert daily["2026-12-19"]["pnl_cents"] == -1000
    assert daily["2026-12-19"]["pnl_units"] == Decimal(-2)
    assert checked.reconcile()["balanced"] and checked.import_exists("b" * 64)
    reopened = BetStore(tmp_path / "restored", now=lambda: NOW)
    reopened.restore_bytes(checked.backup_bytes())
    assert reopened.import_exists("a" * 64, "b" * 64)
    assert reopened.snapshot()["balances"] == checked.snapshot()["balances"]


def test_polymarket_combo_keeps_purchase_odds_and_defers_cash(tmp_path):
    store = BetStore(tmp_path, now=lambda: NOW)
    with pytest.raises(ValueError, match="actual payout"):
        store.save_wager(_slip(platform="polymarket", payout_terms={"confirmed": True}))
    slip = store.save_wager(_slip(platform="polymarket", import_hash="e" * 64))
    assert slip["sport"] == "MIXED" and slip["odds"] == "+250" and slip["potential_total_cents"] == 3125
    assert slip["payout_terms"] is None and slip["payment"] is None
    with pytest.raises(ValueError, match="already recorded"):
        store.save_wager(_slip(platform="polymarket", stake="15", import_hash="e" * 64))
    store.settle_manually(slip["id"], status="won", amount="30")
    settled = store.wager(slip["id"])
    assert settled["payment"]["amount_cents"] == 3000
    assert calendar_summary(store.snapshot(), 2026, 12, zone=ZONE)["days"]["2026-12-19"]["pnl_cents"] == 2000
