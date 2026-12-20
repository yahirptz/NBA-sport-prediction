"""Mixed slips, prediction-market lots, and authoritative settlement receipts."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from io import StringIO
import csv
import json
import sqlite3

import pytest

from src.phase53.imports import csv_records
from src.phase53.prediction_market import quote_market_position, quote_market_proceeds
from src.phase53.store import DB_VERSION, BetStore, LEGACY_SCHEMA, UNIVERSAL_SCHEMA


NOW = datetime(2026, 12, 20, 18, tzinfo=timezone.utc)
PLACED = NOW - timedelta(days=1)


def make_store(path):
    store = BetStore(path, now=lambda: NOW)
    store.set_opening_balance("100.00", opened_at=PLACED)
    store.configure(unit="5")
    return store


def leg(sport, team, event="319", **extra):
    return {"sport": sport, "market": "moneyline", "operator": ">", "threshold": 0,
            "team": team, "provider_event_id": event, "period": "full_game", **extra}


def make_slip(store):
    return store.save_wager({
        "platform": "fanduel", "kind": "parlay", "stake": "20", "placed_at": PLACED,
        "odds": "+200", "legs": [
            leg("NBA", "BOS", game_id="0022601396", team_id=1610612738),
            leg("NFL", "Buffalo Bills", league="nfl", opponent_name="New York Jets", provider_team_id="2"),
            leg("NCAAF", "Oregon Ducks", league="college-football", event_date="2026-12-20"),
            leg("SOCCER", "Arsenal", league="eng.1"),
            leg("TENNIS", "Carlos Alcaraz", provider_player_id="3782"),
        ],
    })


def test_cross_sport_event_ids_do_not_alias_and_roundtrip(tmp_path):
    store = make_store(tmp_path)
    ticket = make_slip(store)
    assert ticket["sport"] == "MIXED"
    assert [item["sport"] for item in ticket["legs"]] == ["NBA", "NFL", "NCAAF", "SOCCER", "TENNIS"]
    assert all(item["event_id"] == "319" for item in ticket["legs"])
    assert ticket["legs"][1]["opponent_name"] == "New York Jets"
    assert ticket["legs"][4]["provider_player_id"] == "3782"
    with pytest.raises(ValueError, match="already recorded"):
        make_slip(store)
    restored = BetStore(tmp_path / "restore", now=lambda: NOW)
    restored.restore_bytes(store.backup_bytes())
    assert restored.wager(ticket["id"])["legs"] == ticket["legs"]


def test_binary_quotes_and_fee_inclusive_position_cost():
    assert quote_market_position("42¢", "12.5") == {
        "entry_price": Decimal(".42"), "quantity": Decimal("12.5"), "total_cost": Decimal("5.25"),
    }
    assert quote_market_position("$0.42", "12.5", total_cost="5.43")["total_cost"] == Decimal("5.43")
    assert quote_market_proceeds("no", "12.5", resolved_side="no") == Decimal("12.50")
    assert quote_market_proceeds("no", "12.5", resolved_side="yes") == Decimal("0")
    assert quote_market_proceeds("yes", "12.5", redemption_price="50¢") == Decimal("6.25")
    assert quote_market_proceeds("yes", "12.5", resolved_side="no", actual_proceeds="6.16") == Decimal("6.16")
    assert quote_market_proceeds("no", "12.5") is None
    for price, shares in (("1.01", 1), (".42", 0), ("-.01", 1), ("Inf", 2), (".004", 1)):
        with pytest.raises(ValueError):
            quote_market_position(price, shares)
    with pytest.raises(ValueError):
        quote_market_proceeds("no", "12.5", resolved_side="yes", redemption_price=".5")


@pytest.mark.parametrize("platform", ["polymarket", "kalshi", "custom-positions"])
def test_prediction_market_manual_sale_and_resolution_reconcile(tmp_path, platform):
    store = make_store(tmp_path)
    if platform == "custom-positions":
        store.save_platform("Custom Positions", "prediction_market")
    position = store.save_market_position({
        "platform": platform, "title": "A tracked outcome", "side": "No", "entry_price": "42¢",
        "quantity": "12.5", "total_cost": "5.43", "market_reference": "example-2026", "placed_at": PLACED,
    })
    identity = position["id"]
    assert position["kind"] == "prediction_market"
    assert position["sport"] == "PREDICTION_MARKET" and position["legs"] == []
    assert position["market_position"] == {"side": "no", "title": "A tracked outcome", "entry_price": "0.42",
                                          "quantity": "12.5", "total_cost_cents": 543, "market_reference": "example-2026"}
    assert position["odds"] is None and position["potential_total_cents"] is None
    assert store.snapshot()["balances"]["combined"]["available_cents"] == 9457
    assert not store.record_evaluation(identity, "unverified_sports_result", [], status="won",
                                       automatic_return={"amount": "12.50", "status": "won", "source": "fixture"})
    assert store.settle_manually(identity, status="won", method="resolution")
    assert store.wager(identity)["payment"] is None
    assert store.settle_manually(identity, status="won", amount="12.50", method="resolution")
    assert not store.settle_manually(identity, status="won", amount="12.500", method="resolution")
    assert store.wager(identity)["payment"]["source"] == "prediction_market_resolution"
    assert store.snapshot()["balances"]["combined"]["net_profit_cents"] == 707
    assert store.settle_manually(identity, status="cashed_out", amount="6.13", method="sale")
    assert store.wager(identity)["payment"]["source"] == "prediction_market_sale"
    wallet = store.snapshot()["balances"]["combined"]
    assert (wallet["recorded_cents"], wallet["available_cents"], wallet["pending_stake_cents"]) == (10070, 10070, 0)
    assert wallet["profit_units"] == Decimal(".14") and wallet["net_profit_cents"] == 70
    assert len(store.evaluation_history(identity)["payments"]) == 2
    assert len(store.evaluation_history(identity)["manual_statuses"]) == 2
    assert store.reconcile()["balanced"]
    row, = list(csv.DictReader(StringIO(store.export_csv())))
    assert json.loads(row["market_position"])["total_cost_cents"] == 543


def test_csv_reimports_mixed_slips_and_market_terms_without_posting_payments(tmp_path):
    original = make_store(tmp_path / "original")
    slip = make_slip(original)
    position = original.save_market_position({
        "platform": "polymarket", "title": "Tracked outcome", "side": "no", "entry_price": "42¢",
        "quantity": "12.5", "total_cost": "5.43", "market_reference": "binary-2026", "placed_at": PLACED,
    })
    original.settle_manually(position["id"], status="cashed_out", amount="6.13", method="sale")
    records = csv_records(original.export_csv().encode())
    imported = make_store(tmp_path / "imported")
    imported.configure(unit="20")
    assert imported.import_wagers(records) == {"imported": 2, "duplicates": 0}
    by_original_id = {item["external_id"]: item for item in imported.wagers()}
    copy = by_original_id[position["id"]]
    assert by_original_id[slip["id"]]["legs"] == slip["legs"]
    assert copy["market_position"] == position["market_position"]
    assert copy["unit_cents"] == 500 and copy["payment"] is None
    imported.settle_manually(copy["id"], status="cashed_out", amount="6.23", method="sale")
    assert imported.import_wagers(records) == {"imported": 0, "duplicates": 2}
    assert imported.wager(copy["id"])["payment"]["amount_cents"] == 623
    assert imported.reconcile()["balanced"]
    restored = BetStore(tmp_path / "restored_csv_source", now=lambda: NOW)
    restored.restore_bytes(original.backup_bytes())
    assert restored.wager(position["id"])["payment"]["amount_cents"] == 613


def test_legacy_csv_and_mismatched_market_cost(tmp_path):
    original = make_store(tmp_path / "original")
    slip = original.save_wager({"platform": "fanduel", "kind": "single", "stake": "5", "placed_at": PLACED,
                                "potential_total": "12.34", "legs": [leg("NBA", "BOS")]})
    market = original.save_market_position({"platform": "kalshi", "title": "Test market", "side": "yes",
                                          "entry_price": ".42", "quantity": "12.5", "placed_at": PLACED})
    reader = csv.DictReader(StringIO(original.export_csv()))
    rows = {row["id"]: row for row in reader}
    output = StringIO(newline="")
    legacy = csv.DictWriter(output, [key for key in reader.fieldnames if key not in {"market_position", "manual_settlement"}],
                            extrasaction="ignore")
    legacy.writeheader()
    legacy.writerow(rows[slip["id"]])
    imported = make_store(tmp_path / "imported")
    assert imported.import_wagers(csv_records(output.getvalue().encode()))["imported"] == 1
    assert imported.wagers()[0]["potential_total_cents"] == 1234
    malformed = StringIO(newline="")
    writer = csv.DictWriter(malformed, reader.fieldnames)
    writer.writeheader()
    writer.writerow(rows[market["id"]] | {"stake_cents": "550"})
    with pytest.raises(ValueError, match="readable CourtPredict"):
        csv_records(malformed.getvalue().encode())


def test_manual_override_persists_and_failed_batch_rolls_back(tmp_path):
    store = make_store(tmp_path)
    wager = make_slip(store)
    identity = wager["id"]
    legs = [{"status": "won", "source": "fixture", "actual_value": "2"}] * len(wager["legs"])
    assert store.record_evaluation(identity, "official_1", legs, status="won", automatic_return={
        "amount": "60.00", "source": "fixture", "status": "won",
    })
    assert store.snapshot()["balances"]["combined"]["recorded_cents"] == 14000
    with pytest.raises(ValueError):
        store.settle_manually(identity, status="lost", amount="0", leg_results=[
            {"status": "lost"}, {"status": "not-a-status"}, None, None, None,
        ])
    assert store.wager(identity)["payment"]["amount_cents"] == 6000
    assert store.settle_manually(identity, leg_results=[None, {"status": "lost", "actual_value": 0}, None, None, None])
    assert store.wager(identity)["payment"] is None
    assert store.settle_manually(identity, status="lost", amount="0.00")
    assert not store.settle_manually(identity, status="lost", amount="0", leg_results=[None] * 5)
    assert store.record_evaluation(identity, "official_2", legs, status="won", automatic_return={
        "amount": "61", "source": "fixture", "status": "won",
    })
    result = store.wager(identity)
    assert result["manual_status"] == result["evaluation"]["manual_status"] == "lost"
    assert result["evaluation"]["legs"][1]["status"] == "lost"
    assert result["evaluation"]["legs"][1]["verified_check"]["status"] == "won"
    assert result["payment"]["amount_cents"] == 0 and not result["payment"]["automatic"]
    assert store.settle_manually(identity, status="void", amount="20", leg_results=[None, {"status": "void"}, None, None, None])
    assert len(store.evaluation_history(identity)["payments"]) == 4
    assert store.snapshot()["balances"]["combined"]["recorded_cents"] == 10000
    assert store.reconcile()["balanced"]


def test_retried_receipt_preserves_its_original_implicit_settlement_date(tmp_path):
    clock = [NOW]
    store = BetStore(tmp_path, now=lambda: clock[0])
    position = store.save_market_position({"platform": "kalshi", "title": "Tracked binary outcome", "side": "yes",
                                           "entry_price": "0.3", "quantity": "10", "placed_at": PLACED})
    identity = position["id"]
    assert store.settle_manually(identity, status="cashed_out", amount="7.20", method="sale")
    original = store.wager(identity)["payment"]
    clock[0] += timedelta(days=2)
    assert not store.settle_manually(identity, status="cashed_out", amount="7.20", method="sale")
    assert store.wager(identity)["payment"] == original
    assert len(store.evaluation_history(identity)["payments"]) == 1


def test_schema_v2_keeps_balance_unit_transactions_and_receipts(tmp_path):
    root = tmp_path / "legacy"
    path = root / "phase53" / "tracker.sqlite3"
    path.parent.mkdir(parents=True)
    at = PLACED.isoformat()
    with sqlite3.connect(path) as db:
        db.executescript(LEGACY_SCHEMA + UNIVERSAL_SCHEMA)
        db.execute("INSERT INTO platforms VALUES('fanduel','FanDuel','sportsbook')")
        db.execute("INSERT INTO bankroll VALUES(1,10000,?,'manual')", (at,))
        db.execute("INSERT INTO cash_events VALUES('tx','digest','deposit',NULL,NULL,3500,?,'','receipt')", (at,))
        db.execute("UPDATE configuration SET unit_cents=700")
        db.execute("INSERT INTO unit_history(at,unit_cents) VALUES(?,700)", (at,))
        db.execute("INSERT INTO wagers(id,platform,sport,kind,stake_cents,unit_cents,placed_at,note,fingerprint)"
                   " VALUES('saved','fanduel','NBA','single',1000,500,?,'keep','fingerprint')", (at,))
        db.execute("INSERT INTO wager_legs VALUES('saved',0,?)", (json.dumps({"sport": "NBA", "market": "moneyline",
                                                                            "operator": ">", "threshold": "0"}),))
        db.execute("INSERT INTO payments(wager_id,revision,amount_cents,status,settled_at,recorded_at,source,automatic)"
                   " VALUES('saved','original',1700,'won',?,?,'manual',0)", (at, at))
        db.execute("PRAGMA user_version=2")
        db.commit()
        backup = db.serialize()
    for store in (BetStore(root, now=lambda: NOW), BetStore(tmp_path / "restored", now=lambda: NOW)):
        if not store.path.exists():
            store.restore_bytes(backup)
        snapshot = store.snapshot()
        assert snapshot["settings"]["unit_cents"] == 700 and snapshot["unit_history"][0]["unit_cents"] == 700
        assert snapshot["transactions"][0]["id"] == "tx"
        assert {row["id"]: row["kind"] for row in snapshot["platforms"]}["kalshi"] == "prediction_market"
        assert store.wager("saved")["unit_cents"] == 500
        assert store.wager("saved")["payment"]["revision"] == "original"
        assert snapshot["balances"]["combined"]["recorded_cents"] == 14200
        assert store.reconcile()["balanced"]
        with sqlite3.connect(store.path) as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == DB_VERSION
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_schema_v2_keeps_custom_platforms_using_reserved_market_ids(tmp_path):
    store = BetStore(tmp_path, now=lambda: NOW)
    store.path.parent.mkdir(parents=True)
    original_platforms = [
        ("kalshi", "Existing Kalshi", "sportsbook"), ("kalshi-position", "Football Label", "pickem"),
        ("polymarket", "Existing Polymarket", "pickem"), ("other-market", "Other Sports", "sportsbook"),
    ]
    with sqlite3.connect(store.path) as db:
        db.executescript(LEGACY_SCHEMA + UNIVERSAL_SCHEMA)
        db.executemany("INSERT INTO platforms VALUES(?,?,?)", original_platforms)
        db.execute("INSERT INTO wagers(id,platform,sport,kind,stake_cents,unit_cents,placed_at,note,fingerprint)"
                   " VALUES('legacy','kalshi','NBA','single',1000,500,?,'saved','legacy')", (PLACED.isoformat(),))
        db.execute("INSERT INTO wager_legs VALUES('legacy',0,?)", (json.dumps(leg("NBA", "BOS")),))
        db.execute("PRAGMA user_version=2")
    platforms = {row["id"]: row for row in store.snapshot()["platforms"]}
    for key, name, kind in original_platforms:
        assert platforms[key] == {"id": key, "name": name, "kind": kind}
    for key in ("kalshi-position-2", "polymarket-position", "other-market-position"):
        assert platforms[key]["kind"] == "prediction_market"
        assert platforms[key]["name"].endswith(" (positions)")
    old = store.save_wager({"platform": "kalshi", "kind": "single", "placed_at": PLACED,
                            "stake": "11", "legs": [leg("NBA", "BOS")]}, wager_id="legacy")
    new = store.save_market_position({"platform": "kalshi-position-2", "title": "Outcome", "side": "yes",
                                      "entry_price": ".40", "quantity": "10", "placed_at": PLACED})
    assert old["platform"] == "kalshi" and old["stake_cents"] == 1100
    assert new["platform"] == "kalshi-position-2" and new["stake_cents"] == 400
    assert store.reconcile()["balanced"]
