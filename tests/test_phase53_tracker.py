"""Synthetic financial records and box fixtures. No live wagers or provider calls."""
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal
from io import BytesIO
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
from PIL import Image
import pytest

from src.phase1.storage import ParquetStore
from src.phase2.config import ServiceSettings
from src.phase42.advanced import TABLES
from src.phase53.analytics import calendar_summary, performance
from src.phase53.imports import csv_records, recognize
from src.phase53.parser import Resolver, local_hint, parse_text
from src.phase53.research import research_matches
from src.phase53.settlement import calculate_return, refresh_settlements
from src.phase53.store import BetStore


ZONE = ZoneInfo("America/Chicago")
PLACED = datetime(2026, 12, 19, 16, 0, tzinfo=ZONE)
TIP = PLACED + timedelta(hours=1)
FINAL = TIP + timedelta(hours=3)
OBSERVED = FINAL + timedelta(minutes=5)
GAME = "0022600390"
TEAMS = (1610612759, 1610612738)
WEMBY, TATUM = 1641705, 1628369


def fixture_schedule(tip=TIP, state="scheduled", gid=GAME):
    return {"game_id": gid, "home_team_id": TEAMS[0], "away_team_id": TEAMS[1], "status": state,
            "home_team": "SAN", "away_team": "BOS", "tipoff_at": tip.isoformat(), "season": "2026-27",
            "game_date": tip.date().isoformat(), "retrieved_at": PLACED.isoformat()}


def fixture_roster():
    return [{"player_id": WEMBY, "player_name": "Victor Wembanyama", "team_id": TEAMS[0], "roster": True},
            {"player_id": TATUM, "player_name": "Jayson Tatum", "team_id": TEAMS[1], "roster": True}]


def resolver(*, games=None, players=None):
    return Resolver(games or [fixture_schedule()], players or fixture_roster())


def setup_tracker(root, now=lambda: OBSERVED):
    store = BetStore(root, environment="simulation", now=now)
    store.configure(unit="5.00", zone="America/Chicago", spending_limit="20")
    store.open_account("chalkboard", "100", opened_at=PLACED - timedelta(days=1))
    store.open_account("fanduel", "0", opened_at=PLACED - timedelta(days=1))
    return store


def save_record(store, text="Chalkboard $5\nWemby 2+ Q1 points\nTatum over 15.5 points\n2.5x payout", **changes):
    parsed = parse_text(text, resolver(), now=PLACED)
    draft = parsed | {"placed_at": PLACED, "legs": [item["leg"] for item in parsed["entries"]]}
    assert all(leg["game_id"] == GAME for leg in draft["legs"])
    return store.save_wager(draft | changes)


def commit_final(root, *, at=OBSERVED, points=4, plays=True, revision="first",
                 player_total=22, no_player=False, remove_period=False):
    schedule = fixture_schedule(state="final") | {"retrieved_at": at.isoformat(), "completed_at": FINAL.isoformat(),
                                                "actual_tipoff_at": TIP.isoformat(), "overtime_periods": 0}
    values = []
    sequence = 0
    score = [0, 0]
    coords = {"game_id": GAME, "revision": revision, "retrieved_at": at.isoformat()}
    common = coords | {"source_kind": "official_cdn", "game_date": TIP.date().isoformat(),
                       "completed_at": FINAL.isoformat(), "source": "synthetic fixture"}

    def event(period, **keys):
        nonlocal sequence
        sequence += 1
        values.append(common | {"period": period, "event_id": sequence, "action_type": "other",
                                "is_field_goal": False, "free_throw": False, "clock_seconds": 30,
                                "score_home": score[0], "score_away": score[1]} | keys)

    def shooting(period, player, team, total):
        side = TEAMS.index(team)
        for i in range(total // 2):
            score[side] += 2
            event(period, player_id=player, team_id=team, action_type="2pt", is_field_goal=True, made=True,
                  shot_value=2)
        if total % 2:
            score[side] += 1
            event(period, player_id=player, team_id=team, action_type="freethrow", free_throw=True, made=True,
                  shot_value=1)

    for period in range(1, 5):
        event(period, action_type="period", sub_type="start")
        if period == 1:
            shooting(period, WEMBY, TEAMS[0], points)
        if period == 2:
            shooting(period, WEMBY, TEAMS[0], player_total - points)
        shooting(period, TATUM, TEAMS[1], 5)
        if not (remove_period and period == 1):
            event(period, action_type="period", sub_type="end", clock_seconds=0)
    players = [coords | {"player_id": WEMBY, "team_id": TEAMS[0], "pts": player_total, "played": not no_player},
               coords | {"player_id": TATUM, "team_id": TEAMS[1], "pts": 20, "played": True}]
    tables = {"games": pd.DataFrame([schedule]), "players": pd.DataFrame(players),
              "teams": pd.DataFrame([coords | {"team_id": team, "pts": value}
                                     for team, value in zip(TEAMS, score, strict=True)]),
              "box_versions": pd.DataFrame([coords])}
    if plays:
        tables[TABLES["events"]] = pd.DataFrame(values)
    ParquetStore(root).append(tables)


@pytest.mark.parametrize("line,expected", [
    ("Victor Wembanyama 2+ Q1 points", ("pts", "q1", ">=", "2")),
    ("Wemby 2+ first quarter points", ("pts", "q1", ">=", "2")),
    ("Victor wembenyama 2+ qrt1 pts", ("pts", "q1", ">=", "2")),
    ("Tatum under 8.5 rebounds", ("reb", "full_game", "<", "8.5")),
    ("NBA Spurs +5.5", ("spread", "full_game", ">", "5.5")),
    ("Boston first half moneyline", ("moneyline", "h1", ">", "0")),
    ("Boston team total over 110.5", ("team_total", "full_game", ">", "110.5")),
    ("Spurs vs Boston both teams 90+", ("both_teams_threshold", "full_game", ">=", "90")),
])
def test_parser_uses_verified_id_and_market(line, expected):
    entry, = parse_text(line, resolver(), now=PLACED)["entries"]
    leg = entry["leg"]
    assert (leg["market"], leg["period"], leg["operator"], leg["threshold"]) == expected
    assert not entry["issues"]
    assert leg["game_id"] == GAME


def test_parser_exposes_ambiguities_and_non_nba():
    second = fixture_schedule(tip=TIP + timedelta(hours=1), gid="0022600391")
    players = fixture_roster() + [{"player_id": 5, "player_name": "Ryan Tatum", "team_id": TEAMS[1]}]
    draft = parse_text("Tatum over 3.5 assists", resolver(games=[fixture_schedule(), second], players=players), now=PLACED)
    entry, = draft["entries"]
    assert len(entry["subjects"]) == 2 and len(entry["games"]) == 2
    assert "player_id" not in entry["leg"] and "game_id" not in entry["leg"]
    custom = parse_text("NFL\nChicago Bears moneyline", resolver(), now=PLACED)["entries"][0]
    assert custom["leg"]["manual"] and custom["leg"]["sport"] == "NFL"
    entry["games"][1]["event_date"] = "2026-12-20"

    def reply(model, messages, schema, **limits):
        assert limits["max_tokens"] == 90 and model == "qwen3:8b"
        return {"choice": schema["properties"]["choice"]["enum"][0]}, {}

    assert local_hint(entry, client=SimpleNamespace(chat=reply)) is not None
    assert local_hint(entry, client=SimpleNamespace(chat=lambda *_args, **_kwargs: ({"choice": "Invented game"}, {}))) is None
    assert "game_id" not in entry["leg"]


def test_complete_cash_lifecycle_with_period_data_and_restart(tmp_path):
    store = setup_tracker(tmp_path)
    wager = save_record(store, import_hash="d" * 64)
    assert store.import_exists("d" * 64)
    with pytest.raises(ValueError, match="already recorded"):
        save_record(store, import_hash="d" * 64)
    before = store.snapshot()["balances"]["combined"]
    assert before["available_cents"] == 9500 and before["recorded_cents"] == 10000
    commit_final(tmp_path, plays=False)
    at = OBSERVED + timedelta(minutes=1)
    after = OBSERVED + timedelta(minutes=15)
    worker = SimpleNamespace(phase1=SimpleNamespace(root=tmp_path), environment="simulation")
    assert refresh_settlements(worker, ParquetStore(tmp_path).view(), at)["updated"] == 1
    first = store.wager(wager["id"])
    assert first["evaluation"]["status"] == "partially_settled"
    assert first["evaluation"]["legs"][0]["reason"] == "complete_period_evidence_unavailable"
    assert first["payment"] is None
    commit_final(tmp_path, at=after, revision="period", points=4)
    assert refresh_settlements(worker, ParquetStore(tmp_path).view(), after)["updated"] == 1
    actual = store.wager(wager["id"])
    assert actual["evaluation"]["status"] == "won"
    assert actual["evaluation"]["legs"][0]["actual_value"] == "4"
    assert actual["evaluation"]["legs"][0]["source"] == "verified_period_play_by_play"
    assert actual["legs"] == wager["legs"] and actual["payment"] is None
    store.record_return(wager["id"], "11.00", status="won", settled_at=FINAL)
    assert not store.record_return(wager["id"], "11", status="won", settled_at=FINAL)
    restart = BetStore(tmp_path, now=lambda: after, environment="simulation")
    assert restart.wager(wager["id"])["payment"]["amount_cents"] == 1100
    assert restart.snapshot()["balances"]["combined"]["recorded_cents"] == 10600
    day = calendar_summary(restart.snapshot(), 2026, 12)["days"][FINAL.date().isoformat()]
    assert day["pnl_cents"] == 600 and day["pnl_units"] == Decimal("1.2") and day["settled"] == 1
    assert refresh_settlements(worker, ParquetStore(tmp_path).view(), after)["updated"] == 0
    assert len(restart.evaluation_history(wager["id"])["payments"]) == 1


def test_box_correction_updates_automatic_return_only_once(tmp_path):
    at = OBSERVED + timedelta(hours=2)
    store = setup_tracker(tmp_path, now=lambda: at)
    wager = save_record(store, "NBA Spurs ML", platform="fanduel", stake="5", odds="+120",
                        payout_terms={"confirmed": True})
    worker = SimpleNamespace(phase1=SimpleNamespace(root=tmp_path), environment="simulation")
    commit_final(tmp_path)
    assert refresh_settlements(worker, ParquetStore(tmp_path).view(), at)["updated"] == 1
    assert store.wager(wager["id"])["payment"]["amount_cents"] == 1100
    commit_final(tmp_path, at=at, revision="changed", points=4, player_total=18)
    assert refresh_settlements(worker, ParquetStore(tmp_path).view(), at)["updated"] == 1
    assert store.wager(wager["id"])["payment"]["amount_cents"] == 0
    assert refresh_settlements(worker, ParquetStore(tmp_path).view(), at)["updated"] == 0
    store.record_return(wager["id"], "7", status="cashed_out", settled_at=FINAL)
    commit_final(tmp_path, at=at + timedelta(minutes=1), revision="third")
    assert refresh_settlements(worker, ParquetStore(tmp_path).view(), at + timedelta(minutes=1))["updated"] == 1
    assert store.wager(wager["id"])["payment"]["amount_cents"] == 700
    assert len(store.evaluation_history(wager["id"])["payments"]) == 3


def test_credits_transfers_history_cashout_and_boundary(tmp_path):
    store = setup_tracker(tmp_path, now=lambda: datetime(2027, 1, 2, tzinfo=ZONE))
    january = datetime(2027, 1, 1, 5, 59, tzinfo=ZoneInfo("UTC"))
    wager = save_record(store, "NBA Spurs ML", platform="fanduel", stake="5")
    p = store.cash_transaction("deposit", "fanduel", 15, at=PLACED, reference="fixture")
    assert p == store.cash_transaction("deposit", "fanduel", 15, at=PLACED, reference="fixture")
    store.cash_transaction("transfer", "chalkboard", 20, to_platform="fanduel", at=PLACED)
    store.cash_transaction("withdrawal", "fanduel", 10, at=PLACED)
    store.cash_transaction("promo_credit", "fanduel", 8, at=PLACED)
    store.configure(unit="10")
    store.record_return(wager["id"], "2.50", status="cashed_out", settled_at=january)
    data = store.snapshot()
    b = data["balances"]["combined"]
    assert b["net_profit_cents"] == -250 and b["profit_units"] == Decimal("-.5")
    assert b["recorded_cents"] == 10250 and b["promotion_cents"] == 800
    assert b["transfers_in_cents"] == b["transfers_out_cents"] == 2000
    assert calendar_summary(data, 2026, 12, date_basis="settlement")["days"]["2026-12-31"]["pnl_cents"] == -250
    assert calendar_summary(data, 2027, 1, date_basis="settlement")["total"]["settled"] == 0
    performance_summary = performance(data, now=store.now())
    assert performance_summary["max_drawdown_cents"] == 250
    assert performance_summary["groups"]["research"]["Independent recorded wagers"]["settled"] == 1


@pytest.mark.parametrize("kind,terms,statuses,payout", [
    ("single", {"confirmed": True, "push_returns_stake": True}, ["push"], "5"),
    ("single", {"confirmed": True, "void_returns_stake": True}, ["void"], "5"),
    ("single", {"confirmed": True}, ["void"], None),
    ("parlay", {"confirmed": True}, ["push", "won"], None),
    ("single", {"confirmed": True}, ["lost"], "0"),
    ("pickem", {"confirmed": True, "all_or_nothing": True}, ["won", "won"], "12.50"),
    ("pickem", {"confirmed": True, "returns_by_hits": {"1": "1.2"}}, ["won", "lost"], "6"),
    ("pickem", {"confirmed": True, "returns_by_hits": {"1": "1.2"}}, ["won", "void"], None),
])
def test_confirmed_ticket_rules_and_unknown_variants(kind, terms, statuses, payout):
    wager = {"kind": kind, "stake_cents": 500, "odds": "+150", "multiplier": "2.50", "payout_terms": terms}
    output = calculate_return(wager, [{"status": status} for status in statuses], settled_at=FINAL)
    assert (output["amount"] if output else None) == (Decimal(payout) if payout is not None else None)


@pytest.mark.parametrize("odds,multiplier,total", [("-600", None, "0.04"), (None, "2.5", "0.08")])
def test_sportsbook_settlement_uses_the_exact_payout_rounding(odds, multiplier, total):
    wager = {"kind": "single", "stake_cents": 3, "odds": odds, "multiplier": multiplier,
             "payout_terms": {"confirmed": True}, "potential_total_cents": 500}
    output = calculate_return(wager, [{"status": "won"}], settled_at=FINAL)
    assert output["amount"] == Decimal(total)


def test_backup_restore_deletion_and_exact_research_link(tmp_path):
    store = setup_tracker(tmp_path / "original")
    wager = save_record(store, "Tatum over 15.5 points", platform="fanduel", stake="5")
    archive = SimpleNamespace(publications=lambda: [("run", {"published_at": PLACED.isoformat(), "forecasts": [
        {"id": "matching", "probability": .47, "legs": [{"game_id": GAME, "stat": "pts", "threshold": 15.5,
         "market_type": "player_prop", "player_id": TATUM, "operator": ">"}]},
        {"id": "wrong-period", "probability": .47, "legs": [{"game_id": GAME, "stat": "pts", "threshold": 15.5,
         "market_type": "player_prop", "player_id": TATUM, "operator": ">=", "period": "q1"}]},
    ]})])
    link, = research_matches(archive, wager)
    assert link["exact_wager"] and link["forecast_id"] == "matching"
    store.set_research_link(wager["id"], link)
    target = BetStore(tmp_path / "restored", environment="simulation", now=lambda: OBSERVED)
    target.restore_bytes(store.backup_bytes())
    assert target.wager(wager["id"])["research_link"] == link
    assert "matching" in target.export_json() and "matching" in target.export_csv()
    assert target.delete_wager(wager["id"]) and not target.wagers()
    assert store.wagers() and not (tmp_path / "restored" / "phase5").exists()


def test_csv_import_and_reconciliation_keep_verification_and_cash_separate(tmp_path):
    original = setup_tracker(tmp_path / "original")
    wager = save_record(original, "NBA Spurs ML", platform="fanduel", stake="5")
    original.record_return(wager["id"], "11", status="won", settled_at=FINAL)
    copied = setup_tracker(tmp_path / "imported")
    records = csv_records(original.export_csv().encode())
    assert copied.import_wagers(records) == {"imported": 1, "duplicates": 0}
    assert copied.import_wagers(records) == {"imported": 0, "duplicates": 1}
    imported, = copied.wagers()
    assert imported["payment"] is None and imported["legs"] == wager["legs"]
    copied.record_manual_leg(imported["id"], 0, status="won", actual="2")
    manual = copied.wager(imported["id"])
    assert manual["evaluation"]["legs"][0]["source"] == "user_reported_manual_condition"
    assert manual["payment"] is None and copied.reconcile()["balanced"]


def test_calibration_never_fits_on_results_observed_after_a_forecast():
    from src.phase53.calibration import analyze_archive

    later = PLACED + timedelta(days=15)
    cases = []
    for index in range(12):
        day = PLACED + timedelta(days=index)
        cases.append({"id": str(index), "published_at": day.isoformat(), "status": "lost", "game_days": [str(day.date())],
                      "evaluated_at": later.isoformat(), "original": {"probability": .5, "legs": [{"game_id": str(index)}]},
                      "grade": {"legs": [{"observed_at": later.isoformat()}]}})
    audit = analyze_archive({"sessions": [{"combinations": cases}]})
    assert audit["archive"]["n"] == 12 and audit["matched_shadow"]["original"]["n"] == 0


def test_ocr_fingerprint_is_stable_and_unconfirmed(monkeypatch):
    monkeypatch.setattr("src.phase53.imports.shutil.which", lambda name: None)
    content = BytesIO()
    Image.new("RGB", (90, 90), "white").save(content, format="PNG")
    result = recognize(content.getvalue())
    assert "manually" in result["warning"] and len(result["fingerprint"]) == 64
    assert recognize(content.getvalue())["fingerprint"] == result["fingerprint"]


def test_main_navigation_tracker_empty_app(tmp_path):
    from streamlit.testing.v1 import AppTest

    code = f"""
from src.court.app import render_app
from src.phase2.config import ServiceSettings
from dataclasses import replace
render_app(replace(ServiceSettings.load(root={str(tmp_path)!r}), environment='simulation'), now={PLACED.isoformat()!r})
"""
    app = AppTest.from_string(code)
    app.query_params["view"] = "bet-tracker"
    app.query_params["tab"] = "quick"
    app.run()
    assert not app.exception
    assert any(widget.label == "Quick Add Bet" for widget in app.text_area)
    app.query_params["tab"] = "performance"
    app.run()
    assert not app.exception
    assert any(widget.value == "Personal Performance" for widget in app.subheader)
    assert not (tmp_path / "phase53").exists()


def test_redesigned_quick_add_and_actual_return(tmp_path):
    from streamlit.testing.v1 import AppTest

    store = setup_tracker(tmp_path, now=lambda: OBSERVED)
    commit = {"games": pd.DataFrame([fixture_schedule()]),
              "rosters": pd.DataFrame(fixture_roster()).assign(retrieved_at=PLACED.isoformat())}
    ParquetStore(tmp_path).append(commit)
    code = f"""
import streamlit as st
from src.court.app import render_app
from src.phase2.config import ServiceSettings
from dataclasses import replace
render_app(replace(ServiceSettings.load(root={str(tmp_path)!r}), environment='simulation'),
           now=st.session_state.get('test_clock', {PLACED.isoformat()!r}))
"""
    app = AppTest.from_string(code)
    app.query_params["view"] = "bet-tracker"
    app.query_params["tab"] = "quick"
    app.run()
    next(item for item in app.text_area if item.label == "Quick Add Bet").set_value("FanDuel $20 Wemby 2+ Q1 points @ +150")
    next(item for item in app.button if item.label == "Review bet").click().run()
    assert not app.exception
    markup = " ".join(item.proto.body for item in app.get("html"))
    assert "$50.00" in markup and "+$30.00" in markup
    next(item for item in app.button if item.label == "Save bet").click().run()
    assert not app.exception
    wager, = store.wagers()
    assert wager["stake_cents"] == 2000 and wager["legs"][0]["period"] == "q1" and wager["payment"] is None
    app.session_state["test_clock"] = OBSERVED.isoformat()
    app.run()
    next(item for item in app.text_input if item.label == "Total returned").set_value("37.50")
    next(item for item in app.button if item.label == "Settle Bet").click().run()
    assert not app.exception
    assert store.wager(wager["id"])["payment"]["amount_cents"] == 3750
    assert store.snapshot()["balances"]["combined"]["net_profit_cents"] == 1750


def test_normal_report_worker_checks_a_personal_tracker_after_restart(tmp_path, monkeypatch):
    from src.phase43.reports import ReportWorker

    historical = setup_tracker(tmp_path)
    wager = save_record(historical, "NBA Spurs ML", platform="fanduel", stake="5", odds="+120",
                        payout_terms={"confirmed": True})
    commit_final(tmp_path)
    settings = replace(ServiceSettings.load(root=tmp_path), environment="simulation")
    for hook in ("src.phase45.store.refresh", "src.phase45.claims.grade_claims", "src.phase43.reports.write_report",
                 "src.phase46.registry.refresh_registry", "src.phase5.settlement.refresh_settlements"):
        monkeypatch.setattr(hook, lambda *args, **kwargs: None)
    worker = ReportWorker(settings)
    worker.errors_due = False
    try:
        worker.poll(OBSERVED)
        worker.pending.result(timeout=10)
    finally:
        worker.close()
    assert historical.wager(wager["id"])["payment"]["amount_cents"] == 1100


def test_report_worker_grades_new_nba_box_without_an_intelligence_slate(tmp_path):
    from src.phase43.reports import ReportWorker

    store = setup_tracker(tmp_path)
    wager = save_record(store, "NBA Spurs ML", platform="fanduel", stake="5", odds="+120",
                        payout_terms={"confirmed": True})
    settings = replace(ServiceSettings.load(root=tmp_path), environment="simulation")
    worker = ReportWorker(settings)
    worker.errors_due = False
    try:
        worker.poll(PLACED, network=False)
        worker.pending.result(timeout=10)
        assert store.wager(wager["id"])["payment"] is None
        worker.poll(PLACED + timedelta(minutes=1), network=False)
        if worker.pending:
            worker.pending.result(timeout=10)
            worker.poll(PLACED + timedelta(minutes=2), network=False)
        assert worker.pending is None

        commit_final(tmp_path)
        worker.poll(OBSERVED, network=False)
        worker.pending.result(timeout=10)
        assert store.wager(wager["id"])["payment"]["amount_cents"] == 1100
    finally:
        worker.close()


def test_worker_recovers_a_missed_external_final_after_restart(tmp_path, monkeypatch):
    from src.phase43.reports import ReportWorker
    from test_phase53_external_results import football

    settings = ServiceSettings.load(root=tmp_path)
    bet = BetStore(tmp_path, environment="production", now=lambda: OBSERVED)
    wager = bet.save_wager({"platform": "fanduel", "kind": "single", "stake": "10", "odds": "+140",
                            "payout_terms": {"confirmed": True}, "placed_at": PLACED,
                            "legs": [{"sport": "NFL", "team": "Kansas City Chiefs", "market": "moneyline",
                                      "event_date": PLACED.date().isoformat(), "operator": ">", "threshold": "0"}]})
    calls = []

    def transport(url, params):
        calls.append((url, params))
        return {"events": [football()]}

    monkeypatch.setattr("src.phase53.sports_results._transport", transport)
    monkeypatch.setattr("src.phase53.sports_media.cache_media", lambda *_args: 0)
    monkeypatch.setattr("src.phase53.settlement.utc_now", lambda: OBSERVED)
    for network in (False, True, True):
        worker = ReportWorker(settings)
        worker.errors_due = False
        try:
            worker.poll(OBSERVED, network=network)
            worker.pending.result(timeout=10)
        finally:
            worker.close()
        if not network:
            assert bet.wager(wager["id"])["payment"] is None and not calls
    assert len(calls) == 1
    assert bet.wager(wager["id"])["payment"]["amount_cents"] == 2400
    assert len(bet.evaluation_history(wager["id"])["payments"]) == 1


@pytest.mark.parametrize("nba_wins", [True, False])
def test_mixed_ticket_waits_for_all_finals_and_keeps_manual_return(tmp_path, nba_wins):
    from test_phase53_external_results import LIVE, football

    verification_time = [OBSERVED]
    store = setup_tracker(tmp_path, now=lambda: verification_time[0])
    draft = parse_text(f"NBA Wemby {'over' if nba_wins else 'under'} 19.5 points\n"
                       "NFL Kansas City Chiefs moneyline 2026-12-19", resolver(), now=PLACED)
    wager = store.save_wager({"platform": "fanduel", "kind": "parlay", "stake": "10", "odds": "+180",
                              "payout_terms": {"confirmed": True}, "placed_at": PLACED,
                              "legs": [entry["leg"] for entry in draft["entries"]]})
    assert wager["sport"] == "MIXED"
    assert [leg["sport"] for leg in wager["legs"]] == ["NBA", "NFL"]
    commit_final(tmp_path)
    view = ParquetStore(tmp_path).view()
    settings = replace(ServiceSettings.load(root=tmp_path), environment="simulation")
    calls = []

    def supply(data):
        def transport(url, params):
            calls.append((url, params))
            return {"events": [data]}
        return transport

    result = refresh_settlements(settings, view, verification_time[0], store=store, refresh_external=True,
                                 external_transport=supply(football(status=LIVE)))
    assert result == {"checked": 1, "updated": 1, "external_requests": 1}
    partial = store.wager(wager["id"])
    assert partial["evaluation"]["status"] == "partially_settled"
    assert [leg["status"] for leg in partial["evaluation"]["legs"]] == ["won" if nba_wins else "lost", "open"]
    assert partial["payment"] is None and store.snapshot()["balances"]["combined"]["pending_stake_cents"] == 1000

    verification_time[0] += timedelta(minutes=35)
    again = BetStore(tmp_path, now=lambda: verification_time[0], environment="simulation")
    final = refresh_settlements(settings, view, verification_time[0], store=again, refresh_external=True,
                                external_transport=supply(football()))
    assert final["external_requests"] == 1 and len(calls) == 2
    finished = again.wager(wager["id"])
    assert finished["evaluation"]["legs"][1]["source"] == "espn_verified_final"
    assert finished["payment"]["amount_cents"] == (2800 if nba_wins else 0)
    recovery = refresh_settlements(settings, view, verification_time[0], store=again)
    assert recovery == {"checked": 1, "updated": 0, "external_requests": 0}
    assert len(again.evaluation_history(wager["id"])["payments"]) == 1

    assert again.settle_manually(wager["id"], status="cashed_out", amount="13.25",
                                 leg_results=[None, {"status": "void"}])
    assert not again.settle_manually(wager["id"], status="cashed_out", amount="13.25",
                                     leg_results=[None, {"status": "void"}])
    verification_time[0] += timedelta(hours=5)
    refresh_settlements(settings, view, verification_time[0], store=again, refresh_external=True,
                        external_transport=supply(football(7, 17)))
    corrected = again.wager(wager["id"])
    assert corrected["manual_status"] == "cashed_out" and corrected["payment"]["amount_cents"] == 1325
    assert corrected["evaluation"]["legs"][1]["status"] == "void"
    assert corrected["evaluation"]["legs"][1]["verified_check"]["status"] == "lost"
    assert len(again.evaluation_history(wager["id"])["payments"]) == 2
    balance = again.snapshot()["balances"]["combined"]
    assert balance["available_cents"] == balance["recorded_cents"] == 10325
    assert balance["net_profit_cents"] == 325 and balance["profit_units"] == Decimal("0.65")
