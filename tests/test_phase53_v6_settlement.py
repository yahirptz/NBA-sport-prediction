"""Scope, result evidence, and cash invariants for manual tracker refreshes."""

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pandas as pd

from src.phase1.storage import ParquetStore
from src.phase2.config import ServiceSettings
from src.phase53.analytics import calendar_summary
from src.phase53.parser import parse_text
from src.phase53.settlement import refresh_settlements
from src.phase53.sports_results import collect_external_results
from test_phase53_external_results import LIVE, NOW, football, leg
from test_phase53_tracker import OBSERVED, PLACED, commit_final, resolver, save_record, setup_tracker


def _ticket(store, event_id):
    return store.save_wager({"platform": "fanduel", "kind": "single", "stake": "10",
                             "placed_at": PLACED, "odds": "+140", "payout_terms": {"confirmed": True},
                             "legs": [leg(event_id=event_id)]})


def _check(root):
    return replace(ServiceSettings.load(root=root), environment="simulation"), ParquetStore(root).view()


def test_check_results_targets_only_selected_wagers_and_reuses_verified_finals(tmp_path):
    clock = [OBSERVED]
    store = setup_tracker(tmp_path, now=lambda: clock[0])
    selected, unselected = [_ticket(store, str(event)) for event in (401, 402)]
    assert store.settle_manually(unselected["id"], status="lost")
    still_pending = _ticket(store, "403")
    settings, view = _check(tmp_path)
    calls = []

    def transport(_url, params):
        calls.append(params["event"])
        return {"header": football(match_id=params["event"])}

    check = refresh_settlements(settings, view, clock[0], store=store, refresh_external=True, external_transport=transport,
                                wager_ids=[selected["id"], selected["id"]])
    assert check == {"checked": 1, "updated": 1, "external_requests": 1}
    assert calls == ["401"]
    graded = store.wager(selected["id"])["evaluation"]["legs"][0]
    assert graded["scoreline"] == "Kansas City Chiefs 27 · Denver Broncos 17"
    assert graded["actual_value"] == "10"
    assert store.wager(still_pending["id"])["evaluation"] is None

    clock[0] += timedelta(hours=5)
    repeat = refresh_settlements(settings, view, clock[0], store=store, refresh_external=True,
                                 external_transport=transport, wager_ids=selected["id"])
    assert repeat == {"checked": 1, "updated": 0, "external_requests": 0}
    assert calls == ["401"]

    all_pending = refresh_settlements(settings, view, clock[0], store=store, refresh_external=True,
                                      external_transport=transport, pending_only=True)
    assert all_pending == {"checked": 1, "updated": 1, "external_requests": 1}
    assert calls == ["401", "403"]
    assert store.wager(unselected["id"])["evaluation"] is None
    assert store.wager(unselected["id"])["payment"]["amount_cents"] == 0
    assert len(store.evaluation_history(selected["id"])["payments"]) == 1
    assert store.reconcile()["balanced"]


def test_partial_scoreboard_refresh_preserves_earlier_completed_game(tmp_path):
    selection = leg(opponent_name="Broncos")
    previous, first = collect_external_results(tmp_path, [selection], NOW,
                                               transport=lambda *_: {"events": [football()]})
    assert first == 1 and previous[0]["status"] == "won"

    omitted = football(match_id="402", status=LIVE)
    omitted["competitions"][0]["competitors"][0]["team"] = {"id": "99", "displayName": "Buffalo Bills"}
    later, count = collect_external_results(tmp_path, [selection], NOW + timedelta(hours=5),
                                            transport=lambda *_: {"events": [omitted]})
    assert count == 1 and later == previous


def test_unchanged_auto_return_is_not_reposted_when_evidence_changes(tmp_path):
    clock = [OBSERVED]
    store = setup_tracker(tmp_path, now=lambda: clock[0])
    wager = _ticket(store, "401")
    settings, view = _check(tmp_path)

    def transport(_url, params):
        result = football(match_id=params["event"])
        if clock[0] > OBSERVED:
            result["competitions"][0]["competitors"][0]["team"]["displayName"] = "Kansas City Chiefs Football"
        return {"header": result}

    for _ in range(2):
        assert refresh_settlements(settings, view, clock[0], store=store,
                                   refresh_external=True, external_transport=transport)["updated"] == 1
        clock[0] += timedelta(hours=5)
    history = store.evaluation_history(wager["id"])
    assert len(history["evaluations"]) == 2
    assert len(history["payments"]) == 1
    assert history["payments"][0]["amount_cents"] == 2400
    assert store.reconcile()["balanced"]


def test_nba_team_scores_are_independent_of_a_missing_player_box(tmp_path):
    store = setup_tracker(tmp_path)
    wager = save_record(store, "NBA Spurs ML\nNBA Wemby over 19.5 points",
                        platform="fanduel", stake="5", odds="+120")
    commit_final(tmp_path)
    settings, view = _check(tmp_path)
    team_only = SimpleNamespace(read=lambda table: pd.DataFrame() if table == "players" else view.read(table))
    report = refresh_settlements(settings, team_only, OBSERVED, store=store, wager_ids=wager["id"])
    assert report == {"checked": 1, "updated": 1, "external_requests": 0}
    team, player = store.wager(wager["id"])["evaluation"]["legs"]
    assert team["status"] == "won" and team["scoreline"] == "SAN 22 · BOS 20"
    assert player["status"] == "pending_verification"
    assert player["reason"] == "matching_box_player_unavailable"
    assert "actual_value" not in player


def test_twelve_mixed_legs_grade_once_from_cached_games_at_original_price(tmp_path):
    late = OBSERVED + timedelta(hours=5)
    store = setup_tracker(tmp_path, now=lambda: late)
    expressions = (
        "NBA Spurs ML",
        "NBA Spurs +1.5",
        "Spurs vs Boston over 39.5 total points",
        "NBA Spurs team total over 21.5",
        "Wemby over 19.5 points",
        "Tatum over 19.5 points",
    )
    draft = parse_text("\n".join(expressions), resolver(), now=PLACED)
    assert not any(entry["issues"] for entry in draft["entries"])
    nba = [entry["leg"] for entry in draft["entries"]]
    nfl = [
        leg(event_id="401"),
        leg("NFL", "spread", event_id="401", threshold="-2.5"),
        leg("NFL", "game_total", event_id="401", threshold="42.5"),
        leg("NFL", "team_total", event_id="401", threshold="25.5"),
        leg("NFL", "game_total", event_id="401", operator="<", threshold="46"),
        leg("NFL", "spread", event_id="401", threshold="10.5") | {"team": "Broncos"},
    ]
    wager = store.save_wager({"platform": "fanduel", "kind": "parlay", "stake": "10", "placed_at": PLACED,
                             "odds": "4.60", "payout_terms": {"confirmed": True}, "legs": nba + nfl})
    commit_final(tmp_path)
    settings, view = _check(tmp_path)
    calls = []

    def transport(_url, params):
        calls.append(params["event"])
        return {"header": football(match_id=params["event"])}

    check = refresh_settlements(settings, view, late, store=store, refresh_external=True, external_transport=transport,
                                wager_ids=wager["id"])
    assert check == {"checked": 1, "updated": 1, "external_requests": 1}
    assert calls == ["401"]
    reopened = setup_tracker(tmp_path, now=lambda: late)
    saved = reopened.wager(wager["id"])
    assert [entry["status"] for entry in saved["evaluation"]["legs"]] == ["won"] * 12
    assert saved["payment"]["amount_cents"] == 4600
    assert calendar_summary(reopened.snapshot(), 2026, 12)["days"]["2026-12-19"]["pnl_cents"] == 3600
    assert calendar_summary(reopened.snapshot(), 2026, 12, date_basis="settlement")["days"]["2026-12-20"]["pnl_cents"] == 3600
    assert reopened.snapshot()["balances"]["combined"]["recorded_cents"] == 13600
    assert len(reopened.evaluation_history(wager["id"])["payments"]) == 1
    assert reopened.reconcile()["balanced"]
