"""Exercise prospective immutability, simulated isolation, and final outcomes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from src.phase4.paper import PaperLedger


TIP = datetime(2026, 12, 4, 1, tzinfo=timezone.utc)


class Clock:
    def __init__(self):
        self.value = TIP - timedelta(minutes=5)

    def __call__(self):
        return self.value


def game(status="scheduled", tip=TIP, **fields):
    return {"game_id": "0022600001", "tipoff_at": tip, "status": status, **fields}


def pick(player=7, **fields):
    return {
        "player_id": player, "team_id": 10, "opponent_id": 11, "probability": .5, "model_version": "v1",
        "legs": [{"stat": "pts", "operator": ">", "threshold": 20},
                 {"statistic": "ast", "operator": ">=", "line": 5}],
        **fields,
    }


def box(player=7, **fields):
    return {"game_id": game()["game_id"], "player_id": player, "team_id": 10,
            "played": True, "pts": 25, "ast": 5, **fields}


def quote(selection, **fields):
    return {
        "quote_id": "quote-1", "game_id": game()["game_id"], "provider": "provider", "sportsbook": "example",
        "player_id": selection["player_id"], "team_id": 10, "opponent_id": 11, "legs": selection["legs"],
        "source_kind": "provider", "verified_actual": True, "status": "active", "decimal_odds": 3.5,
        "published_at": TIP - timedelta(minutes=7), "retrieved_at": TIP - timedelta(minutes=6), "tipoff_at": TIP,
        "settlement_rules": {"rule_id": "example-house-rules", "push_policy": "all_or_nothing"},
        **fields,
    }


def test_pregame_save_is_atomic_immutable_and_isolated(tmp_path):
    clock = Clock()
    production = PaperLedger(tmp_path, now=clock)
    simulated = PaperLedger(tmp_path, now=clock, environment="simulation")
    selection = pick()
    cutoff = clock()

    def save():
        return production.save_final(game(), [selection], cutoff_at=cutoff, audit={"other_candidates": 3})

    with ThreadPoolExecutor(max_workers=4) as executor:
        snapshots = list(executor.map(lambda _: save(), range(4)))
    assert len({item["id"] for item in snapshots}) == 1
    assert production.pending_game_ids() == [game()["game_id"]]
    assert simulated.records() == []
    assert not production.records()[0].get("quote")
    assert production.audit()[-1]["details"]["analysis"] == {"other_candidates": 3}
    with pytest.raises(ValueError, match="immutable"):
        production.save_final(game(), [selection | {"probability": .8}], cutoff_at=cutoff)
    with pytest.raises(ValueError, match="Simulated selections"):
        production.save_final(game(), [pick(environment="simulation")], cutoff_at=cutoff)
    simulated.save_final(game(), [selection], cutoff_at=cutoff)
    assert not simulated.records()[0]["genuine_prospective"]
    clock.value = TIP
    assert save()["id"] == snapshots[0]["id"]
    assert production.games()[0]["lifecycle"] == "locked"
    assert production.records()[0]["probability"] == .5


def test_deadline_and_canceled_or_rescheduled_selection(tmp_path):
    clock = Clock()
    ledger = PaperLedger(tmp_path, now=clock)
    cutoff = clock()
    with pytest.raises(ValueError, match="window is closed"):
        ledger.save_final(game(), [pick()], cutoff_at=cutoff - timedelta(seconds=1), deadline=cutoff)
    assert ledger.games()[0]["lifecycle"] == "missed"
    revised_tipoff = TIP + timedelta(days=1)
    assert ledger.sync_game(game("postponed"))["lifecycle"] == "postponed"
    new_game = game(tip=revised_tipoff)
    first = ledger.save_final(new_game, [pick()], cutoff_at=cutoff)
    assert first["selection_count"] == 1
    rescheduled_tipoff = revised_tipoff + timedelta(days=1)
    ledger.sync_game(game("postponed", tip=rescheduled_tipoff))
    assert ledger.sync_game(game(tip=rescheduled_tipoff))["lifecycle"] == "pending"
    assert ledger.records()[0]["evaluation_status"] == "void"
    assert ledger.records()[0]["reason"] == "rescheduled"
    second = ledger.save_final(game(tip=rescheduled_tipoff), [pick(probability=.8)], cutoff_at=cutoff)
    assert second["id"] != first["id"]
    ledger.sync_game(game("canceled", tip=rescheduled_tipoff))
    assert [row["reason"] for row in ledger.records()] == ["rescheduled", "canceled"]
    assert not ledger.pending_game_ids()


def test_early_actual_tip_invalidates_games_without_rewriting_prices(tmp_path):
    clock = Clock()
    ledger = PaperLedger(tmp_path, now=clock)
    selected = pick()
    ledger.save_final(game(), [selected | {"quote": quote(selected)}], cutoff_at=clock())
    clock.value = TIP + timedelta(minutes=155)
    final = game("final", actual_tipoff_at=TIP - timedelta(minutes=10))
    assert ledger.settle(final, "r1", [box()]) == 0
    event = ledger.records()[0]
    assert event["reason"] == "prediction_after_actual_tipoff"
    assert not event["genuine_prospective"]
    assert event["quote"]["decimal_odds"] == 3.5
    assert event["paper_net_units"] is None


def test_rescheduled_game_first_seen_after_completion_preserves_original_void(tmp_path):
    clock = Clock()
    ledger = PaperLedger(tmp_path, now=clock)
    ledger.save_final(game(), [pick()], cutoff_at=clock())
    ledger.sync_game(game("postponed"))
    rescheduled = TIP + timedelta(days=1)
    clock.value = rescheduled + timedelta(hours=3)
    final = game("final", tip=rescheduled, actual_tipoff_at=rescheduled)
    assert ledger.settle(final, "r1", [box()]) == 0
    assert ledger.games()[0]["lifecycle"] == "missed"
    record = ledger.records()[0]
    assert record["reason"] == "rescheduled"
    assert record["evaluation_status"] == "void"
    assert record["joint_hit"] is None


def test_revisions_pushes_dnp_and_quotes_with_calibration(tmp_path):
    clock = Clock()
    ledger = PaperLedger(tmp_path, now=clock)
    first = pick()
    shadow = pick(mode="shadow", model_version="challenger", probability=.6)
    other, absent, missing = pick(8), pick(9), pick(10)
    selections = [
        first | {"quote": quote(first)},
        other | {"quote": quote(other, settlement_rules={})},
        absent | {"quote": quote(absent, published_at=TIP - timedelta(hours=2))}, missing, shadow,
    ]
    ledger.save_final(game(), selections, cutoff_at=clock())
    clock.value = TIP + timedelta(minutes=160)
    revision1 = [box(), box(8, pts=20), box(9, played=False)]
    assert ledger.settle(game("final"), {"revision": "r1", "retrieved_at": clock()}, revision1) == 5
    assert ledger.settle(game("final"), "r1", revision1) == 0
    by_player = {row["player_id"]: row for row in ledger.records(mode="paper")}
    assert by_player[7]["evaluation_status"] == "won" and by_player[7]["paper_net_units"] == 2.5
    assert by_player[8]["evaluation_status"] == "push" and by_player[8]["joint_hit"] == 0
    assert by_player[8]["settlement_status"] == "unsupported"
    assert by_player[9]["evaluation_status"] == "void" and by_player[9]["joint_hit"] is None
    assert by_player[10]["evaluation_status"] == "unresolved"
    assert ledger.paired_evidence("challenger", "v1")[0]["outcome"] == 1
    summary = ledger.summary(include_breakdowns=True)
    assert summary["total_selections"] == 4
    assert summary["scored_selections"] == 2
    assert summary["joint_brier_score"] == .25
    assert summary["scored_player_game_clusters"] == 2
    assert summary["scored_game_clusters"] == 1
    assert summary["breakdowns"]["leg_count"]["2"]["total_selections"] == 4
    assert summary["theoretical_net_units"] == 2.5
    clock.value += timedelta(minutes=10)
    assert ledger.settle(game("final"), {"revision": "r2", "retrieved_at": clock()},
                         [box(pts=18), box(8), box(9, played=False), box(10)]) == 5
    assert ledger.latest_evaluated_revisions() == {game()["game_id"]: "r2"}
    assert not ledger.pending_game_ids()
    versions = [row for row in ledger.records(history=True, mode="paper") if row["player_id"] == 7]
    assert [(row["box_revision"], row["paper_net_units"]) for row in versions] == [("r1", 2.5), ("r2", -1.0)]
    assert len({row["id"] for row in versions}) == 1
    assert all(row["quote"] == versions[0]["quote"] for row in versions)


def test_statistical_loss_with_pushed_leg_uses_only_explicit_price_rules(tmp_path):
    clock = Clock()
    ledger = PaperLedger(tmp_path, now=clock)
    first, second = pick(), pick(8)
    ledger.save_final(game(), [
        first | {"quote": quote(first)},
        second | {"quote": quote(second, settlement_rules={
            "rule_id": "verified-rules", "push_policy": "refund", "combination_push_policy": "refund",
        })},
    ], cutoff_at=clock())
    clock.value = TIP + timedelta(hours=3)
    ledger.settle(game("final"), "r1", [box(pts=20, ast=2), box(8, pts=20, ast=2)])
    outcomes = {row["player_id"]: row for row in ledger.records()}
    assert outcomes[7]["evaluation_status"] == outcomes[8]["evaluation_status"] == "lost"
    assert outcomes[7]["paper_net_units"] is None
    assert outcomes[8]["settlement_status"] == "push"
    assert outcomes[8]["paper_net_units"] == 0
