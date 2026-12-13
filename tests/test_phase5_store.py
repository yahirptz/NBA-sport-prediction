"""Test archived AI research against isolated local clocks and final revisions."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from src.phase5.settlement import publication_at, refresh_settlements
from src.phase5.store import AnalysisBusy, AnalysisCancelled, AnalysisStore

CREATED = "2027-01-10T19:00:00Z"
PRE_GAME = "2027-01-10T20:00:00Z"
START = "2027-01-10T21:00:00Z"
FINAL = "2027-01-10T23:45:00Z"
LATER = "2027-01-11T01:00:00Z"


def _game(number, *, tip=START):
    return {"game_id": f"00226001{number}", "status": "scheduled", "tipoff_at": tip,
            "home_team_id": 101 + 2 * number, "away_team_id": 102 + 2 * number, "retrieved_at": CREATED}


def _player_leg(game, player=12, *, threshold=9.5):
    return {"game_id": game["game_id"], "market_type": "player_prop", "stat": "pts",
            "team_id": game["home_team_id"], "player_id": player, "threshold": threshold, "operator": ">"}


def _total_leg(game, *, threshold=210):
    return {"game_id": game["game_id"], "market_type": "game_total", "threshold": threshold, "operator": ">"}


def _case(identity, *legs, cutoff=CREATED):
    return {"id": identity, "cutoff_at": cutoff, "legs": list(legs), "probability": .61,
            "model_version": "model-frozen"}


def _estimate(game, metric, *, player=12, kind="saved_player_projection"):
    return {"id": metric, "subject": "player" if player else "game", "game_id": game["game_id"],
            "metric": metric, "expected": 29.5 if player else 230., "player_id": player,
            "evidence_kind": kind if player else "saved_team_projection",
            "evidence_refs": [f"{game['game_id']}:projection"],
            "interval": [22, 34] if player else [200, 250], "cutoff_at": CREATED}


def _start(root, *, environment="simulation"):
    store = AnalysisStore(root, environment, now=lambda: CREATED)
    return store, store.start({"mode": "deep", "model": "local-test", "scope": "all"})["id"]


def test_only_manual_start_reserves_database_and_cancellation_keeps_events(tmp_path):
    store = AnalysisStore(tmp_path, "simulation", now=lambda: CREATED)
    assert store.history() == [] and store.active() is None and not store.path.exists()
    run_id = store.start({"mode": "quick"})["id"]
    assert store.recover()["status"] == "queued"
    with pytest.raises(AnalysisBusy) as caught:
        store.start({"mode": "maximum"})
    assert caught.value.run_id == run_id
    assert store.cancel(run_id)
    with pytest.raises(AnalysisCancelled):
        with store.worker(run_id):
            pytest.fail("Cancelled queued analysis should not execute")
    assert store.get(run_id)["status"] == "cancelled"
    assert [row["event"] for row in store.get(run_id)["events"]] == ["queued", "cancel_requested", "cancelled"]
    assert not store.cancel(run_id)

    next_id = store.start({"mode": "deep"})["id"]
    with store.worker(next_id):
        store.checkpoint(next_id, "analyst", {"role": "statistical", "status": "complete"})
        assert store.recover()["status"] == "running"
        assert store.cancel(next_id)
        partial = store.finish(next_id, "completed", {"markdown": "Partial research"}, now=PRE_GAME)
    assert partial["status"] == "cancelled" and partial["publication"] is None
    assert store.get(next_id)["report"]["markdown"] == "Partial research"
    assert {row["id"] for row in store.history()} == {run_id, next_id}


def test_restart_recovers_worker_killed_after_writing_checkpoint(tmp_path):
    store, run_id = _start(tmp_path)
    source = """
import os
import sys
from src.phase5.store import AnalysisStore

root, identity, clock = sys.argv[1:]
store = AnalysisStore(root, 'simulation', now=lambda: clock)
with store.worker(identity):
    store.checkpoint(identity, 'analyst', {'agent': 'statistical'})
    os._exit(0)
"""
    subprocess.run([sys.executable, "-c", source, str(tmp_path), run_id, CREATED],
                   cwd=Path(__file__).resolve().parents[1], env=os.environ, check=True, timeout=20)
    assert store.active()["status"] == "running"
    assert store.recover() is None
    prior = store.get(run_id)
    assert prior["status"] == "interrupted"
    assert prior["events"][-2]["payload"] == {"agent": "statistical"}
    assert prior["publication"] is None
    assert store.start({"mode": "quick"})["status"] == "queued"


def test_stale_reservation_expires_and_report_cannot_be_overwritten(tmp_path):
    store, run_id = _start(tmp_path)
    assert store.recover(now="2027-01-10T19:01:59Z")["id"] == run_id
    assert store.recover(now="2027-01-10T19:02:00Z") is None
    assert store.get(run_id)["status"] == "interrupted"
    next_id = store.start({"mode": "quick"}, now="2027-01-10T19:02:01Z")["id"]
    with store.worker(next_id, now="2027-01-10T19:02:01Z"):
        first = store.finish(next_id, "completed", {"markdown": "First"}, now=PRE_GAME)
        with pytest.raises(ValueError, match="cannot be changed"):
            store.finish(next_id, "completed", {"markdown": "Replacement"}, now=PRE_GAME)
    assert first["report"] == store.get(next_id)["report"] == {"markdown": "First"}
    assert AnalysisStore(tmp_path, "production").history() == []


def test_publication_rejects_late_future_and_unverified_claims():
    late = _game(1, tip="2027-01-10T20:00:00Z")
    open_game = _game(2)
    actual_early = _game(3) | {"actual_tipoff_at": "2027-01-10T19:58:00Z"}
    ready = _case("fresh", _player_leg(open_game))
    mixed = _case("early-leg", _player_leg(open_game), _total_leg(late))
    early = _case("actual", _player_leg(actual_early))
    future = _case("future", _total_leg(open_game), cutoff="2027-01-10T20:01:00Z")
    invalid = _estimate(open_game, "minutes") | {"evidence_refs": []}
    publication = publication_at([late, open_game, actual_early], [ready, ready, mixed, early, future], [invalid], PRE_GAME)
    assert [item["id"] for item in publication["forecasts"]] == ["fresh"]
    assert not publication["expectations"]
    assert {item["reason"] for item in publication["excluded"]} == {
        "duplicate_scope", "published_at_or_after_scheduled_tipoff", "published_at_or_after_actual_tipoff",
        "future_evidence", "unverified_measurement_or_evidence",
    }


class _View:
    def __init__(self, *games):
        self.tables = {"games": list(games), "box_versions": [], "players": [], "teams": []}

    def read(self, name):
        return pd.DataFrame(self.tables.get(name, []))

    def box(self, game, revision, when, scores, *, points=12):
        gid = game["game_id"]
        self.tables["games"].append(game | {"status": "final", "retrieved_at": when, "actual_tipoff_at": game["tipoff_at"]})
        verified = {"game_id": gid, "revision": revision, "retrieved_at": when}
        self.tables["box_versions"].append(verified)
        self.tables["teams"].extend(verified | {"team_id": game[key], "pts": pts}
                                    for key, pts in zip(("home_team_id", "away_team_id"), scores, strict=True))
        self.tables["players"].extend(
            [verified | {"player_id": 12, "team_id": game["home_team_id"], "pts": points, "minutes": 31, "played": True},
             verified | {"player_id": 13, "team_id": game["home_team_id"], "played": False}])


def test_repeated_recovery_keeps_original_probabilities_and_evaluates_corrections(tmp_path, monkeypatch):
    store, identity = _start(tmp_path)
    g1, g2 = _game(1), _game(2, tip="2027-01-10T22:00:00Z")
    forecasts = [_case("player", _player_leg(g1)), _case("did-not-play", _player_leg(g1, 13)),
                 _case("joint", _player_leg(g1), _total_leg(g2)), _case("push", _total_leg(g2))]
    claims = [_estimate(g1, "minutes"), _estimate(g1, "total", player=None),
              _estimate(g1, "team_missed_fga", kind="experimental_derived_projection")]
    settings = SimpleNamespace(phase1=SimpleNamespace(root=tmp_path), environment="simulation")
    view = _View(g1, g2)
    with store.worker(identity):
        store.finish(identity, "completed", {"markdown": "Original pregame report"}, games=[g1, g2],
                     forecasts=forecasts, expectations=claims, now=PRE_GAME)
    view.box(g1, "one", FINAL, (111, 104))
    assert refresh_settlements(settings, view, FINAL)["updated"] == 1
    first = store.grades(identity, latest=True)
    assert {row["id"]: row["status"] for row in first["forecasts"]} == {
        "player": "won", "did-not-play": "void", "joint": "partial", "push": "pending"}
    found = {row["metric"]: row for row in first["expectations"]}
    assert found["minutes"]["actual_minus_expected"] == 1.5
    assert found["minutes"]["within_saved_interval"]
    assert found["total"]["actual"] == 215
    assert found["team_missed_fga"]["status"] == "unavailable"
    assert refresh_settlements(settings, view, LATER)["updated"] == 0

    view.box(g2, "two", LATER, (108, 102))
    view.box(g1, "correction", LATER, (111, 104), points=8)
    monkeypatch.setattr("src.phase5.settlement.read_saved", lambda view, cutoff: (
        pd.DataFrame([{"game_id": g1["game_id"], "player_id": 12, "box_revision": "correction",
                       "batch_id": "opportunity-batch", "team_missed_fga": 27}]), []))
    assert refresh_settlements(settings, view, LATER)["updated"] == 1
    completed = store.get(identity)
    assert completed["report"]["markdown"] == "Original pregame report"
    assert len(store.grades(identity)) == 2
    assert all(row["probability"] == .61 for row in completed["publication"]["forecasts"])
    outcomes = {row["id"]: row for row in completed["settlement"]["forecasts"]}
    assert outcomes["player"]["status"] == "lost" and outcomes["player"]["legs"][0]["box_revision"] == "correction"
    assert outcomes["push"]["status"] == "push" and outcomes["push"]["outcome"] is None
    assert outcomes["joint"]["status"] == "lost" and outcomes["joint"]["outcome"] is None
    opportunity = next(row for row in completed["settlement"]["expectations"] if row["metric"] == "team_missed_fga")
    assert opportunity["actual"] == 27 and opportunity["opportunity_batch"] == "opportunity-batch"


def test_actual_tipoff_earlier_than_publication_invalidates_original_forecasts(tmp_path):
    store, identity = _start(tmp_path)
    game = _game(1)
    with store.worker(identity):
        store.finish(identity, "completed", {}, games=[game], forecasts=[_case("single", _player_leg(game))], now=PRE_GAME)
    view = _View(game)
    view.box(game, "one", FINAL, (118, 111))
    view.tables["games"][-1]["actual_tipoff_at"] = "2027-01-10T19:59:00Z"
    settings = SimpleNamespace(phase1=SimpleNamespace(root=tmp_path), environment="simulation")
    assert refresh_settlements(settings, view, FINAL)["updated"] == 1
    original = store.get(identity)["settlement"]["forecasts"][0]
    assert original["status"] == "void"
    assert original["legs"][0]["reason"] == "actual_tipoff_preceded_publication"
    view.tables["games"][-1]["actual_tipoff_at"] = START
    assert refresh_settlements(settings, view, LATER)["updated"] == 0
