"""Prospective shadow capture and verified receipt constraints."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pandas as pd

from src.phase1.storage import ParquetStore
from src.phase2.ledger import Ledger
from src.phase61 import periods
from src.phase62.shadows import RECIPE, ShadowWorker, _write_json, shadow_summary
from src.phase63.pregame import VARIANT


GAME = "0022600910"
DAY = "2026-12-19"
PREGAME = "2026-12-19T23:55:00Z"
KNOWN = "2026-12-19T23:50:00Z"
TIP = "2026-12-20T00:00:00Z"
FINAL = "2026-12-20T03:00:00Z"
CORRECTION = "2026-12-20T04:00:00Z"
PRIMARY = "production-fixture-v1"


def _game(status="scheduled", *, retrieved=KNOWN):
    return {"game_id": GAME, "season": "2026-27", "game_date": DAY, "tipoff_at": TIP,
            "home_team_id": 1, "away_team_id": 2, "status": status, "retrieved_at": retrieved}


def _fixture(root):
    clock = [PREGAME]
    settings = SimpleNamespace(phase1=SimpleNamespace(root=root, timezone="America/Chicago"), environment="simulation")
    ledger = Ledger(root, environment=settings.environment, now=lambda: clock[0])
    player = {"player_id": 10, "team_id": 1, "opponent_id": 2, "player_name": "Fixture Player", "eligibility": "eligible",
              "availability": "missing", "predictions": [{"target": "pts", "threshold": 20,
                                                          "probability": .7, "model_name": "source",
                                                          "model_version": PRIMARY, "features": {"mean_minutes_10": 33}}]}
    snapshot = ledger.save_snapshot(_game(), "final", [player], freshness={"data_cutoff_at": PREGAME})
    worker = ShadowWorker(settings, ledger, now=lambda: clock[0])
    return worker, clock, snapshot


def _bank(worker, *, ready=KNOWN, known_through="2026-12-18"):
    parameters = dict(method="platt", model_version=PRIMARY, trained_from="2026-11-10",
                      trained_through=known_through, rows=400, parameters=[-.2, 1], knots=[], values=[])
    calibration = {"recipe": RECIPE, "ready_at": ready, "known_through": known_through,
                   "parameters": parameters, "version": "test-calibration", "prior": .45}
    _write_json(worker.archive.directory / "calibration.json", {"models": {f"pts|20.0|>=|{PRIMARY}": calibration}})
    baseline = {"probability": .38, "expected": 3.6, "subject_history": 0}
    alternative = {"probability": .65, "expected": 6.2, "subject_history": 10}
    _write_json(worker.archive.directory / "periods.json", {
        "recipe": RECIPE, "version": "test-period", "ready_at": ready, "known_through": known_through,
        "models": {"q1:pts": {"line": 5, "population": baseline, "subjects": {"10": alternative}},
                   "q1:game_total": {"line": 55, "population": baseline, "subjects": {"1": alternative}}}})


def test_final_hook_uses_only_frozen_source_and_repeated_calls_do_not_duplicate(tmp_path):
    worker, clock, snapshot = _fixture(tmp_path)
    _bank(worker)
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(lambda _: worker.capture(_game(), snapshot), range(3)))
    assert [item["status"] for item in results].count("captured") == 1
    assert all(row["external_requests"] == 0 for row in results)
    receipt, = worker.archive.captures("2026-12-20T01:00:00.000000+00:00")
    records = json.loads(receipt["records"])
    normal = next(item for item in records if item["period"] == "full_game")
    q1_points = next(item for item in records if item["period"] == "q1" and item["market"] == "pts")
    q1_total = next(item for item in records if item["market"] == "game_total")
    assert normal["reference"]["probability"] == .7
    assert normal["reference"]["version"] == PRIMARY
    assert normal["variants"]["platt"]["probability"] < .7
    assert normal["variants"]["platt_missing_information_blend"]["probability"] < normal["variants"]["platt"]["probability"]
    assert normal["information"]["pregame_lineups"] == "missing_or_stale"
    assert q1_points["market"] == "pts" and q1_total["market"] == "game_total"
    assert q1_points["reference"]["kind"] == "research_baseline"
    assert q1_points["reference"]["probability"] == .38 and q1_points["variants"]["period_empirical"]["probability"] == .65
    _bank(worker, known_through=DAY)
    assert worker.capture(_game(), snapshot)["status"] == "already_captured"
    assert json.loads(worker.archive.captures("2026-12-20T01:00:00.000000+00:00")[0]["records"]) == records
    clock[0] = TIP
    assert worker.capture(_game(), snapshot)["status"] == "tipoff_elapsed"


def test_same_day_or_late_artifacts_cannot_attach_a_challenger(tmp_path):
    worker, _, snapshot = _fixture(tmp_path)
    _bank(worker, ready=TIP, known_through=DAY)
    saved = worker.capture(_game(), snapshot)
    assert saved["rows"] == 1
    report = shadow_summary(tmp_path, "simulation", now=TIP)
    assert report["production_rows"] == 1 and report["full_pairs"] == report["period_pairs"] == 0


def test_marks_both_arms_from_the_same_verified_box_and_preserves_corrections(tmp_path, monkeypatch):
    worker, clock, snapshot = _fixture(tmp_path)
    _bank(worker)
    assert worker.capture(_game(), snapshot)["rows"] == 3
    monkeypatch.setattr(worker, "_calibrators", lambda *_: None)
    monkeypatch.setattr(worker, "_period_bank", lambda *_: None)
    parquet = ParquetStore(tmp_path)
    for at, actual, revision in ((FINAL, 21, "first"), (CORRECTION, 19, "corrected")):
        clock[0] = at
        final = _game("final", retrieved=at)
        parquet.append({"games": pd.DataFrame([final])})
        assert worker.ledger.evaluate_game(final, [{"player_id": 10, "team_id": 1, "played": True, "pts": actual}],
                                           revision) == 1
        evidence = {"game_id": GAME, "period": "q1", "event_revision": f"pbp-{revision}", "box_revision": revision,
                    "available_at": at}
        frame = pd.DataFrame([evidence | {"market": "pts", "subject_id": 10, "actual": 7},
                              evidence | {"market": "game_total", "subject_id": 0, "actual": 52}])
        monkeypatch.setattr(periods, "verified_outcomes", lambda *_a, **_k: (frame, {}))
        assert worker.refresh(parquet.view())["recorded"] == 1
        assert worker.refresh(parquet.view())["recorded"] == 0
    assert len(worker.archive.read("SELECT id FROM grades")) == 2
    before = shadow_summary(tmp_path, "simulation", now=TIP)
    first = shadow_summary(tmp_path, "simulation", now=FINAL)
    final = shadow_summary(tmp_path, "simulation", now=CORRECTION)
    assert before["pending"] == 3
    assert first["settled"] == final["settled"] == 3
    a = next(item for item in first["markets"] if item["challenger"] == "platt")
    b = next(item for item in final["markets"] if item["challenger"] == "platt")
    assert round(a["reference"]["brier"], 4) == .09
    assert round(b["reference"]["brier"], 4) == .49
    assert b["paired_brier"]["n"] == 1
    assert b["reference_versions"] == [PRIMARY]


def test_verified_schedule_movement_voids_the_original_capture(tmp_path, monkeypatch):
    worker, clock, snapshot = _fixture(tmp_path)
    _bank(worker)
    worker.capture(_game(), snapshot)
    monkeypatch.setattr(worker, "_period_bank", lambda *_: None)
    parquet = ParquetStore(tmp_path)
    clock[0] = FINAL
    parquet.append({"games": pd.DataFrame([_game("postponed", retrieved=FINAL)])})
    assert worker.refresh(parquet.view())["recorded"] == 1
    report = shadow_summary(tmp_path, "simulation", now=FINAL)
    assert report["void"] == 3 and report["settled"] == 0


def test_v63_challenger_appends_to_the_existing_capture_and_shares_its_final_grade(tmp_path, monkeypatch):
    worker, clock, snapshot = _fixture(tmp_path)
    _bank(worker)

    class Challenger:
        def attach(self, ledger, game, snapshot_id, rows, records):
            assert ledger.snapshot_players(game["game_id"], snapshot_id=snapshot_id)[0]["official"]
            frozen, = worker.archive.read("SELECT records FROM captures")
            assert all(VARIANT not in row["variants"] for row in json.loads(frozen["records"]))
            records[0]["variants"][VARIANT] = {"probability": .6, "version": "v63-fixture"}

    worker.opportunity = Challenger()
    assert worker.capture(_game(), snapshot)["status"] == "captured"
    assert worker.capture(_game(), snapshot)["status"] == "already_captured"
    assert len(worker.archive.read("SELECT * FROM challenger_captures")) == 1
    assert shadow_summary(tmp_path, "simulation", now=TIP)["v63"]["pending"] == 1
    monkeypatch.setattr(worker, "opportunity", None)
    monkeypatch.setattr(worker, "_calibrators", lambda *_: None)
    monkeypatch.setattr(worker, "_period_bank", lambda *_: None)
    monkeypatch.setattr(periods, "verified_outcomes", lambda *_a, **_k: (pd.DataFrame(), {}))
    clock[0] = FINAL
    final = _game("final", retrieved=FINAL)
    store = ParquetStore(tmp_path)
    store.append({"games": pd.DataFrame([final])})
    worker.ledger.evaluate_game(final, [{"player_id": 10, "team_id": 1, "played": True, "pts": 24}], "final-v1")
    assert worker.refresh(store.view())["recorded"] == 1
    summary = shadow_summary(tmp_path, "simulation", now=FINAL)
    v63 = next(row for row in summary["markets"] if row["challenger"] == VARIANT)
    assert summary["v63"] == {"games": 1, "captured": 1, "settled": 1, "pending": 0, "void": 0}
    assert round(v63["experimental"]["brier"], 2) == .16
    assert v63["matched_v62"]["paired_brier"]["n"] == 1


def test_late_v63_challenger_cannot_remove_v62_archive(tmp_path):
    worker, clock, snapshot = _fixture(tmp_path)
    _bank(worker)

    class SlowChallenger:
        def attach(self, ledger, game, snapshot_id, rows, records):
            clock[0] = TIP
            records[0]["variants"][VARIANT] = {"probability": .6, "version": "late"}

    worker.opportunity = SlowChallenger()
    assert worker.capture(_game(), snapshot)["status"] == "captured"
    summary = shadow_summary(tmp_path, "simulation", now=TIP)
    assert summary["captures"] == summary["full_pairs"] == 1
    assert summary["v63"]["captured"] == 0


def test_calibration_bank_excludes_same_day_and_future_labels(tmp_path, monkeypatch):
    worker, _, _ = _fixture(tmp_path)
    at = datetime.fromisoformat(PREGAME)
    first = datetime(2026, 12, 1, 20, tzinfo=timezone.utc)
    records = []
    for offset in range(10):
        created = first + timedelta(days=offset)
        for index in range(32):
            records.append({"game_date": created.date().isoformat(), "model_version": PRIMARY,
                            "evaluation_status": "evaluated", "outcome": index % 2, "probability": .3 + .4 * (index % 2),
                            "target": "pts", "threshold": 20, "operator": ">=", "created_at": created.isoformat(),
                            "cutoff_at": created.isoformat(), "scheduled_tipoff_at": (created + timedelta(minutes=5)).isoformat(),
                            "evaluated_at": (created + timedelta(hours=3)).isoformat()})
    late = records[0] | {"evaluated_at": (at + timedelta(minutes=1)).isoformat()}
    same_day = records[1] | {"game_date": DAY}
    monkeypatch.setattr(worker.ledger, "evaluations", lambda **_: [*records, late, same_day])
    worker._calibrators(DAY, at, "earlier-labels")
    model, = worker._bank("calibration")["models"].values()
    assert model["parameters"]["rows"] == 320
    assert model["known_through"] == "2026-12-10"
    worker._calibrators(DAY, at, "one-more-verified-evaluation")
    assert next(iter(worker._bank("calibration")["models"].values())) == model
