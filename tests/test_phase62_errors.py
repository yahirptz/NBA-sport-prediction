from contextlib import closing
import json
import sqlite3

import pytest

from src.phase1.storage import timestamp
from src.phase42.ledger import SCHEMA
from src.phase5.memory import _candidate_records
from src.phase62.errors import _factor, _joint_scores, _slate_rows, latest_evaluations


def test_official_audit_uses_only_pregame_forecasts_and_known_result_revisions():
    record = {"snapshot_id": 1, "prediction_id": 2, "cutoff_at": "2026-12-19T22:00:00Z",
              "created_at": "2026-12-19T22:01:00Z", "scheduled_tipoff_at": "2026-12-20T00:00:00Z",
              "actual_tipoff_at": "2026-12-19T23:59:00Z", "evaluated_at": "2026-12-20T03:30:00Z", "box_revision": "first"}
    corrected = record | {"evaluated_at": "2026-12-20T08:00:00Z", "box_revision": "corrected"}
    future = record | {"evaluated_at": "2026-12-22T08:00:00Z", "box_revision": "future"}
    late = record | {"snapshot_id": 2, "created_at": "2026-12-19T23:59:30Z"}
    missing_result = record | {"snapshot_id": 3, "box_revision": None}
    actual, dropped = latest_evaluations([future, corrected, late, record, missing_result], timestamp("2026-12-21T00:00:00Z"))
    assert actual == [corrected]
    assert dropped == {"no_revision_at_cutoff": 1, "unverified_pregame_or_result_clock": 2}


def test_unknown_lineup_and_injury_conditions_are_not_treated_as_observed():
    record = {"target": "pts", "home": True, "availability": "missing",
              "context_features": {"days_rest": 0, "back_to_back": 0.0, "recent_start_fraction": 1.0,
                                   "recent_start_observations": None},
              "actual": {"started": True, "played": True}}
    measured = {"minutes": {"expected": 20, "actual_minus_expected": -7}, "home_margin": {"expected": -2, "actual": 21}}
    result = _factor(record, measured)
    assert result == {"venue": "home", "rest_days": "zero_full_days", "pregame_projected_minutes": "15_to_under_25",
                      "pregame_margin_proxy": "under_10", "postgame_final_margin": "absolute_20_plus",
                      "postgame_minutes_residual": "actual_below_by_5_plus"}
    record["context_features"] |= {"back_to_back": 1.0, "expected_starter": False}
    result = _factor(record, measured)
    assert result["rest_days"] == "back_to_back"
    assert result["expected_start"] == "reserve"
    assert result["postgame_start_discrepancy"] == "changed"


def test_paper_audit_keeps_all_legs_and_reads_only_as_of_result_revisions(tmp_path):
    path = tmp_path / "slate.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(SCHEMA)
        created, tip = "2026-12-19T22:01:00.000000+00:00", "2026-12-20T00:00:00.000000+00:00"
        before, after = "2026-12-20T03:30:00.000000+00:00", "2026-12-22T03:30:00.000000+00:00"
        forecast = json.dumps({"probability": .5, "independence": .4, "scope": "same_game"})
        leg = json.dumps({"market_type": "player_prop", "stat": "pts", "operator": ">=", "probability": .6})
        for identity in ("valid", "late"):
            db.execute("INSERT INTO slate_selections VALUES (?,?,?,?,?,?)", (identity, "shadow", created, created, tip, forecast))
            db.execute("INSERT INTO slate_legs VALUES (?,?,?,?,?)", (identity, 0, "game", tip, leg))
        db.execute("INSERT INTO slate_legs VALUES (?,?,?,?,?)", ("late", 1, "second-game", created, leg))
        for identity, time, status in ((1, before, "won"), (2, after, "lost")):
            db.execute("INSERT INTO slate_results VALUES (?,?,?,?,?,?)", (identity, "game", str(identity), time, time, "official"))
            db.execute("INSERT INTO slate_leg_results VALUES (?,?,?,?)", ("valid", 0, identity, json.dumps({"status": status, "actual_value": 20})))
    audit = list(_slate_rows(path, "2026-12-21T00:00:00.000000+00:00"))
    assert [(row["id"], row["status"]) for row in audit] == [("valid", "won")]


def test_joint_audit_pairs_identical_outcomes_and_reports_insufficient_day_coverage():
    samples = [("2026-12-19", .7, .6, 1), ("2026-12-19", .3, .4, 0)]
    result = _joint_scores({"same_game": samples})["same_game"]
    assert result["candidate"]["n"] == result["independence"]["n"] == 2
    assert result["candidate_minus_independence_brier"] == pytest.approx(-.07)
    assert result["paired_date_interval"]["lower"] is None


def test_memory_prefers_counterexample_for_actual_player_market_pair():
    scope = [{"player_id": 1, "stat": "pts"}, {"player_id": 2, "stat": "reb"}]
    cross_match = [{"player_id": 1, "stat": "reb"}, {"player_id": 2, "stat": "pts"}]
    tags = {"player:1", "player:2", "stat:pts", "stat:reb"}
    original = {"evaluation_status": "verified", "kind": "measurable_projection", "metric": "minutes",
                "model_version": "fixed", "condition": "forecast", "tags": tags,
                "counterexamples": [{"reason": "actual_outside_saved_interval"}]}
    exact = original | {"context": scope, "memory_id": "exact", "analysis_at": "2026-12-17T01:00:00Z",
                        "observed": {"actual": 17, "player_id": 1, "game_id": "first"}}
    different = original | {"context": cross_match, "memory_id": "different", "analysis_at": "2026-12-19T01:00:00Z",
                            "observed": {"actual": 17, "player_id": 1, "game_id": "second"}}
    rows = _candidate_records([different, exact], scope, tags, timestamp("2026-12-20T00:00:00Z"), "combined")
    assert [row["memory_id"] for row in rows] == ["exact", "different"]
