import json

import pytest

from src.phase1.storage import timestamp
from src.phase63.pregame import VARIANT as OPPORTUNITY
from src.phase64.pregame import RECIPE as SPECIALIST_PAYLOAD, VARIANT as SPECIALIST
from src.phase64.prospective import _measure, comparisons, production_coverage


SOURCE = "2026-12-27T23:54:00+00:00"
SAVED = "2026-12-27T23:55:00+00:00"
TIP = "2026-12-28T00:00:00+00:00"
OBSERVED = "2026-12-28T03:50:00+00:00"
GRADED = "2026-12-28T04:00:00+00:00"
CUTOFF = timestamp("2026-12-28T05:00:00+00:00")
SINCE = timestamp("2026-12-27T22:00:00+00:00")


def _estimate(probability):
    return {"version": "recorded", "probability": probability}


def _condition(market, threshold, period="q1", variants=None):
    return {"key": f"{period}:{market}:123", "period": period, "market": market, "operator": ">=",
            "threshold": threshold, "subject_id": 123, "team_id": 9, "production_cutoff": SOURCE,
            "variants": variants or {}}


def _case(identity=1, *, date="2026-12-27", observed=OBSERVED):
    assists = _condition("ast", 2, variants={"period_empirical": _estimate(.6)})
    three_pointers = _condition("fg3m", 1, variants={SPECIALIST: _estimate(.2)})
    result = {"status": "settled", "actual": 3., "outcome": 1, "box_revision": "box-1", "event_revision": "pbp-1",
              "observed_at": observed}
    snapshot = {"id": identity, "stage": "final", "game_id": "42", "scheduled_tipoff_at": TIP, "actual_tipoff_at": TIP,
                "created_at": SOURCE, "cutoff_at": SOURCE, "official": True}
    core = {"id": identity, "game_id": "42", "snapshot_id": identity, "captured_at": SAVED, "game_date": date,
            "schedule": json.dumps({"tipoff_at": TIP}), "records": json.dumps([assists]), "evaluated_at": GRADED,
            "results": json.dumps({assists["key"]: result, three_pointers["key"]: result})}
    amendments = [{"edition": OPPORTUNITY, "captured_at": SAVED, "payload": json.dumps({assists["key"]: _estimate(.7)})},
                  {"edition": SPECIALIST, "captured_at": SAVED, "payload": json.dumps({"schema": SPECIALIST_PAYLOAD,
                   "variants": {assists["key"]: _estimate(.8)}, "records": [three_pointers]})}]
    return core, amendments, snapshot


def test_three_way_comparison_only_uses_identical_frozen_conditions():
    core, amendments, snapshot = _case()
    counts, settled, ignored = _measure([core], {1: amendments}, {1: snapshot}, CUTOFF, SINCE)
    assert ignored == {}
    assert [counts[edition]["settled"] for edition in ("v62", "v63", "v64")] == [1, 1, 2]
    matched = comparisons(settled)["v62_v63_v64"]
    assert matched["rows"] == matched["games"] == 1
    assert matched["markets"][0]["market"] == "ast"
    assert matched["scores"]["v64"]["brier"] == pytest.approx(.04)
    assert matched["paired_brier"]["v64_minus_v62"]["day_block_95_interval"] is None


def test_rejects_challenger_after_tipoff_and_results_known_before_tipoff():
    core, amendments, snapshot = _case(observed="2026-12-27T23:59:59+00:00")
    amendments[1]["captured_at"] = TIP
    counts, settled, _ = _measure([core], {1: amendments}, {1: snapshot}, CUTOFF, SINCE)
    assert counts["v62"]["invalid"] == counts["v63"]["invalid"] == 1
    assert counts["v64"]["captured"] == 0
    assert settled == []


def test_rejects_result_received_before_actual_tipoff_when_game_is_delayed():
    core, amendments, snapshot = _case(observed="2026-12-28T00:05:00+00:00")
    snapshot["actual_tipoff_at"] = "2026-12-28T00:12:00+00:00"
    counts, settled, _ = _measure([core], {1: amendments}, {1: snapshot}, CUTOFF, SINCE)
    assert counts["v62"]["invalid"] == counts["v63"]["invalid"] == 1
    assert counts["v64"]["invalid"] == 2
    assert settled == []


def test_production_coverage_keeps_missing_players_and_team_submissions_separate():
    _, _, snapshot = _case()
    freshness = {"teams": {"9": {"injury_report_at": "2026-12-27T23:00:00+00:00", "injury_submission_status": "submitted"}}}
    snapshot["freshness"] = json.dumps(freshness)
    missing = {"id": 1, "team_id": 9, "player": json.dumps({"injury_status": "unknown"}), "availability": "missing"}
    reported = missing | {"availability": "confirmed_unavailable", "player": json.dumps({"injury_status": "out"})}
    coverage = production_coverage({1: snapshot}, [missing, reported])
    assert coverage["team_injury_submissions"] == {"submitted": 1}
    assert coverage["player_availability"] == {"confirmed_unavailable": 1, "missing": 1}
    assert coverage["explicit_player_injury_reports"] == {"confirmed_unavailable": 1}
    assert coverage["player_lineup_labels"] == {"unknown": 2}
