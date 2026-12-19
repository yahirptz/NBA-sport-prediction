"""Check independent memory attribution against the existing NBA archive and evaluator."""

from types import SimpleNamespace

import pandas as pd

from src.phase5.memory import _reliability_level, _source_patterns, attach_memory, backfill_memory, collective_learning, run_memory
from src.phase5.settlement import refresh_settlements
from src.phase5.store import AnalysisStore

CREATED = "2027-01-10T19:00:00Z"
TIP = "2027-01-10T22:00:00Z"
FIRST_BOX = "2027-01-11T01:00:00Z"
CORRECTED = "2027-01-11T02:00:00Z"


def _prepared(gid, created, tip, *, player=21, role="injury_rotation"):
    game = {"game_id": gid, "home_team_id": 101, "away_team_id": 102, "status": "scheduled",
            "retrieved_at": created, "tipoff_at": tip}
    leg = {"game_id": gid, "market_type": "player_prop", "stat": "pts", "operator": ">",
           "threshold": 14.5, "team_id": 101, "player_id": player}
    case = {"id": "condition", "legs": [leg], "cutoff_at": created, "probability": .59, "model_version": "pts-model"}
    estimate = {"id": "projection", "subject": "player", "game_id": gid, "team_id": 101, "player_id": player,
                "metric": "minutes", "expected": 30., "interval": [27., 33.], "cutoff_at": created,
                "evidence_kind": "saved_player_projection", "evidence_refs": ["projection"]}
    entries = {
        "projection": ("projected_minutes", "Saved minutes", "Expected minutes 30 in interval 27–33",
                       "statistical_projection", "minutes-model"),
        "probability": ("model_forecasts", "Saved statistical probability", "Saved probability 59%",
                        "validated_production", "pts-model"),
        "calibration": ("model_forecasts", "Exact model calibration", "Prior paired Brier 0.17 across 59 cases",
                        "validated_production", "pts-model"),
        "foreign": ("opportunities", "Unsupported scope", "A different candidate", "historical_context", "foreign"),
    }
    evidence = {
        key: {"id": key, "label": label, "tool": tool, "text": detail, "kind": kind, "roles": [role, "skeptic", "head"],
              "candidate_id": "elsewhere" if key == "foreign" else "condition",
              "provenance": {"model_version": version, "source": "verified archive"}}
        for key, (tool, label, detail, kind, version) in entries.items()
    }
    candidate = {"id": "condition", "title": "Player over 14.5 points", "kind": "player", "legs": [leg],
                 "evidence_ids": list(evidence), "settlement": {"forecast": case, "expectations": [estimate]}}
    analyst = {"conditions": [{"candidate_id": "condition", "assessment": "mixed", "supporting": ["projection"],
                               "contradicting": [], "conclusion": "Rotation remains uncertain."}],
               "verified_claims": [{"candidate_id": "condition", "evidence_id": key, "position": "supporting"}
                                   for key in evidence]}
    snapshot = {"candidates": [candidate], "games": [game], "cutoff_at": created, "evidence": evidence}
    return game, case, estimate, snapshot, {"analysts": {role: analyst}}


def _write(store, gid, created, tip, *, discussion=False):
    game, case, estimate, snapshot, analysis = _prepared(gid, created, tip)
    if discussion:
        analysis |= {"discussion": [{"id": "confirmed", "agent_id": "skeptic", "verified": True,
                                    "finding": "The rotation concern remains relevant.", "evidence_ids": ["projection"]}],
                     "disagreements": [
                         {"id": "resolved", "candidate_id": "condition", "status": "resolved",
                          "resolution_id": "confirmed"},
                         {"id": "unresolved", "candidate_id": "condition", "status": "unresolved",
                          "resolution_id": "confirmed"},
                         {"id": "unsupported", "candidate_id": "condition", "status": "resolved",
                          "resolution_id": "missing"},
                     ]}
    run_id = store.start({"mode": "quick"}, now=created)["id"]
    with store.worker(run_id, now=created):
        report = {"snapshot": snapshot, "analysis": analysis, "model": {"name": "local", "digest": "local-version"}}
        store.finish(run_id, "completed", report, games=[game], forecasts=[case], expectations=[estimate], now=created)
    return run_id, game


class _Boxes:
    def __init__(self, *games):
        self.tables = {"games": list(games), "box_versions": [], "players": [], "teams": []}

    def read(self, name):
        return pd.DataFrame(self.tables.get(name, []))

    def release(self, game, at, *, minutes=20., points=17, revision="verified-box"):
        common = {"game_id": game["game_id"], "revision": revision, "retrieved_at": at}
        self.tables["games"].append(game | {"status": "final", "actual_tipoff_at": game["tipoff_at"], "retrieved_at": at})
        self.tables["box_versions"].append(common)
        self.tables["teams"].extend(common | {"team_id": team, "pts": pts} for team, pts in ((101, 110), (102, 98)))
        self.tables["players"].append(common | {"player_id": 21, "team_id": 101, "played": True,
                                                 "pts": points, "minutes": minutes})


def _settle(root, view, at):
    return refresh_settlements(SimpleNamespace(phase1=SimpleNamespace(root=root), environment="simulation"), view, at)


def test_memory_is_read_only_when_empty_and_never_crosses_environments(tmp_path):
    store = AnalysisStore(tmp_path, "simulation")
    snapshot = _prepared("0022600010", CREATED, TIP)[3]
    attached = attach_memory(store, snapshot)
    assert attached["analyst_memory"]["records"] == []
    assert attached["evidence"] == snapshot["evidence"]
    assert not store.path.exists()
    identity, _ = _write(store, "0022600010", CREATED, TIP)
    assert run_memory(AnalysisStore(tmp_path, "production"), identity) == []


def test_legacy_reports_and_verified_grades_backfill_once_without_changing_the_archive(tmp_path, monkeypatch):
    store = AnalysisStore(tmp_path, "simulation")
    with monkeypatch.context() as patch:
        patch.setattr("src.phase5.store._record_memory", lambda *args, **kwargs: None)
        identity, game = _write(store, "0022600010", CREATED, TIP)
        view = _Boxes(game)
        view.release(game, FIRST_BOX)
        assert _settle(tmp_path, view, FIRST_BOX)["updated"] == 1
    before = store.get(identity)
    assert backfill_memory(store, CREATED)["reports"] == 0
    counts = backfill_memory(store, FIRST_BOX)
    assert counts["reports"] == 1 and counts["findings"] > 0 and counts["reviews"] > 0
    assert any(row["evaluation_status"] == "verified" for row in run_memory(store, identity, at=FIRST_BOX))
    assert backfill_memory(store, CORRECTED) == {"considered": 0, "reports": 0, "findings": 0, "reviews": 0}
    assert store.get(identity) == before


def test_background_verified_box_updates_only_exact_claim_and_retains_revisions(tmp_path):
    store = AnalysisStore(tmp_path, "simulation")
    identity, game = _write(store, "0022600010", CREATED, TIP, discussion=True)
    view = _Boxes(game)
    # The forecast passes, but the independently measured playing-time estimate misses.
    view.release(game, FIRST_BOX)
    assert _settle(tmp_path, view, FIRST_BOX)["updated"] == 1
    records = {row["kind"]: row for row in run_memory(store, identity, at=FIRST_BOX)}
    assert len(records) == 5 and not any("foreign" in row["evidence_ids"] for row in records.values())
    assert records["measurable_projection"]["agent_id"] == "injury_rotation"
    assert records["measurable_projection"]["model_version"] == "minutes-model"
    assert records["measurable_projection"]["observed"]["actual"] == 20
    assert records["measurable_projection"]["counterexamples"][0]["box_revision"] == "verified-box"
    assert records["forecast_outcome_context"]["evaluation_status"] == "won"
    assert records["forecast_outcome_context"]["observed"]["legs"][0]["actual_value"] == 17
    assert records["forecast_outcome_context"]["reliability"] == "single_forecast_observation"
    assert records["qualitative_hypothesis"]["evaluation_status"] == "hypothesis"
    assert records["qualitative_hypothesis"]["observed"] is None
    assert records["resolved_discussion"]["discussion"]["id"] == "resolved"

    view.release(game, CORRECTED, minutes=32, points=11, revision="corrected-box")
    assert _settle(tmp_path, view, CORRECTED)["updated"] == 1
    assert _settle(tmp_path, view, CORRECTED)["updated"] == 0
    latest = {row["kind"]: row for row in run_memory(store, identity, at=CORRECTED)}
    assert latest["measurable_projection"]["observed"]["actual"] == 32
    assert latest["measurable_projection"]["counterexamples"] == []
    assert latest["forecast_outcome_context"]["evaluation_status"] == "lost"
    assert next(row for row in run_memory(store, identity, at=FIRST_BOX)
                if row["kind"] == "measurable_projection") == records["measurable_projection"]

    pre_box = _prepared("0022600011", "2027-01-11T00:30:00Z", "2027-01-11T22:00:00Z")[3]
    before = attach_memory(store, pre_box)["analyst_memory"]
    assert {row["evaluation_status"] for row in before["records"]} == {"source_verified", "discussion_resolved"}
    next_snapshot = _prepared("0022600011", "2027-01-11T01:30:00Z", "2027-01-11T22:00:00Z")[3]
    verified = attach_memory(store, next_snapshot)
    matches = verified["analyst_memory"]["by_role"]["offensive"]["condition"]
    measured = next(row for row in matches if row["evaluation_status"] == "verified")
    attached = verified["evidence"][measured["id"]]
    assert attached["stance"] == "contradicting" and "injury_rotation" in attached["roles"]
    assert attached["provenance"]["source_run_id"] == identity
    assert measured["pattern"] is None


def test_recurrent_errors_count_distinct_games_and_dates_despite_repeated_analysts(tmp_path):
    store = AnalysisStore(tmp_path, "simulation")
    games = []
    for day, gid in zip((10, 11, 12), ("0022600010", "0022600011", "0022600012"), strict=True):
        analysis_time = f"2027-01-{day}T19:00:00Z"
        game_tip = f"2027-01-{day}T22:00:00Z"
        _, game = _write(store, gid, analysis_time, game_tip)
        _write(store, gid, analysis_time, game_tip)
        games.append(game)
    view = _Boxes(*games)
    for game, day in zip(games, (11, 12, 13), strict=True):
        view.release(game, f"2027-01-{day}T01:00:00Z")
    assert _settle(tmp_path, view, "2027-01-13T01:00:00Z")["updated"] == 6

    next_snapshot = _prepared("0022600013", "2027-01-13T20:00:00Z", "2027-01-13T22:00:00Z")[3]
    enriched = attach_memory(store, next_snapshot)
    pattern = next(item for item in enriched["analyst_memory"]["records"] if item["pattern"])
    assert pattern["pattern"] == {"distinct_games": 3, "counterexample_games": 3, "counterexample_dates": 3,
                                  "directions": {"overestimated": 3}}
    assert pattern["reliability"] == "single_verified_measurement"
    assert enriched["evidence"][pattern["id"]]["kind"] == "collective_memory"
    assert len(enriched["analyst_memory"]["records"]) <= 5


def test_memory_matches_current_team_and_ages_from_original_context(tmp_path):
    store = AnalysisStore(tmp_path, "simulation")
    identity, game = _write(store, "0022600010", CREATED, TIP)
    view = _Boxes(game)
    view.release(game, FIRST_BOX)
    assert _settle(tmp_path, view, FIRST_BOX)["updated"] == 1

    upcoming = _prepared("0022600011", "2027-01-11T20:00:00Z", "2027-01-11T22:00:00Z")[3]
    moved = upcoming["candidates"][0]["settlement"]["forecast"]["legs"][0]
    moved["team_id"] = 103
    upcoming["games"][0]["home_team_id"] = 103
    assert attach_memory(store, upcoming)["analyst_memory"]["records"] == []

    next_season = _prepared("0022700011", "2027-11-01T20:00:00Z", "2027-11-01T22:00:00Z")[3]
    assert attach_memory(store, next_season)["analyst_memory"]["records"] == []
    assert {row["reliability_level"] for row in run_memory(store, identity, at=next_season["cutoff_at"])} == {
        "contradicted_or_outdated_finding",
    }
    assert collective_learning(store, at=next_season["cutoff_at"])["levels"]["contradicted_or_outdated_finding"] > 0


def test_memory_modes_use_the_same_underlying_evidence(tmp_path):
    store = AnalysisStore(tmp_path, "simulation")
    _, game = _write(store, "0022600010", CREATED, TIP)
    view = _Boxes(game)
    view.release(game, FIRST_BOX)
    assert _settle(tmp_path, view, FIRST_BOX)["updated"] == 1
    snapshot = _prepared("0022600011", "2027-01-11T20:00:00Z", "2027-01-11T22:00:00Z")[3]
    individual = attach_memory(store, snapshot, mode="individual")
    shared = attach_memory(store, snapshot, mode="shared")
    both = attach_memory(store, snapshot, mode="counterexamples")
    assert {row["evaluation_status"] for row in individual["analyst_memory"]["records"]} == {"verified", "won"}
    assert set(individual["analyst_memory"]["by_role"]) == {"injury_rotation"}
    assert {row["evaluation_status"] for row in shared["analyst_memory"]["records"]} == {"source_verified"}
    assert both["analyst_memory"]["records"][0]["counterexamples"]
    stripped = attach_memory(store, both, mode="none")
    assert stripped["evidence"] == snapshot["evidence"]
    assert stripped["candidates"] == snapshot["candidates"]
    assert stripped["analyst_memory"]["records"] == []


def test_collective_learning_preserves_conflicting_observations_and_respects_cutoff(tmp_path):
    store = AnalysisStore(tmp_path, "simulation")
    games = []
    for day, game in zip((10, 11, 12, 13), ("0022600010", "0022600011", "0022600012", "0022600013"), strict=True):
        _, game = _write(store, game, f"2027-01-{day}T19:00:00Z", f"2027-01-{day}T22:00:00Z")
        games.append(game)
    view = _Boxes(*games)
    for game, day, minutes in zip(games, (11, 12, 13, 14), (20., 21., 18., 32.), strict=True):
        view.release(game, f"2027-01-{day}T01:00:00Z", minutes=minutes)
    assert _settle(tmp_path, view, "2027-01-14T01:00:00Z")["updated"] == 4
    before = collective_learning(store, at="2027-01-13T18:00:00Z")
    assert before["expectations"] == {"pending": 3}
    assert before["recurring_findings"] == [] and before["recent_lessons"] == []
    reopened = AnalysisStore(tmp_path, "simulation")
    result = collective_learning(reopened, at="2027-01-14T01:00:00Z")
    assert result["sessions"] == 4 and result["expectations"] == {"verified": 4}
    finding, = result["recurring_findings"]
    assert finding["distinct_games"] == 4 and finding["counterexample_games"] == 3
    proof = finding["examples"]
    assert len(proof["supporting"]) == 3 and proof["opposing"][0]["actual"] == 32
    assert proof["newer_counterexample"]
    assert all(lesson["source_run_id"] for lesson in result["recent_lessons"])


def test_study_reliability_needs_documented_samples_and_source_patterns_are_deduplicated():
    calibration = {"label": "Exact model calibration", "kind": "validated_production",
                   "value": {"scored": 30, "dates": 6}}
    source = {"evaluation_status": "source_verified", "supporting_evidence": [calibration]}
    assert _reliability_level(source) == "prospectively_supported_predictive_finding"
    calibration["value"]["scored"] = None
    assert _reliability_level(source) == "single_observed_example"
    calibration["kind"] = "historically_validated_challenger"
    assert _reliability_level(source) == "historically_supported_predictive_finding"
    assert _reliability_level(source | {"evaluation_status": "hypothesis"}) == "unverified_hypothesis"
    previous = {"kind": "reviewed_historical_pattern", "text": "Rotation changes affected estimated minutes.",
                "value": {"dates": 4, "sample_size": 17}, "provenance": {"pattern_id": "historic-rotation"}}
    first = source | {"supporting_evidence": [previous], "source_run_id": "archived"}
    second = first | {"source_run_id": "later-duplicate"}
    patterns = _source_patterns([first, second])
    assert len(patterns) == 1 and patterns[0]["sample_size"] == 17


def test_report_and_forecast_grading_are_independent_of_legacy_memory_errors(tmp_path, monkeypatch):
    store = AnalysisStore(tmp_path, "simulation")
    legacy = store.start({"mode": "legacy"}, now=CREATED)["id"]
    game, forecast, _, _, _ = _prepared("0022600010", CREATED, TIP)
    with store.worker(legacy, now=CREATED):
        store.finish(legacy, "completed", {"markdown": "Original report"}, games=[game], forecasts=[forecast], now=CREATED)
    assert run_memory(store, legacy, at=TIP) == []
    view = _Boxes(game)
    view.release(game, FIRST_BOX)

    def fail(*args):
        raise ValueError("Unexpected legacy memory shape")

    monkeypatch.setattr("src.phase5.memory.review_memory", fail)
    assert _settle(tmp_path, view, FIRST_BOX)["updated"] == 1
    reopened = store.get(legacy)
    assert reopened["settlement"]["forecasts"][0]["status"] == "won"
    assert reopened["report"]["markdown"] == "Original report"
