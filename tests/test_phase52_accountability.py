"""Analyst accountability uses pregame definitions and independent verified revisions."""

import pandas as pd

from src.phase5.accountability import analyst_profiles, backfill_accountability, postgame_review
from src.phase5.explanation import FINDINGS, explain_postgame
from src.phase5.settlement import refresh_settlements
from src.phase5.store import AnalysisStore
from src.phase42.slate import SlateLeg


GAME = "0022600300"
PUBLICATION = "2026-12-16T00:00:00.000000+00:00"
TIP = "2026-12-16T01:00:00.000000+00:00"
RESULT = "2026-12-16T04:00:00.000000+00:00"
REVISION = "2026-12-16T05:00:00.000000+00:00"


def _setup(store):
    game = {"game_id": GAME, "home_team_id": 1, "away_team_id": 2, "tipoff_at": TIP, "retrieved_at": PUBLICATION,
            "status": "scheduled"}
    key = {"game_id": GAME, "team_id": 1, "player_id": 7}
    points = key | {"market_type": "player_prop", "stat": "pts", "operator": ">", "threshold": 20, "probability": .60}
    home = {"game_id": GAME, "market_type": "moneyline", "team_id": 1, "probability": .70}
    points, home = (row | SlateLeg.parse(row).to_dict() for row in (points, home))
    forecast = {"id": "combination", "legs": [points, home], "probability": .45, "cutoff_at": PUBLICATION}
    expectations = [
        key | {"id": eid, "cutoff_at": PUBLICATION, "evidence_refs": [eid], "subject": "player",
               "metric": metric, "evidence_kind": "saved_player_projection", "expected": expected, "interval": bounds}
        for eid, metric, expected, bounds in (
            ("minutes", "minutes", 30, [28, 32]), ("attempts", "fga", 13, [12, 14]), ("point", "pts", 24, None))
    ]
    rows = {"minutes": ("statistical_projection", "projected_minutes", "Expected minutes", 30),
            "attempts": ("statistical_projection", "opportunities", "Expected field-goal attempts", 13),
            "point": ("statistical_projection", "player_statistics", "Expected points", 24),
            "history": ("observed", "player_statistics", "Verified previous game total", 17),
            "future": ("observed", "player_statistics", "Future fixture", 40),
            "safeguard": ("selection_abstention", "model_forecasts", "Research endorsement withheld",
                          {"reasons": ["experimental_joint_model"]})}
    evidence = {eid: {"id": eid, "candidate_id": "combination", "kind": kind, "tool": tool, "text": note,
                      "value": value, "provenance": {"retrieved_at": RESULT if eid == "future" else PUBLICATION}}
                for eid, (kind, tool, note, value) in rows.items()}
    candidate = {"id": "combination", "title": "Home win and player points", "kind": "joint", "legs": forecast["legs"],
                 "evidence_ids": list(evidence), "contradicting_evidence": ["safeguard"]}
    snapshot = {"cutoff_at": PUBLICATION, "games": [game], "candidates": [candidate], "evidence": evidence}
    citations = [
        {"agent_id": role, "candidate_id": "combination", "evidence_id": eid,
         "position": "contradicting" if eid == "safeguard" else "supporting"}
        for role, eid in (("offensive", "attempts"), ("offensive", "attempts"), ("offensive", "point"),
                          ("offensive", "future"), ("offensive", "history"), ("injury_rotation", "minutes"),
                          ("skeptic", "safeguard"))
    ]
    citations[-3]["value"] = 95
    analysts = {role: {"state": "completed", "model": "qwen3:8b", "conditions": []}
                for role in ("offensive", "skeptic", "injury_rotation", "head")}
    analysts["offensive"]["conditions"] = [{"candidate_id": "combination", "conclusion": "Spacing could improve."}]
    report = {"snapshot": snapshot, "model": {"name": "qwen3:8b", "digest": "digest"}, "analysis": {
        "analysts": analysts, "verified_claims": citations, "rejected_claims": [
            {"agent_id": "offensive", "candidate_id": "combination", "evidence_id": "made_up", "reason": "unknown_evidence"}],
        "metrics": {"call_metrics": [{"agent_id": "offensive", "elapsed_seconds": 3.5},
                                     {"agent_id": "offensive", "elapsed_seconds": 1.5}]},
        "discussion": [{"id": "test-challenge", "agent_id": "skeptic", "kind": "challenge",
                        "candidate_id": "combination", "evidence_ids": ["safeguard"], "finding": "Joint model is experimental."}],
        "disagreements": [{"challenge_id": "test-challenge", "status": "unresolved"}]},
        "final_prediction": {"status": "abstained", "alternatives": [forecast], "summary": "Paper research only."}}
    store.start({"mode": "quick"}, run_id="analysis", now=PUBLICATION)
    with store.worker("analysis", now=PUBLICATION):
        registered = forecast | {"selection_role": "alternative", "consolidated_prediction": forecast}
        saved = store.finish("analysis", "completed", report, games=[game], forecasts=[registered],
                             expectations=expectations, now=PUBLICATION)
    return game, saved


class _Boxes:
    def __init__(self, game):
        self.tables = {"games": [game], "box_versions": [], "players": [], "teams": []}

    def read(self, name):
        return pd.DataFrame(self.tables.get(name, []))

    def finish(self, at, *, revision, minutes, attempts, points, played=True):
        game = self.tables["games"][0]
        self.tables["games"].append(game | {"status": "final", "actual_tipoff_at": TIP, "completed_at": RESULT,
                                           "retrieved_at": at})
        common = {"game_id": GAME, "revision": revision, "retrieved_at": at}
        self.tables["box_versions"].append(common)
        self.tables["players"].append(common | {"player_id": 7, "team_id": 1, "played": played,
                                                "pts": points, "minutes": minutes, "fga": attempts})
        self.tables["teams"].extend(common | {"team_id": team, "pts": value} for team, value in ((1, 110), (2, 102)))


def _evaluate(tmp_path, view, at):
    from types import SimpleNamespace

    settings = SimpleNamespace(phase1=SimpleNamespace(root=tmp_path), environment="simulation")
    return refresh_settlements(settings, view, now=at)


def _profiles(store, at):
    return {row["analyst_id"]: row for row in analyst_profiles(store, as_of=at)}


def test_manual_explanation_requires_verified_evidence_and_retries_once(tmp_path):
    class LocalClient:
        def __init__(self):
            self.calls = 0

        def chat(self, model, messages, schema, **limits):
            assert model == "qwen3:8b" and limits["max_tokens"] == 260
            reference = schema["properties"]["sections"]["items"]["properties"]["evidence_ids"]["items"]["enum"][0]
            self.calls += 1
            finding = FINDINGS["loss"] if self.calls == 1 else FINDINGS["combination"]
            return {"sections": [{"finding": finding, "evidence_ids": [reference]}]}, {}

    store = AnalysisStore(tmp_path, "simulation")
    game, _ = _setup(store)
    client = LocalClient()
    pending = explain_postgame(postgame_review(store, "analysis", as_of=PUBLICATION), model="qwen3:8b", client=client)
    assert pending["status"] == "no_evidence" and client.calls == 0

    view = _Boxes(game)
    view.finish(RESULT, revision="box-one", minutes=24, attempts=14, points=18)
    _evaluate(tmp_path, view, RESULT)
    review = postgame_review(store, "analysis", as_of=RESULT)
    result = explain_postgame(review, model="qwen3:8b", client=client)
    assert result["status"] == "completed" and client.calls == 2
    assert result["sections"][0]["evidence"][0]["observation"]["status"] == "lost"
    assert postgame_review(store, "analysis", as_of=RESULT) == review


def test_role_receipts_reject_invalid_values_and_keep_distinct_specialties(tmp_path):
    store = AnalysisStore(tmp_path, "simulation")
    assert len(analyst_profiles(store, as_of=PUBLICATION)) == 9
    assert not store.path.exists()
    _setup(store)
    profiles = _profiles(store, PUBLICATION)
    role = profiles["offensive"]
    assert role["completed_sessions"] == 1 and role["sessions"] == 1
    assert role["verified_factual_claims"] == 2
    assert role["rejected_by_reason"] == {"claim_value_differs_from_frozen_evidence": 1,
                                         "evidence_after_research_cutoff": 1, "unknown_evidence": 1}
    assert role["measurable_predictions"] == 2 and role["unresolved_predictions"] == 2
    assert role["claim_classifications"]["subjective_interpretation"] == 1
    assert role["average_execution_seconds"] == 5
    assert role["model_versions"][0]["digest"] == "digest"
    assert profiles["skeptic"]["successful_challenges"] == 1
    assert profiles["skeptic"]["specialty_metrics"]["discussion_resolutions"] == {"unresolved": 1}
    assert profiles["head"]["specialty_metrics"]["displayed_commitment_checks"] == {"matched": 1}


def test_final_result_and_underlying_expectations_are_graded_and_revised_independently(tmp_path):
    store = AnalysisStore(tmp_path, "simulation")
    game, saved = _setup(store)
    view = _Boxes(game)
    view.finish(RESULT, revision="box-one", minutes=24, attempts=14, points=18)
    assert _evaluate(tmp_path, view, RESULT)["updated"] == 1
    initial = postgame_review(store, "analysis", as_of=RESULT)
    case = initial["forecasts"][0]
    assert initial["status"] == "evaluated" and initial["forecasts"][0]["status"] == "lost"
    assert case["probability"] == .45 and case["legs"][0]["probability"] == .60
    assert case["leg_counts"]["won"] == 1 and case["leg_counts"]["lost"] == 1
    assert initial["displayed_commitment_matches"] == {"combination": True}
    assert initial["summary"]["expectations"] == {"correct": 1, "incorrect": 1, "unscored_point_estimate": 1}
    assert initial["attributions"][0]["factor"] == "playing_time"
    assert all(row["factor"] != "shot_attempts" for row in initial["attributions"])
    assert initial["assumptions"][0]["status"] == "unscored"
    profile = _profiles(store, RESULT)
    assert profile["offensive"]["correct_measurable_predictions"] == 1
    assert profile["offensive"]["unscored_observations"] == 1
    assert profile["injury_rotation"]["incorrect_measurable_predictions"] == 1
    assert profile["head"]["correct_measurable_predictions"] == 0
    view.finish(REVISION, revision="box-two", minutes=30, attempts=10, points=24)
    assert _evaluate(tmp_path, view, REVISION)["updated"] == 1
    updated = postgame_review(AnalysisStore(tmp_path, "simulation"), "analysis", as_of=REVISION)
    assert updated["forecasts"][0]["status"] == "won"
    assert updated["revision"] != initial["revision"]
    assert _profiles(store, REVISION)["offensive"]["incorrect_measurable_predictions"] == 1
    assert _profiles(store, REVISION)["injury_rotation"]["correct_measurable_predictions"] == 1
    assert postgame_review(store, "analysis", as_of=RESULT) == initial
    assert postgame_review(store, "analysis", as_of=PUBLICATION) is None
    assert store.get("analysis")["publication"] == saved["publication"]
    assert _evaluate(tmp_path, view, REVISION)["updated"] == 0


def test_backfill_uses_archived_receipts_and_keeps_void_facts_unscored(tmp_path, monkeypatch):
    store = AnalysisStore(tmp_path, "simulation")
    with monkeypatch.context() as legacy:
        legacy.setattr("src.phase5.accountability.record_report", lambda *args: False)
        legacy.setattr("src.phase5.accountability.record_grade", lambda *args: False)
        game, saved = _setup(store)
        view = _Boxes(game)
        view.finish(RESULT, revision="dnp", minutes=0, attempts=0, points=0, played=False)
        assert _evaluate(tmp_path, view, RESULT)["updated"] == 1
    assert postgame_review(store, "analysis", as_of=RESULT) is None
    assert backfill_accountability(store) == {"considered": 1, "reports": 1, "reviews": 1}
    assert backfill_accountability(store) == {"considered": 0, "reports": 0, "reviews": 0}
    review = postgame_review(store, "analysis", as_of=RESULT)
    assert review["forecasts"][0]["status"] == "void"
    assert review["forecasts"][0]["leg_counts"]["void"] == 1
    assert review["forecasts"][0]["adjusted_research_outcome"] == "won"
    assert review["summary"]["expectations_by_availability"] == {"void": 3}
    assert review["attributions"][0]["factor"] == "player_non_participation"
    assert _profiles(store, RESULT)["injury_rotation"]["incorrect_measurable_predictions"] == 0
    assert store.get("analysis")["publication"] == saved["publication"]


def test_background_report_worker_materializes_missing_reviews(tmp_path, monkeypatch):
    from dataclasses import replace

    from src.phase2.config import ServiceSettings
    from src.phase43.reports import ReportWorker

    settings = replace(ServiceSettings.load(root=tmp_path), environment="simulation")
    worker = ReportWorker(settings)
    store = worker.archive
    with monkeypatch.context() as legacy:
        legacy.setattr("src.phase5.accountability.record_report", lambda *args: False)
        legacy.setattr("src.phase5.accountability.record_grade", lambda *args: False)
        game, saved = _setup(store)
        view = _Boxes(game)
        view.finish(RESULT, revision="box-one", minutes=24, attempts=14, points=18)
        _evaluate(tmp_path, view, RESULT)
    assert postgame_review(store, "analysis", as_of=RESULT) is None
    monkeypatch.setattr("src.phase45.store.refresh", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.phase45.claims.grade_claims", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.phase43.reports.write_report", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.phase46.registry.refresh_registry", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.phase5.settlement.refresh_settlements", lambda *args, **kwargs: None)
    try:
        worker._save(worker.store.view(), {}, RESULT, evaluated=False)
    finally:
        worker.close()
    assert postgame_review(store, "analysis", as_of=RESULT)["forecasts"][0]["status"] == "lost"
    assert store.get("analysis")["publication"] == saved["publication"]
