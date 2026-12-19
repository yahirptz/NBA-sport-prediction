"""Verify comparison cohorts against the same frozen contracts and verified box revisions."""

from datetime import timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from src.phase1.storage import timestamp
from src.phase42.slate import SlateLeg
from src.phase5.comparison import ARMS, audit_predictions, build_comparison, comparison_summary
from src.phase5.final_prediction import final_prediction
from src.phase5.runner import _records
from src.phase5.settings import research_request
from src.phase5.settlement import refresh_settlements
from src.phase5.store import AnalysisStore


def _snapshot(day=10):
    cutoff = f"2027-01-{day:02d}T19:00:00+00:00"
    tip = f"2027-01-{day:02d}T21:00:00+00:00"
    games = [{"game_id": f"002260{day:02d}0{index + 1}", "status": "scheduled", "tipoff_at": tip,
              "home_team_id": 100 + index * 2, "away_team_id": 101 + index * 2, "retrieved_at": cutoff}
             for index in range(2)]
    candidates = []
    for name, side, joint, first_marginal in (("a", "home", .44, .68), ("b", "away", .20, .32)):
        legs = [SlateLeg(game["game_id"], "moneyline", team_id=game[f"{club}_team_id"]).to_dict() |
                {"probability": marginal, "model_version": "frozen-1", "validation_status": "shadow"}
                for game, club, marginal in zip(games, [side, "home"], [first_marginal, .70], strict=True)]
        base = {"id": name, "cutoff_at": cutoff, "probability": joint, "legs": legs}
        candidate = {"id": name, "kind": "joint", "title": f"Combination {name}", "evidence_ids": [name],
                     "combination": base | {"game_ids": [game["game_id"] for game in games],
                                            "scope": "cross_game", "validated_combination": False,
                                            "model_version": "frozen-1", "validation_status": "shadow"},
                     "settlement": {"forecast": base}}
        candidates.append(candidate)
    return {"id": f"snapshot-{day}", "environment": "production", "cutoff_at": cutoff, "games": games,
            "timezone": "America/Chicago", "candidates": candidates,
            "evidence": {name: {"id": name, "text": f"Verified box record {name}", "stance": "supporting"}
                         for name in ("a", "b")}}


def _analysis(candidate):
    return {"status": "completed", "instructions_version": "test",
            "head_decision": {"candidate_ids": [candidate]},
            "verified_claims": [{"candidate_id": candidate, "evidence_id": candidate}],
            "metrics": {"calls": 3, "elapsed_seconds": 17, "prompt_eval_count": 40},
            "analysts": {"head": {"conditions": [{"candidate_id": candidate, "assessment": "supporting",
                                                 "conclusion": "The archived lineup supports the selection.",
                                                 "supporting": [candidate]}]}}}


def _publish(store, snapshot, *, offset=timedelta(minutes=10), alter=None):
    request = research_request("quick", "qwen3:8b")
    analyses = {name: _analysis("a" if name == "memory" else "b") for name in ARMS if name != "engine"}
    analyses["independent"].pop("head_decision")
    finished = timestamp(snapshot["cutoff_at"]) + offset
    study = build_comparison(snapshot, request, analyses, assessed_at=finished)
    final = final_prediction(snapshot, analyses["skepticism"], request, assessed_at=finished)
    forecasts, expectations = _records(snapshot, analyses["skepticism"], final)
    if alter:
        forecasts = alter(forecasts)
    run_id = store.start(request, now=snapshot["cutoff_at"])["id"]
    with store.worker(run_id, now=snapshot["cutoff_at"]):
        store.finish(run_id, "completed", {"comparison": study, "snapshot": snapshot,
                                           "analysis": analyses["skepticism"], "final_prediction": final},
                     games=snapshot["games"], forecasts=forecasts, expectations=expectations, now=finished)
    return run_id, study


class _Boxes:
    def __init__(self, games):
        self.tables = {"games": list(games), "box_versions": [], "players": [], "teams": []}

    def read(self, name):
        return pd.DataFrame(self.tables.get(name, ()))

    def record(self, game, home_win, *, revision="box-1"):
        tip = timestamp(game["tipoff_at"])
        observed = (tip + timedelta(hours=2)).isoformat()
        self.tables["games"].append(game | {"status": "final", "retrieved_at": observed,
                                           "actual_tipoff_at": tip.isoformat()})
        source = {"game_id": game["game_id"], "revision": revision, "retrieved_at": observed}
        self.tables["box_versions"].append(source)
        for side, points in (("home", 109 if home_win else 98), ("away", 98 if home_win else 109)):
            team = game[f"{side}_team_id"]
            self.tables["teams"].append(source | {"team_id": team, "pts": points})
            self.tables["players"].append(source | {"team_id": team, "player_id": team + 100,
                                                    "played": True, "minutes": 20, "pts": points})


def test_study_keeps_one_original_population_and_ignores_an_incomplete_treatment():
    snapshot = _snapshot()
    snapshot["candidates"][1]["combination"]["probability"] = .9
    request = research_request("quick", "qwen3:8b")
    study = build_comparison(snapshot, request, {"independent": _analysis("a"), "memory": {"status": "partial"}},
                             assessed_at=snapshot["cutoff_at"])
    assert [case["id"] for case in study["population"]] == ["a"]
    assert study["population"][0]["legs"][0]["probability"] == .68
    assert study["arms"]["engine"]["candidate_id"] == study["arms"]["independent"]["candidate_id"] == "a"
    assert study["arms"]["engine"]["paper_only"]
    assert study["arms"]["memory"]["status"] == "incomplete"
    assert study["arms"]["collaborative"]["status"] == "not_run"
    late = build_comparison(snapshot, request, {}, assessed_at=snapshot["games"][0]["tipoff_at"])
    assert late["status"] == "late"
    assert late["population_hash"] == study["population_hash"]


def test_prospective_comparison_scores_same_early_slates_against_verified_boxes(tmp_path):
    first, second = _snapshot(10), _snapshot(11)
    store = AnalysisStore(tmp_path, "production")
    earlier, study = _publish(store, first)
    _publish(store, first, offset=timedelta(minutes=15))
    _publish(store, second)
    assert study["arms"]["engine"]["candidate_id"] == "a"
    assert study["arms"]["independent"]["candidate_id"] == "b"
    assert study["arms"]["memory"]["candidate_id"] == "a"

    # Multiple overlapping sessions and a league-day boundary do not create extra independent samples.
    settings = SimpleNamespace(phase1=SimpleNamespace(root=tmp_path), environment="production")
    view = _Boxes([*first["games"], *second["games"]])
    pregame = comparison_summary(store, now="2027-01-11T20:00:00Z")
    assert pregame["registered_studies"] == 3
    assert pregame["unique_slates"] == 2 and pregame["overlapping_slate_repeats"] == 1
    assert pregame["matched_scored_studies"] == 0
    after = "2027-01-12T00:00:00Z"
    view.record(first["games"][0], True)
    refresh_settlements(settings, view, after)
    partial = comparison_summary(store, now=after)
    assert partial["arms"]["engine"]["observed"]["conditions"]["n"] == 1
    assert partial["arms"]["engine"]["observed"]["joint"]["n"] == 0
    view.record(first["games"][1], True)
    view.record(second["games"][0], False)
    view.record(second["games"][1], True)
    revised = "2027-01-12T00:01:00Z"
    refresh_settlements(settings, view, revised)
    summary = comparison_summary(store, now=revised)
    assert summary["matched_scored_studies"] == summary["matched_game_day_groups"] == 2
    assert summary["arms"]["engine"]["matched"]["joint"]["mean_probability"] == .44
    assert summary["arms"]["engine"]["matched"]["joint"]["rate"] == .5
    expected_difference = ((.44 - 1) ** 2 + .44 ** 2 - .20 ** 2 - (.20 - 1) ** 2) / 2
    paired = summary["paired_vs_engine"]["independent"]
    assert paired["average_brier_improvement"] == pytest.approx(expected_difference)
    assert paired["grouped_interval"]["lower"] <= paired["average_brier_improvement"] <= paired["grouped_interval"]["upper"]
    assert paired["mean_leg_overlap"] == pytest.approx(1 / 3)
    assert summary["paired_vs_engine"]["memory"]["same_selection"] == 2
    assert len(store.grades(earlier)) == 2

    audit = audit_predictions(store, now=revised)
    assert audit["official_combinations"] == 6
    assert audit["displayed"] == 3 and audit["issues"] == {}
    first_shown = next(case for case in audit["sessions"][0]["combinations"] if case["displayed"])
    assert first_shown["display_matches_publication"]
    assert first_shown["original"]["probability"] == .20 and first_shown["status"] == "lost"


def test_changed_pregame_contract_and_historical_demo_are_not_scored(tmp_path):
    snapshot = _snapshot()
    store = AnalysisStore(tmp_path, "production")
    _publish(store, snapshot, alter=lambda forecasts: [forecasts[0] | {"probability": .50}, forecasts[1]])
    summary = comparison_summary(store, now="2027-01-11T20:00:00Z")
    assert summary["registered_studies"] == 0
    assert summary["issues"] == {"publication_mismatch": 1}
    historical = AnalysisStore(tmp_path, "simulation")
    _publish(historical, snapshot)
    assert comparison_summary(historical)["registered_studies"] == 0
    assert not audit_predictions(historical)["sessions"]
