"""Test consolidated predictions against fixed statistical evidence and publication clocks."""

import pytest

from src.phase42.slate import SlateLeg
from src.phase5.final_prediction import coherent_probability, combination_card, final_prediction, joint_allowed
from src.phase5.report import reconcile_publication, render_report
from src.phase5.runner import _records
from src.phase5.settings import research_request
from src.phase5.settlement import publication_at


AT = "2026-12-13T22:00:00+00:00"
TIPS = ("2026-12-13T23:00:00+00:00", "2026-12-14T00:00:00+00:00")
GAMES = [
    {"game_id": "0022600352", "tipoff_at": TIPS[0], "home_team_id": 2, "away_team_id": 3},
    {"game_id": "0022600353", "tipoff_at": TIPS[1], "home_team_id": 4, "away_team_id": 5},
]


def _case(validated=False):
    marker = "validated_production" if validated else "shadow"
    legs = [
        SlateLeg("0022600352", "player_prop", "pts_reb_ast", 28.5, ">", 20, 2).to_dict(),
        SlateLeg("0022600353", "spread", threshold=-3.5, team_id=5).to_dict(),
    ]
    legs = [row | {"probability": p, "tipoff_at": tip, "validation_status": marker, "cutoff_at": AT,
                   "condition": title, "expected": expected, "availability": "available"}
            for row, p, tip, title, expected in zip(legs, [.66, .58], TIPS,
                                                  ["Player A Over 28.5 points + rebounds + assists", "Away team covers -3.5"],
                                                  [30.2, 4.8], strict=True)]
    review = {"status": "endorsed", "reasons": []} if validated else {
        "status": "abstained", "reasons": ["joint_probability_lacks_production_validation"],
    }
    source = {"legs": legs, "probability": .33, "independence": .3828, "cutoff_at": AT,
              "game_ids": [game["game_id"] for game in GAMES], "validation_status": marker,
              "probability_calibrated": validated, "selection_review": review, "mc_interval": [.31, .35],
              "model_version": "frozen-joint", "simulation_samples": 5000, "scope": "cross_game"}
    combo = combination_card("joint-a", source, legs, at=AT, quote_max_age=20)
    finding = {"id": "support-1", "text": "The saved scenario uses the same lineup receipt."}
    candidate = {"id": "joint-a", "title": "Two-game statistical conditions", "combination": combo, "kind": "joint",
                 "evidence_ids": ["support-1"], "contradicting_evidence": ["support-1"],
                 "settlement": {"forecast": {"id": "joint-a", "legs": legs, "probability": .33, "cutoff_at": AT}}}
    snapshot = {"cutoff_at": AT, "timezone": "America/Chicago", "games": GAMES,
                "candidates": [candidate], "evidence": {finding["id"]: finding}}
    analysis = {"analysts": {"head": {"conditions": [{"candidate_id": "joint-a", "assessment": "supporting",
                                                     "conclusion": "Availability uncertainty remains."}]}},
                "head_decision": {"candidate_ids": ["joint-a"]},
                "verified_claims": [{"candidate_id": "joint-a", "evidence_id": finding["id"]}]}
    return snapshot, analysis


def test_shadow_combination_is_visible_with_original_probability_but_never_validated():
    snapshot, analysis = _case()
    request = research_request("quick", "qwen2.5:3b")
    final = final_prediction(snapshot, analysis, request)
    assert final["primary"] is None
    assert final["status"] == "abstained"
    card = final["alternatives"][0]
    assert card["selection_review"]["status"] == "abstained"
    assert card["probability"] == .33 and card["independence_probability"] == .3828
    assert card["fair_odds"]["decimal"] == pytest.approx(1 / .33) and card["market_odds"] is None
    assert card["legs"][0]["stat"] == "pts_reb_ast"
    report = render_report(snapshot, analysis | {"final_prediction": final}, request)
    assert report["markdown"].index("AI's Final Prediction") < report["markdown"].index("## Slate")
    assert "No Validated Combination Available" in report["text"]
    assert "Experimental paper combination" in report["text"]
    assert "Verified exact market odds unavailable" in report["text"]
    assert report["final_prediction"]["alternatives"][0]["id"] == "joint-a"


def test_validated_head_decision_requires_exact_readiness_and_respects_skeptic():
    snapshot, analysis = _case(validated=True)
    request = research_request("quick", "qwen2.5:3b", include_experimental=False)
    assert final_prediction(snapshot, analysis, request)["primary"]["id"] == "joint-a"
    analysis["analysts"]["skeptic"] = {"conditions": [{"candidate_id": "joint-a", "assessment": "reject"}]}
    assert final_prediction(snapshot, analysis, request)["primary"] is None
    analysis["analysts"].pop("skeptic")
    analysis["head_decision"].clear()
    assert final_prediction(snapshot, analysis, request)["primary"] is None
    snapshot["candidates"][0]["combination"]["probability_calibrated"] = False
    assert not final_prediction(snapshot, analysis, request)["alternatives"]


def test_combination_publication_preserves_joint_receipt_and_exact_cutoff():
    snapshot, analysis = _case(validated=True)
    request = research_request("deep", "qwen2.5:3b")
    final = final_prediction(snapshot, analysis, request)
    forecasts, expectations = _records(snapshot, analysis, final)
    early = publication_at(GAMES, forecasts, expectations, AT)
    forecast = early["forecasts"][0]
    assert forecast["selection_role"] == "primary"
    assert forecast["probability"] == forecast["consolidated_prediction"]["probability"] == .33
    assert forecast["consolidated_prediction"]["simulations"] == 5000
    assert forecast["analyst_claims"] == analysis["verified_claims"]
    assert not final_prediction(snapshot, analysis, request, assessed_at=TIPS[0])["alternatives"]
    late = publication_at(GAMES, forecasts, expectations, TIPS[0])
    assert not late["forecasts"]
    assert late["excluded"][0]["reason"] == "published_at_or_after_scheduled_tipoff"


def test_research_controls_constrain_categories_scope_length_and_probability():
    snapshot, _ = _case()
    model = snapshot["candidates"][0]["combination"]
    settings = research_request("deep", "qwen2.5:3b", game_ids=[game["game_id"] for game in GAMES],
                                leg_count=5, categories=("pts_reb_ast", "spread"), probability_range=(.20, .35))
    assert joint_allowed(model, settings)
    assert not joint_allowed(model, settings | {"research_scope": "player"})
    assert not joint_allowed(model, settings | {"excluded_categories": ("spread",)})
    assert not joint_allowed(model, settings | {"probability_range": (.34, .45)})
    with pytest.raises(ValueError):
        research_request("deep", "qwen2.5:3b", probability_range=(.7, .3))
    with pytest.raises(ValueError):
        research_request("deep", "qwen2.5:3b", game_ids=["unknown"])


def test_probability_bounds_and_publication_preserve_the_displayed_leg_contract():
    snapshot, analysis = _case(validated=True)
    request = research_request("deep", "qwen3:8b")
    final = final_prediction(snapshot, analysis, request)
    original = final["primary"]
    assert coherent_probability(original)
    assert not coherent_probability(original | {"probability": .9})
    assert not coherent_probability(original | {"probability": .01})
    assert not coherent_probability(original | {"independence_probability": .3})
    assert not coherent_probability(original | {"push_probability": .8})
    forecasts, expectations = _records(snapshot, analysis, final)
    wrong_legs = [original["legs"][0] | {"probability": .64}, original["legs"][1]]
    incorrect = forecasts[0] | {"consolidated_prediction": original | {"legs": wrong_legs}}
    receipt = publication_at(GAMES, [incorrect], expectations, AT)
    assert not receipt["forecasts"]
    assert receipt["excluded"][0]["reason"] == "displayed_forecast_mismatch"
    report = render_report(snapshot, analysis | {"final_prediction": final}, request)
    reconciled = reconcile_publication(report, receipt, request)
    assert reconciled["final_prediction"]["primary"] is None
    assert reconciled["final_prediction"]["status"] == "abstained"
    assert "No Validated Combination Available" in reconciled["markdown"]
