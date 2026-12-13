"""Selection reliability checks exercise saved forecasts, chronology, and abstention reasons."""
from datetime import date, timedelta
import json

import pytest

from src.phase42.service import IntelligenceStore
from src.phase46.selection import (Condition, HistoricalFilter, Slate, _selected, equivalent_frozen_threshold,
                                   review_selection, summarize_reviews)


@pytest.mark.parametrize(("stat", "line", "operator", "equivalent"), [
    ("pts", 19.5, ">", True),
    ("pts", 19.5, "<", True),
    ("reb", 4, "<=", True),
    ("reb", 5, "<", True),
    ("ast", 3, ">=", True),
    ("ast", 3, ">", False),
    ("ast", 3, "=", False),
    ("fta", 3.5, ">", False),
])
def test_exact_threshold_equivalence_checks_only_the_same_integer_event(stat, line, operator, equivalent):
    assert equivalent_frozen_threshold({"stat": stat, "threshold": line, "operator": operator}) is equivalent


def test_unvalidated_probabilities_abstain_without_altering_paper_forecast():
    game = {"game_id": "game", "market_type": "spread", "validation_status": "shadow"}
    player = {"game_id": "game", "market_type": "player_prop", "validation_status": "shadow", "stat": "pts",
              "threshold": 19.5, "operator": ">", "player_id": 80, "historical_support": 5}
    forecast = {"legs": [player, game], "probability": .43, "validation_status": "shadow"}
    evidence = {("game", 80): {"availability_evidence": "questionable", "data_warnings": ["stale_roster"]}}
    review = review_selection(forecast, evidence, min_player_games=12)
    assert review["status"] == "abstained"
    assert set(review["reasons"]) == {"experimental_team_probability", "experimental_probability_at_validated_condition",
        "participation_uncertain", "insufficient_comparable_history", "stale_player_context",
        "joint_probability_lacks_production_validation"}
    assert forecast["probability"] == .43 and "selection_review" not in forecast
    assert summarize_reviews([])["status"] == "insufficient_eligible_candidates"
    report = summarize_reviews([forecast | {"selection_review": review}])
    assert report["abstained"] == 1 and report["endorsed"] == 0
    assert summarize_reviews([forecast | {"selection_review": review}] * 2)["reasons"]["participation_uncertain"] == 2


def test_approved_candidate_may_be_endorsed_with_current_inputs():
    player = {"game_id": "123", "market_type": "player_prop", "validation_status": "validated_production",
              "stat": "pts", "threshold": 19.5, "operator": ">", "player_id": 80, "historical_support": 18}
    result = review_selection({"legs": [player], "validation_status": "validated_production"},
                              {("123", 80): {"availability_evidence": "available"}}, min_player_games=12)
    assert result["status"] == "endorsed" and not result["reasons"]


def _fit_slate(day):
    observations = tuple(Condition(f"{day}/{index}", day, "player:pts", ">", .75, .6, 18, 8., False)
                         for index in range(10))
    events = {row.event: 0 for row in observations}
    return Slate(day, observations, events, frozenset(events), ())


def test_reliability_filter_detects_overestimation_and_cannot_read_holdout_labels():
    start = date.fromisoformat("2026-01-01")
    slates = [_fit_slate((start + timedelta(days=day)).isoformat()) for day in range(6)]
    model = HistoricalFilter(slates, max_gap=.06)
    later = _fit_slate("2026-02-12")
    held = _selected(later, "existing")
    assert len(held) == 10
    assert model.reasons(held[0]) == ("earlier_region_overestimation",)
    assert _selected(later, "fitted_reliability", model) == []
    with pytest.raises(ValueError, match="precede"):
        model.reasons(slates[-1].menu[0])
    under_supported = HistoricalFilter(slates[:-1], max_gap=.06)
    assert under_supported.reasons(held[0]) == ()


def test_selection_checkpoint_keeps_first_review_for_a_pregame_occurrence(tmp_path):
    store = IntelligenceStore(tmp_path)
    review = summarize_reviews([])
    store.save_selection_review("7", "today", review | {"abstained": 0})
    store.save_selection_review("7", "today", review | {"abstained": 10})
    store.save_selection_review("7", "tomorrow", review | {"abstained": 3})
    saved = {item["scheduled_tipoff_at"]: item for item in
             (json.loads(path.read_text()) for path in store.root.glob("selection-reviews/7/*.json"))}
    assert {tip: item["abstained"] for tip, item in saved.items()} == {"today": 0, "tomorrow": 3}
