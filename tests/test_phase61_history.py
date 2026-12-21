"""Archived AI choices and calibration use only the original pregame contracts."""

import pytest

from src.phase42.slate import SlateLeg
from src.phase5.store import AnalysisStore
from src.phase61.history import prediction_history, summarize_records


PREGAME = "2026-12-20T01:00:00+00:00"
PUBLISHED = "2026-12-20T01:15:00+00:00"
TIPOFF = "2026-12-20T02:00:00+00:00"
FINAL = "2026-12-20T05:00:00+00:00"
CORRECTED = "2026-12-20T06:00:00+00:00"
GAMES = [
    {"game_id": "a", "tipoff_at": TIPOFF, "home_team_id": 1, "away_team_id": 2},
    {"game_id": "b", "tipoff_at": TIPOFF, "home_team_id": 3, "away_team_id": 4},
]


def _forecast(identifier, role, probability, *, side, marginal, stat="moneyline"):
    legs = [
        SlateLeg("a", "moneyline", team_id=side).to_dict() | {"probability": marginal, "condition": f"Team {side} to win"},
        SlateLeg("b", stat, threshold=205 if stat == "game_total" else 0, team_id=3 if stat == "moneyline" else None)
        .to_dict() | {"probability": .70, "condition": "Second condition"},
    ]
    original = {"id": identifier, "cutoff_at": PREGAME, "legs": legs, "probability": probability}
    card = original | {"validated_combination": role == "primary", "title": f"Frozen {identifier}",
                       "summary": f"Original reasoning for {identifier}"}
    if role == "alternative":
        card["research_only"] = True
    return original | {"selection_role": role, "consolidated_prediction": card}


def _publish(store, forecasts, *, register=True, published=PUBLISHED, mode="deep"):
    request = {"register": register, "mode": mode, "model": "qwen3:8b"}
    run = store.start(request, now=PREGAME)["id"]
    with store.worker(run, now=PREGAME):
        return store.finish(run, "completed", games=GAMES, forecasts=forecasts, now=published)


def _grade(store, run, snapshot, results, at):
    cases = []
    for source in snapshot["forecasts"]:
        per_leg, status, exact = results[source["id"]]
        cases.append(source | {"status": status, "outcome": exact, "legs": [
            leg | {"status": result, "actual_value": 8 if result == "won" else -8,
                   "box_revision": f"box-{at}", "observed_at": at}
            for leg, result in zip(source["legs"], per_leg, strict=True)
        ]})
    context = {"a": {"status": "final", "box_revision": f"box-{at}", "observed_at": at,
                     "home_score": 106, "away_score": 98}}
    assert store.append_grade(run, at, {"evaluated_at": at, "forecasts": cases, "game_context": context})


def test_public_history_preserves_original_choices_and_revision_boundaries(tmp_path):
    store = AnalysisStore(tmp_path)
    main = _forecast("main", "primary", .60, side=1, marginal=.80)
    alternative = _forecast("other", "alternative", .15, side=2, marginal=.20)
    saved = _publish(store, [main, alternative])
    run, publication = saved["id"], saved["publication"]
    assert publication["forecasts"][0]["selection_role"] == "primary"
    before = prediction_history(store, as_of=PREGAME)
    assert before["records"] == []
    pending = prediction_history(store, as_of=PUBLISHED)
    assert pending["summary"]["published"] == 2 and pending["summary"]["pending"] == 2
    assert pending["summary"]["brier"] is None
    assert all(row["day"] == "2026-12-19" for row in pending["records"])

    _grade(store, run, publication, {
        "main": (("won", "won"), "won", 1), "other": (("lost", "won"), "lost", 0),
    }, FINAL)
    report = prediction_history(store, as_of=FINAL)
    summary = report["summary"]
    assert (summary["published"], summary["settled"], summary["wins"], summary["losses"]) == (2, 2, 1, 1)
    assert summary["success_rate"] == .50 and summary["average_probability"] == .375
    assert summary["calibration_gap"] == -.125 and summary["brier"] == pytest.approx(.09125)
    assert summary["leg_accuracy"]["n"] == 3 and summary["leg_accuracy"]["won"] == 2
    assert summary["independent"]["n"] == 1
    assert report["categories"]["moneyline"]["n"] == 3
    main_row = next(row for row in report["records"] if row["role"] == "primary")
    assert main_row["reasoning"] == "Original reasoning for main"
    assert main_row["game_context"]["a"]["home_score"] == 106
    assert main_row["legs"][0]["actual_value"] == 8
    assert summarize_records(report["records"])["summary"] == summary
    filtered = prediction_history(store, as_of=FINAL, start="2026-12-19", end="2026-12-19",
                                  statuses=("lost",), roles=("alternative",), leg_counts=(2,),
                                  categories=("moneyline",), modes=("deep",))
    assert [row["id"] for row in filtered["records"]] == ["other"]
    assert prediction_history(store, as_of=FINAL, categories=("pts",))["records"] == []

    _grade(store, run, publication, {
        "main": (("lost", "won"), "lost", 0), "other": (("won", "won"), "won", 1),
    }, CORRECTED)
    replayed = prediction_history(store, as_of=FINAL)["records"]
    corrected = prediction_history(store, as_of=CORRECTED)["records"]
    assert [(row["id"], row["status"]) for row in replayed] != [(row["id"], row["status"]) for row in corrected]
    assert [row["original"] for row in replayed] == [row["original"] for row in corrected]
    with pytest.raises(ValueError, match="cannot be changed"):
        store.finish(run, "failed", now=CORRECTED, report={})


def test_frozen_card_can_recover_its_role_and_late_choices_are_excluded(tmp_path):
    store = AnalysisStore(tmp_path)
    original = _forecast("legacy-main", "primary", .60, side=1, marginal=.80)
    original.pop("selection_role")
    valid = _publish(store, [original])
    late = _publish(store, [original], published=TIPOFF)
    not_registered = _publish(store, [original], register=False)
    assert valid["publication"]["forecasts"] and not late["publication"]["forecasts"]
    assert not_registered["request"]["register"] is False
    report = prediction_history(store, as_of=FINAL)
    assert [(row["run_id"], row["role"]) for row in report["records"]] == [(valid["id"], "primary")]

    _grade(store, valid["id"], valid["publication"], {"legacy-main": (("lost", "push"), "lost", None)}, FINAL)
    report = prediction_history(store, as_of=FINAL)
    assert report["summary"]["settled"] == report["summary"]["losses"] == 1
    assert report["summary"]["scored"] == 0 and report["summary"]["log_loss"] is None


def test_missing_or_tampered_results_remain_unscored(tmp_path):
    store = AnalysisStore(tmp_path)
    saved = _publish(store, [_forecast("main", "primary", .60, side=1, marginal=.80)])
    source, = saved["publication"]["forecasts"]
    grade = source | {"probability": .61, "status": "won", "outcome": 1, "legs": [
        leg | {"status": "won", "actual_value": 5, "observed_at": FINAL, "box_revision": "verified"}
        for leg in source["legs"]
    ]}
    assert store.append_grade(saved["id"], "mismatch", {"evaluated_at": FINAL, "forecasts": [grade]})
    report = prediction_history(store, as_of=FINAL)
    row, = report["records"]
    assert row["status"] == "pending" and row["probability"] == .60 and report["summary"]["scored"] == 0
    assert row["legs"][0]["status"] == "pending" and "actual_value" not in row["legs"][0]
