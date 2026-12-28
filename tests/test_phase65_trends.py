"""Point-in-time player trends preserve exact outcomes and sample sizes."""

import json

import pandas as pd
import pytest

from src.phase65.trends import TrendEngine, _adjust, _backtest_timeline, _outcome


class LocalView:
    def __init__(self, **tables):
        self.tables = {name: pd.DataFrame(records) for name, records in tables.items()}

    def read(self, table):
        return self.tables.get(table, pd.DataFrame())


def _box(day, value, *, player=1, opponent=3, played=True, revision="r", available=None, **extra):
    game_id = f"002{day[2:4]}0{day[-2:]}{day[5:7]}"
    known = available or f"{day}T23:00:00Z"
    return {"game_id": game_id, "game_date": day, "player_id": player, "team_id": 2, "opponent_id": opponent,
            "pts": value, "reb": 4, "ast": 3, "minutes": 29, "fga": 14, "fta": 3, "usage_pct": 23, "played": played,
            "revision": revision, "retrieved_at": known, "home": True, "started": True, **extra}


def _view(records, **other):
    versions = [dict(game_id=entry["game_id"], revision=entry["revision"], retrieved_at=entry["retrieved_at"])
                for entry in records if entry["player_id"] == 1]
    return LocalView(players=records, box_versions=versions, **other)


def _leg(**extra):
    return {"player_id": 1, "stat": "pts", "operator": ">", "threshold": 5, **extra}


def _split(report, key):
    return next(item for item in report["splits"] if item["key"] == key)


def test_history_and_splits_include_verified_zeroes_pushes_and_explicit_teammate_absence():
    records = [_box("2025-12-14", 10), _box("2026-12-11", 0), _box("2026-12-12", 5, home=False),
               _box("2026-12-14", 7, started=False, opponent=4), _box("2026-12-15", 9),
               _box("2026-12-16", 25, available="2026-12-19T04:00:00Z"),
               _box("2026-12-11", None, player=9, played=False), _box("2026-12-12", 18, player=9)]
    engine = TrendEngine(_view(records), "2026-12-18T18:00:00Z")
    report = engine.research(_leg(opponent_id=3, teammate_ids=[9], team_id=2, home=True, started=True))
    assert [row["value"] for row in report["logs"]] == [10, 0, 5, 7, 9]
    assert report["baseline"]["hits"] == 3 and report["baseline"]["n"] == 4 and report["baseline"]["pushes"] == 1
    assert report["baseline"]["rate"] == .75
    assert _split(report, "previous_season")["hits"] == 1
    assert _split(report, "away")["pushes"] == 1
    assert _split(report, "bench")["hits"] == 1
    assert _split(report, "same_opponent")["appearances"] == 4
    assert _split(report, "rest_one_day")["mean"] == 7
    assert _split(report, "back_to_back")["appearances"] == 2
    assert _split(report, "comparable_matchups")["criteria"] == {"home": True, "started": True}
    assert _split(report, "without_teammate:9")["game_ids"] == [records[1]["game_id"]]
    assert _split(report, "without_teammate:9")["validation"]["status"] == "insufficient_history"
    json.dumps(report, allow_nan=False)


def test_period_gap_breaks_streak_and_missing_results_are_not_counted_as_zero():
    entries = [_box(f"2026-12-{day:02d}", 16) for day in range(10, 17)]
    observed = [0, 2, None, 3, 2, 8, 6]
    labels = [{"game_id": game["game_id"], "period": "q1", "market": "pts", "subject_id": 1, "actual": result,
               "box_revision": "r", "event_revision": "e", "source_kind": "verified_event_fixture",
               "available_at": game["retrieved_at"], "opportunity_fga": 3}
              for game, result in zip(entries, observed, strict=True) if result is not None]
    engine = TrendEngine(_view(entries), "2026-12-17T21:00:00Z", period_results=pd.DataFrame(labels))
    report = engine.research(_leg(period="q1"))
    assert [item["value"] for item in report["logs"]] == [0, 2, 3, 2, 8, 6]
    assert report["missing_games"] == [{"game_id": entries[2]["game_id"], "game_date": "2026-12-12"}]
    assert _split(report, "last_5")["appearances"] == 4
    transitions = {item["key"]: item for item in report["transitions"]}
    assert len(transitions["after_2_under"]["logs"]) == 1
    assert [item["value"] for item in transitions["after_2_under"]["logs"][0]["previous"]] == [3, 2]
    assert transitions["after_2_under"]["logs"][0]["following"]["value"] == 8
    assert transitions["after_2_under"]["validation"]["status"] == "insufficient_history"
    assert report["workload"]["metrics"]["opportunity_fga"]["recent_n"] == 4


def test_later_box_revision_and_future_period_receipt_cannot_enter_frozen_report():
    initial = _box("2026-12-15", 10)
    later = initial | {"revision": "later", "pts": 45, "retrieved_at": "2026-12-19T21:00:00Z"}
    records = [initial, later]
    labels = [dict(game_id=initial["game_id"], period="q1", market="pts", subject_id=1, actual=2,
                   box_revision="r", available_at="2026-12-18T21:00:00Z")]
    engine = TrendEngine(_view(records), "2026-12-17T19:00:00Z", period_results=pd.DataFrame(labels))
    assert engine.history(_leg())[0]["value"] == 10
    assert engine.history(_leg(period="q1")) == []
    with pytest.raises(ValueError):
        engine.history(_leg(operator="="))


def test_chronological_backtest_never_learns_from_late_observation():
    condition = _leg()
    dates = pd.date_range("2026-11-01", "2026-12-15")
    data = []
    for i, date in enumerate(dates):
        day = str(date.date())
        value = 0 if i % 3 else 7
        data.append({"game_id": str(i), "game_date": day, "value": value, "outcome": _outcome(value, condition),
                     "available_at": f"{day}T23:00:00Z" if i != 8 else "2026-12-25T23:00:00Z"})
    results = _backtest_timeline(data, condition, "2026-12-01")
    assert results and all(result["prior_rows"] >= 12 for result in results)
    corrected = data.copy()
    corrected[8] = corrected[8] | {"value": 100, "outcome": "hit"}
    assert _backtest_timeline(corrected, condition, "2026-12-01") == results


def test_multiplicity_includes_underpowered_contexts_and_requires_repeat_direction():
    trends = [{"validation": {"status": "eligible", "discovery": {"p_value": .02, "rate_difference": .25},
                             "holdout": {"p_value": .01, "rate_difference": .2}}},
              {"validation": {"status": "eligible", "discovery": {"p_value": .001, "rate_difference": .4},
                             "holdout": {"p_value": .001, "rate_difference": -.3}}},
              {"validation": {"status": "insufficient_history"}}, {"validation": None}]
    assert _adjust(trends) == 3
    assert trends[0]["validation"]["discovery"]["holm_p_value"] == pytest.approx(.04)
    assert trends[0]["validation"]["status"] == "repeated_in_held_out_archive"
    assert trends[1]["validation"]["status"] == "no_held_out_confirmation"
