"""Reconciliation, chronological comparison and immutable period forecasts."""

import pandas as pd
import pytest

from src.phase1.storage import ParquetStore
from src.phase61 import periods


GAME = "0022600910"
TIP = "2026-12-20T00:00:00Z"
KNOWN = "2026-12-19T20:00:00Z"
FINAL = "2026-12-20T03:00:00Z"


def _game(status):
    return {"game_id": GAME, "game_date": "2026-12-19", "tipoff_at": TIP,
            "retrieved_at": KNOWN if status == "scheduled" else FINAL, "status": status,
            "completed_at": FINAL if status == "final" else None, "home_team_id": 1, "away_team_id": 2,
            "overtime_periods": 0}


def _box(assist_name="Ray Lane"):
    return {"teams": [{"team_id": 1, "pts": 5}, {"team_id": 2, "pts": 3}], "players": [
        {"team_id": 1, "player_id": 10, "player_name": "Kris Pine", "played": True, "pts": 5, "reb": 1, "ast": 0},
        {"team_id": 1, "player_id": 11, "player_name": assist_name, "played": True, "pts": 0, "reb": 0, "ast": 2},
        {"team_id": 2, "player_id": 20, "player_name": "Jay River", "played": True, "pts": 3, "reb": 0, "ast": 0},
    ]}


def _events():
    plays = [
        (1, dict(team_id=1, player_id=10, made=True, is_field_goal=True, shot_value=2, description="Pine (Lane 1 AST)")),
        (2, dict(team_id=2, player_id=20, made=True, is_field_goal=True, shot_value=3)),
        (2, dict(team_id=1, player_id=10, action_type="Rebound")),
        (3, dict(team_id=1, player_id=10, made=True, free_throw=True, shot_value=1)),
        (4, dict(team_id=1, player_id=10, made=True, is_field_goal=True, shot_value=2, description="Pine (Lane 2 AST)")),
    ]
    for quarter in range(1, 5):
        plays.append((quarter, dict(action_type="period", sub_type="end", clock_seconds=0)))
    return [dict(game_id=GAME, period=quarter, event_id=index, retrieved_at=FINAL, revision="events", source_kind="fixture")
            | fields for index, (quarter, fields) in enumerate(sorted(plays, key=lambda play: (play[0], not play[1].get("made")
                                                                                           and play[1].get("action_type") == "period")), 1)]


def _registry(values):
    return {(row["period"], row["market"], row["subject_id"]): row["actual"] for row in values}


def test_exact_period_labels_reconcile_to_the_full_verified_boxes():
    version = {"retrieved_at": FINAL, "revision": "box"}
    records, modes = periods.game_period_outcomes(_game("final"), version, _box(), _events())
    assert modes == ["pts", "reb", "ast"]
    labels = _registry(records)
    assert labels["q1", "pts", 10] == 2 and labels["q2", "pts", 10] == 0
    assert labels["h1", "reb", 10] == 1 and labels["h2", "reb", 10] == 0
    assert labels["q1", "ast", 11] == labels["q4", "ast", 11] == 1
    assert labels["h2", "team_total", 1] == 3
    assert labels["h1", "game_total", 0] == 5 and labels["h2", "game_total", 0] == 3

    conflicting = _box()
    conflicting["players"].append({"team_id": 1, "player_id": 12, "player_name": "Rob Lane", "played": True,
                                   "pts": 0, "reb": 0, "ast": 0})
    without_assists, safe = periods.game_period_outcomes(_game("final"), version, conflicting, _events())
    assert safe == ["pts", "reb"]
    assert all(row["market"] != "ast" for row in without_assists)
    assert periods.game_period_outcomes(_game("final"), version, _box(), _events()[:-1]) == ([], None)


def test_extended_threes_and_combinations_require_independent_final_reconciliation():
    version = {"retrieved_at": FINAL, "revision": "box"}
    box = _box()
    for player in box["players"]:
        player["fg3m"] = int(player["player_id"] == 20)
    records, modes = periods.game_period_outcomes(_game("final"), version, box, _events(), extended=True)
    assert modes == ["pts", "reb", "ast", "fg3m", "pts_reb_ast"]
    labels = _registry(records)
    assert labels["h1", "fg3m", 20] == 1 and labels["q1", "fg3m", 20] == 0
    assert labels["h1", "pts_reb_ast", 10] == 3 and labels["h1", "pts_reb_ast", 11] == 1
    box["players"][2]["fg3m"] = 0
    box["players"][0]["reb"] = 2
    records, modes = periods.game_period_outcomes(_game("final"), version, box, _events(), extended=True)
    assert modes == ["pts", "ast"]
    assert not any(row["market"] in {"fg3m", "pts_reb_ast"} for row in records)


def _earlier():
    return pd.DataFrame([
        {"game_id": f"fit-{day}-{replica}", "game_date": f"2026-11-{day:02d}", "period": "q1", "market": "team_total",
         "subject_id": team, "actual": actual, "home_team_id": 1, "away_team_id": 2}
        for day in range(1, 13) for replica in range(3) for team, actual in ((1, 30), (2, 20))
    ])


def test_benchmark_freezes_fit_before_holdout(monkeypatch):
    holdout = _earlier().assign(game_date="2026-12-01", actual=lambda data: (data.subject_id == 1) * 30)
    cached = pd.concat((_earlier(), holdout), ignore_index=True)
    monkeypatch.setattr(periods, "verified_outcomes", lambda *_args, **_kwargs: (cached, {"verified_games": 2}))
    report = periods.benchmark(None, holdout_from="2026-12-01")
    stats = report["periods"]["q1"]["team_total"]
    assert report["fit"]["dates"] == 12
    assert stats["paired_rows"] == len(holdout)
    assert stats["baseline"]["mean_probability"] == .5
    assert stats["baseline_deltas"]["brier"] < 0
    assert not stats["historical_brier_gate"]
    assert report["prospective_required"] and report["promotion"] == "research_only"


def test_prospective_capture_is_pregame_and_never_rewrites(monkeypatch, tmp_path):
    store = ParquetStore(tmp_path)
    store.append({"games": pd.DataFrame([_game("scheduled")])})
    initial = _earlier()
    monkeypatch.setattr(periods, "verified_outcomes", lambda *_args, **_kwargs: (initial, {}))
    conditions = [("q1", "team_total", 1, 28.)]
    created, = periods.capture(tmp_path, GAME, conditions, now="2026-12-19T22:00:00Z")["forecasts"]
    assert periods.prospective(tmp_path, now="2026-12-19T22:01:00Z")["pending"] == 1
    initial = initial.assign(actual=3)
    repeated, = periods.capture(tmp_path, GAME, conditions, now="2026-12-19T23:00:00Z")["forecasts"]
    assert repeated == created
    with pytest.raises(ValueError, match="before tipoff"):
        periods.capture(tmp_path, GAME, conditions, now=TIP)

    store.append({"games": pd.DataFrame([_game("final")])})
    final, _ = periods.game_period_outcomes(_game("final"), {"retrieved_at": FINAL, "revision": "box"},
                                            _box(), _events())
    monkeypatch.setattr(periods, "verified_outcomes", lambda *_args, **_kwargs: (pd.DataFrame(final), {}))
    evaluated = periods.prospective(tmp_path, now=FINAL, include_records=True)
    assert evaluated["settled"] == 1 and evaluated["pending"] == 0
    assert evaluated["forecasts"][0]["actual"] == 2
    assert evaluated["forecasts"][0]["probability"] == created["probability"]
    assert not evaluated["periods"]["q1"]["team_total"]["prospective_brier_gate"]
