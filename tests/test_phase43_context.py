"""The research layer preserves verifiable historical context and time boundaries."""
import json

import pandas as pd
import pytest

from src.phase43.context import ContextResearch


CUTOFF = "2026-12-11T17:00:00Z"
TIPOFF = "2026-12-12T00:00:00Z"
GAME = {"game_id": "pregame", "season": "2026-27", "game_date": "2026-12-11",
        "home_team_id": 101, "away_team_id": 202, "tipoff_at": TIPOFF}
PLAYER = {"player_id": 7, "team_id": 101, "player_name": "Fixture Player"}
REBOUNDS = {"stat": "reb", "operator": ">", "threshold": 5.0}


class View:
    def __init__(self, **tables):
        self.tables = {key: pd.DataFrame(value) for key, value in tables.items()}

    def read(self, table):
        return self.tables.get(table, pd.DataFrame())


def _boxes(periods=36):
    rows, versions = [], []
    for index, day in enumerate(pd.date_range(end="2026-12-10", periods=periods, freq="2D")):
        gid = f"fixture-{index:02d}"
        point = {"game_id": gid, "game_date": day.date().isoformat(), "season": "2026-27",
                 "team_id": 101, "opponent_id": 202 if index % 3 else 303, "revision": "seed",
                 "source": "Recorded box", "home": index % 2 == 0}
        rows.extend([point | {"player_id": 7, "played": True, "reb": 9 if index % 2 == 0 else 2, "minutes": 29},
                     point | {"player_id": 8, "played": index % 2 == 0, "reb": 4, "minutes": 15}])
        versions.append({"game_id": gid, "revision": "seed", "retrieved_at": "2026-01-01T00:00:00Z"})
    rows[-2]["reb"] = 5
    rows.append(rows[0] | {"revision": "later-correction", "reb": 200})
    versions.append({"game_id": rows[0]["game_id"], "revision": "later-correction", "retrieved_at": TIPOFF})
    rows.append(rows[0] | {"game_id": GAME["game_id"], "game_date": GAME["game_date"], "reb": 300})
    versions.append({"game_id": GAME["game_id"], "revision": "seed", "retrieved_at": CUTOFF})
    return rows, versions


def _report(pid, availability, published_at, retrieved_at=None):
    return {"game_id": GAME["game_id"], "team_id": 101, "player_id": pid,
            "report_id": published_at, "published_at": published_at,
            "retrieved_at": retrieved_at or published_at, "player_name": f"Fixture {pid}",
            "availability": availability, "source": "Saved NBA injury report"}


def test_context_keeps_recent_games_pushes_sources_and_cutoff():
    players, versions = _boxes()
    research = ContextResearch(View(players=players, box_versions=versions), CUTOFF)
    report = research.player(GAME, PLAYER, REBOUNDS, model={"validation_status": "frozen_reference"})
    encoded = json.dumps(report, allow_nan=False)
    assert "observed_defenders" not in encoded
    claims = {claim["key"]: claim for claim in report["claims"]}
    recent = claims["last_3"]
    assert recent["summary"] == {"sample_size": 3, "hits": 1, "misses": 1, "pushes": 1,
                                       "hit_rate": pytest.approx(1/3), "mean": pytest.approx(16/3),
                                       "median": 5., "standard_deviation": pytest.approx(3.51188458),
                                       "range": [2., 9.], "interval_95": recent["summary"]["interval_95"],
                                       "paired_date_range": ["2026-12-06", "2026-12-10"], "data_status": "small_sample"}
    observed = [report["observations"][reference] for reference in recent["observations"]]
    assert [row["game_id"] for row in observed] == ["fixture-33", "fixture-34", "fixture-35"]
    assert {row["source"] for row in observed} == {"Recorded box"}
    assert max(row["value"] for row in report["observations"].values() if row["kind"] == "player_box") == 9
    assert claims["career"]["summary"]["sample_size"] == 36
    assert set(claims) >= {"last_3", "last_5", "last_10", "last_15", "last_20", "current_season", "previous_season"}
    assert report["model"]["validation_status"] == "frozen_reference"
    assert report["supporting"] and report["contradicting"]
    assert any("drives" in gap for gap in report["gaps"])
    assert research.player(GAME, PLAYER, REBOUNDS | {"threshold": 4})["claims"][0]["id"] != report["claims"][0]["id"]
    later_forecast = {"total": 220, "cutoff_at": "2026-12-11T17:01:00Z"}
    earlier_forecast = later_forecast | {"cutoff_at": "2026-12-11T16:50:00Z"}
    late = research.player(GAME, PLAYER, REBOUNDS, team_forecast=later_forecast)
    early = research.player(GAME, PLAYER, REBOUNDS, team_forecast=earlier_forecast, model={"probability": .52})
    assert late["context"]["game_environment_estimate"] is None
    assert early["context"]["game_environment_estimate"]["total"] == 220
    assert early["model"]["probability"] == .52
    with pytest.raises(ValueError, match="precede"):
        ContextResearch(View(players=players), TIPOFF).player(GAME, PLAYER, REBOUNDS)


def test_patterns_include_adverse_teammate_evidence_and_omit_late_reports():
    players, versions = _boxes(60)
    injuries = [_report(7, "questionable", "2026-12-11T15:00:00Z"),
                _report(8, "confirmed_unavailable", "2026-12-11T15:00:00Z"),
                _report(7, "available", "2026-12-11T16:50:00Z", "2026-12-11T17:15:00Z")]
    reports = ContextResearch(View(players=players, box_versions=versions, injuries=injuries), CUTOFF)
    result = reports.player(GAME, PLAYER, REBOUNDS)
    claims = {claim["key"]: claim for claim in result["claims"]}
    assert [row["availability"] for row in result["context"]["official_availability"]] == [
        "questionable", "confirmed_unavailable"]
    adverse = claims["without_teammate:8"]
    assert adverse["summary"]["sample_size"] == adverse["summary"]["misses"] + adverse["summary"]["pushes"] == 30
    assert adverse["summary"]["hits"] == 0
    assert len(adverse["teammate_participation"]) == 60
    assert claims["same_venue"]["summary"]["hits"] == 30
    assert claims["same_venue"]["test"]["holm_p_value"] < .05
    assert claims["same_venue"]["test"]["holdout_rate_difference"] > .5
    assert claims["player_availability"]["id"] in result["contradicting"]
    assert adverse["id"] in result["contradicting"]


def test_rankings_use_only_prior_observable_team_boxes():
    context = ContextResearch(View(), CUTOFF)
    rows = [{"game_date": pd.Timestamp(f"2026-12-{day:02d}"), "game_id": f"{team}-{day}",
             "team_id": team, "available_at": pd.Timestamp(f"2026-12-{day+1:02d}T04:00:00Z"),
             "pace": 90 + team, "estimated_defensive_rating": 90 + team}
            for team in range(1, 31) for day in range(1, 9)]
    rows.append({"game_date": pd.Timestamp("2026-12-10"), "game_id": "late", "team_id": 1,
                 "available_at": pd.Timestamp("2026-12-11T23:30:00Z"), "pace": 150,
                 "estimated_defensive_rating": 270})
    context.__dict__["team_samples"] = pd.DataFrame(rows)
    rank = context._rank("2026-12-11")
    assert rank[1]["defense_rank"] == 1
    assert rank[30]["pace_rank"] == 1
    assert rank[1]["n"] == 8


def test_team_research_uses_team_perspective_margin_and_push():
    context = ContextResearch(View(), CUTOFF)
    context.__dict__["team_samples"] = pd.DataFrame([
        {"game_id": "earlier-1", "game_date": pd.Timestamp("2026-12-04"), "team_id": 101,
         "opponent_id": 303, "pts": 101, "pts_allowed": 98},
        {"game_id": "earlier-2", "game_date": pd.Timestamp("2026-12-06"), "team_id": 101,
         "opponent_id": 303, "pts": 112, "pts_allowed": 100},
    ])
    context.__dict__["_team_context"] = lambda *_: {}
    leg = {"game_id": GAME["game_id"], "market_type": "spread", "team_id": 101,
           "threshold": -3, "operator": ">"}
    claim = context.leg(GAME, leg)["claims"][0]
    assert claim["summary"]["sample_size"] == 2
    assert claim["summary"]["hits"] == claim["summary"]["pushes"] == 1
    assert claim["summary"]["misses"] == 0
