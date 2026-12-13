from types import SimpleNamespace

import pandas as pd
import pytest

from src.phase5 import evidence
from src.phase5.settlement import publication_at


AT = "2026-12-13T17:00:00+00:00"
HOME = 1610612738
AWAY = 1610612751


class MemoryView:
    commits = ()

    def __init__(self, **tables):
        self.tables = {key: pd.DataFrame(value) for key, value in tables.items()}

    def read(self, name):
        return self.tables.get(name, pd.DataFrame())


def _settings(tmp_path):
    return SimpleNamespace(phase1=SimpleNamespace(root=tmp_path, timezone="America/Chicago"), environment="simulation",
                           model_directory=tmp_path / "models", targets=None)


def _game(game_id="0022600349", **fields):
    return {"game_id": game_id, "tipoff_at": "2026-12-13T20:00:00+00:00", "game_date": "2026-12-13",
            "retrieved_at": "2026-12-13T15:30:00+00:00", "status": "scheduled", "season": "2026-27",
            "home_team": "BOS", "away_team": "BKN", "home_team_id": HOME, "away_team_id": AWAY, **fields}


def _rosters():
    return [{"team_id": team, "player_id": index, "player_name": f"Player {index}",
             "snapshot_id": f"real-{index}", "retrieved_at": "2026-12-13T15:40:00+00:00",
             "season": "2026-27"} for team, index in ((HOME, 20), (AWAY, 30))]


def test_slate_respects_receipt_time_for_later_schedule_and_started_games(tmp_path):
    current = _game()
    future_revision = current | {"status": "canceled", "retrieved_at": "2026-12-13T18:30:00+00:00"}
    second = _game("0022600350", tipoff_at="2026-12-13T21:30:00+00:00")
    started = _game("0022600351", actual_tipoff_at="2026-12-13T16:00:00+00:00")
    next_day = _game("0022600352", tipoff_at="2026-12-14T20:00:00+00:00")
    view = MemoryView(games=[current, future_revision, second, started, next_day])
    assert [item["game_id"] for item in evidence.eligible_slate(_settings(tmp_path), now=AT, view=view)] == [
        current["game_id"], second["game_id"]
    ]
    assert len(evidence.eligible_slate(_settings(tmp_path), now=AT, view=view, game_id=next_day["game_id"])) == 1


def test_freshness_reuses_schedule_check_and_ignores_future_injury_receipt(tmp_path):
    game = _game() | {"retrieved_at": "2026-12-10T15:30:00+00:00"}
    injuries = [{"game_id": game["game_id"], "team_id": team, "report_id": f"fixture-{i}",
                "published_at": "2026-12-13T16:00:00+00:00", "retrieved_at": retrieved, "player_id": index,
                "status": "questionable", "availability": "questionable", "submission_status": "submitted"}
               for i, (team, index, retrieved) in enumerate(((HOME, 20, "2026-12-13T16:30:00+00:00"),
                                                            (AWAY, 30, "2026-12-13T18:30:00+00:00")))]
    view = MemoryView(games=[game], rosters=_rosters(), injuries=injuries, schedule_checks=[
        {"season": "2026-27", "count": 30, "retrieved_at": "2026-12-13T16:30:00+00:00"}])
    out = evidence.evidence_freshness(_settings(tmp_path), now=AT, view=view)
    state = out["by_game"][game["game_id"]]
    assert state["schedule"]["status"] == "fresh"
    assert {row["status"] for row in state["rosters"].values()} == {"fresh"}
    assert state["injuries"][str(HOME)]["status"] == "fresh"
    assert state["injuries"][str(AWAY)]["status"] == "missing"
    assert out["needs_refresh"] == ["injuries"]


def test_expression_preserves_push_differences_and_deduplicates_handicaps():
    leg = {"game_id": "g", "market_type": "player_prop", "stat": "reb", "threshold": 5.,
           "operator": ">=", "player_id": 42, "team_id": HOME}
    assert evidence._expression(leg) == evidence._expression(leg | {"operator": ">", "threshold": 4.5})
    assert evidence._expression(leg) != evidence._expression(leg | {"operator": ">", "threshold": 5.})
    assert evidence._expression(leg) != evidence._expression(leg | {"stat": "minutes"})


def test_tool_requires_a_known_candidate_and_is_read_only():
    snapshot = {"candidates": [{"id": "target", "evidence_ids": ["reference"]}, {"id": "other", "evidence_ids": []}],
                "evidence": {"reference": {"id": "reference", "tool": "recent_hit_rates", "label": "Recent sample",
                                           "text": "Five observations were observed", "kind": "descriptive",
                                           "stance": None}}}
    tools = evidence.ResearchTools(snapshot)
    result = tools.call("recent_hit_rates", {"candidate_id": "target"})
    result["evidence"][0]["text"] = "Changed"
    assert tools.call("recent_hit_rates", {"candidate_id": "target"})["evidence"][0]["text"] != "Changed"
    assert tools.call("recent_hit_rates", {"candidate_id": "other"})["availability"] == "unavailable"
    with pytest.raises(ValueError, match="outside"):
        tools.call("recent_hit_rates", {"candidate_id": "../../data/phase1"})
    with pytest.raises(ValueError, match="authorized"):
        tools.call("recent_hit_rates", {"candidate_id": "target", "date_range": "all"})
    with pytest.raises(ValueError, match="available"):
        tools.call("read_database", {"candidate_id": "target"})


def test_shared_packet_and_settlement_are_local_and_registered_pre_tipoff(tmp_path, monkeypatch):
    game = _game()
    view = MemoryView(games=[game], rosters=_rosters())

    def stored_prediction(*args):
        return SimpleNamespace(input_hash="forecast-proof", players=[{"player_id": 20, "player_name": "Projected player",
                                 "team_id": HOME, "opponent_id": AWAY, "team": "BOS", "eligibility": "eligible",
                                 "availability": "questionable", "historical_appearances": 7,
                                 "context_features": {"recent_minutes_mean_10": 22.5},
                                 "predictions": [{"kind": "model", "target": "pts", "threshold": 20.,
                                                  "operator": ">=", "probability": .6, "model_version": "fixture-model",
                                                  "projection": {"expected": 16.2, "lower": 7, "upper": 25}}]}])

    monkeypatch.setattr(evidence.Predictor, "build", stored_prediction)
    snapshot = evidence.prepare_evidence(_settings(tmp_path), mode="quick", now=AT, view=view)
    assert list(tmp_path.iterdir()) == []
    assert snapshot["cutoff_at"] == AT
    assert snapshot["metrics"]["external_data_requests"] == 0
    assert snapshot["metrics"]["examined_games"] == 1
    candidate, = snapshot["candidates"]
    assert candidate["status"] == "research_only" and "availability_uncertain" in candidate["selection_reasons"]
    assert all(snapshot["evidence"][key]["candidate_id"] == candidate["id"] for key in candidate["evidence_ids"])
    assert any(snapshot["evidence"][key]["tool"] == "projected_minutes" for key in candidate["evidence_ids"])
    settlement = candidate["settlement"]
    validated = publication_at(snapshot["games"], [settlement["forecast"]], settlement["expectations"], AT)
    assert len(validated["forecasts"]) == 1
    assert {row["metric"] for row in validated["expectations"]} == {"pts", "minutes"}
    late = publication_at(snapshot["games"], [settlement["forecast"]], settlement["expectations"], game["tipoff_at"])
    assert late["forecasts"] == late["expectations"] == []


def test_evidence_preparation_can_cancel_without_loading_forecast(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Forecast generation ran after cancellation")
    monkeypatch.setattr(evidence.Predictor, "build", fail)
    packet = evidence.prepare_evidence(_settings(tmp_path), now=AT, view=MemoryView(games=[_game()], rosters=_rosters()),
                                       cancelled=lambda: True)
    assert packet["interrupted"] and packet["metrics"]["eligible_games"] == 1
    assert packet["metrics"]["examined_games"] == 0
