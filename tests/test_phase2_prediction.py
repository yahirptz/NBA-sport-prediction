"""Verify the prospective inference contract with deterministic as-of source rows."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.phase1.storage import ParquetStore
from src.phase2.prediction import FEATURE_SCHEMA, Predictor
from src.preprocess import STATS, TARGETS
from src.upcoming import load_options

HOME = 1610612737
AWAY = 1610612738
NOW = datetime(2026, 12, 4, 1, tzinfo=timezone.utc)
TIP = NOW + timedelta(hours=3)
GAME = {
    "game_id": "0022600080", "season": "2026-27", "game_date": "2026-12-03",
    "tipoff_at": TIP.isoformat(), "status": "scheduled", "home_team_id": HOME,
    "away_team_id": AWAY, "home_team": "ATL", "away_team": "BOS",
    "retrieved_at": (NOW - timedelta(hours=15)).isoformat(), "source": "fixture",
}


class View:
    def __init__(self, **tables):
        self.tables = {name: pd.DataFrame(data) for name, data in tables.items()}

    def read(self, table):
        return self.tables.get(table, pd.DataFrame())


def roster(player, team, observed=NOW - timedelta(hours=10), **extra):
    return dict(player_id=player, player_name=f"Player {player}", team_id=team, season=GAME["season"],
                retrieved_at=observed.isoformat(), source="test_roster", **extra)


def appearance(player, team, day="2026-12-01", revision="seed", game_id="0022600001", **extra):
    stats = {stat: 1 for stat in STATS} | {"minutes": 24, "pts": 16, "fga": 10, "fgm": 4}
    team_name = "ATL" if team == HOME else "BOS"
    row = {
        "game_id": game_id, "player_id": player, "game_date": day, "season": GAME["season"],
        "player_name": f"Player {player}", "team": team_name, "opponent": "BOS" if team == HOME else "ATL",
        "home": team == HOME, "revision": revision, "played": True, "started": True,
    }
    return row | stats | extra


def report(player, team, status, published, *, retrieved=None, **extra):
    return dict(game_id=GAME["game_id"], player_id=player, team_id=team, status=status,
                report_id=published.isoformat(), published_at=published.isoformat(),
                retrieved_at=(retrieved or published).isoformat(), event_time=TIP.isoformat(), **extra)


def lineage(game_id, revision, time):
    return dict(game_id=game_id, revision=revision, retrieved_at=time.isoformat())


@pytest.fixture
def predictor():
    return Predictor()


def test_real_models_score_both_teams_preserve_exact_schema_and_baselines(predictor):
    view = View(
        players=[appearance(1, HOME), appearance(2, AWAY), appearance(3, HOME), appearance(4, AWAY)],
        rosters=[roster(1, HOME), roster(2, AWAY), roster(3, HOME), roster(4, AWAY), roster(5, HOME)],
        injuries=[
            report(3, HOME, "out", NOW - timedelta(minutes=10)),
            report(4, AWAY, "questionable", NOW - timedelta(minutes=10)),
        ],
    )
    batch = predictor.build(view, GAME, NOW)
    assert {player["team_id"] for player in batch.players} == {HOME, AWAY}
    assert batch.context["coverage"] == {
        "eligible": 3, "excluded": 1, "missing_history": 1, "rostered": 5, "predicted": 3,
        "confirmed_unavailable": 1, "uncertain": 1, "availability_missing": 3,
    }
    player = {row["player_id"]: row for row in batch.players}
    assert player[1]["availability"] == "missing"
    assert player[3]["reason"] == "confirmed_unavailable"
    assert not player[3]["predictions"]
    assert player[4]["conditional_on_participation"]
    assert player[4]["injury_status"] == "questionable"
    assert player[5]["reason"] == "insufficient_played_appearances"
    assert len(batch.predictions) == 9

    bundles, errors = load_options(Path("models"), names=("selected",))
    assert not errors
    for entry in batch.predictions:
        model = bundles["selected"][entry["target"]]
        assert entry["feature_columns"] == model["columns"] == list(entry["features"])
        assert entry["feature_schema"] == FEATURE_SCHEMA
        assert entry["model_version"] == model["version"]
        assert entry["threshold"] == TARGETS[entry["target"]]
        assert 0 <= entry["probability"] <= 1
        assert entry["predicted_class"] == int(entry["probability"] >= .5)
        assert set(entry["baselines"]) == {"majority", "historical_average", "historical_hit_rate"}
        assert entry["baselines"]["historical_average"]["probability"] is None


def test_future_and_late_retrieved_reports_cannot_exclude_player(predictor):
    real = NOW - timedelta(minutes=30)
    future = NOW + timedelta(minutes=1)
    view = View(
        players=[appearance(1, HOME), appearance(2, AWAY)],
        rosters=[roster(1, HOME), roster(2, AWAY), roster(33, AWAY, future, snapshot_id="next")],
        injuries=[
            report(1, HOME, "probable", real),
            report(1, HOME, "out", NOW - timedelta(minutes=5), retrieved=future),
            report(2, AWAY, "out", future),
        ],
        lineups=[
            dict(game_id=GAME["game_id"], player_id=1, team_id=HOME, status="actual",
                 published_at=real.isoformat(), retrieved_at=real.isoformat(), started=True),
            dict(game_id=GAME["game_id"], player_id=2, team_id=AWAY, status="confirmed",
                 published_at=future.isoformat(), retrieved_at=future.isoformat(), started=True),
        ],
    )
    players = {row["player_id"]: row for row in predictor.build(view, GAME, NOW).players}
    assert set(players) == {1, 2}
    assert all(row["predictions"] for row in players.values())
    assert players[1]["injury_status"] == "probable"
    assert players[2]["injury_status"] == "unknown"
    assert players[1]["context_features"]["lineup_status"] == "unknown"
    assert players[2]["context_features"]["lineup_status"] == "unknown"


def test_newest_report_with_no_players_takes_precedence_without_inventing_health(predictor):
    old = NOW - timedelta(hours=1)
    newest = NOW - timedelta(minutes=10)
    view = View(
        players=[appearance(1, HOME)],
        rosters=[roster(1, HOME)],
        injuries=[report(1, HOME, "out", old), report(None, HOME, "unknown", newest,
                                                    submission_status="no_players_to_report")],
    )
    batch = predictor.build(view, GAME, NOW)
    assert batch.players[0]["availability"] == "missing"
    assert batch.players[0]["predictions"]
    assert batch.context["roster_missing_teams"] == [AWAY]


def test_corrections_use_whole_box_version_known_at_cutoff(predictor):
    match = "0022600001"
    newer = NOW + timedelta(minutes=15)
    initial = NOW - timedelta(days=1)
    view = View(
        players=[appearance(1, HOME, pts=5), appearance(2, AWAY),
                 appearance(1, HOME, revision="amended", observed_at=newer.isoformat(), pts=25)],
        box_versions=[lineage(match, "seed", initial), lineage(match, "amended", newer)],
        rosters=[roster(1, HOME), roster(2, AWAY)],
    )
    first = predictor.build(view, GAME, NOW)
    later = predictor.build(view, GAME, NOW + timedelta(minutes=20))
    assert first.players[0]["predictions"][0]["features"]["last_pts"] == 5
    assert later.players[0]["predictions"][0]["features"]["last_pts"] == 25
    assert later.players[1]["eligibility"] == "missing_history"
    assert first.input_hash != later.input_hash


def test_pregame_cutoff_rejects_started_final_and_unknown_schedule(predictor):
    view = View()
    for game, now in (
        (GAME, TIP),
        (GAME | {"actual_tipoff_at": NOW.isoformat()}, NOW),
        (GAME | {"status": "postponed"}, NOW),
        (GAME | {"status": "final"}, NOW),
        (GAME | {"retrieved_at": (NOW + timedelta(seconds=1)).isoformat()}, NOW),
    ):
        with pytest.raises(ValueError):
            predictor.build(view, game, now)
    with pytest.raises(ValueError):
        predictor.build(view, GAME, NOW, data_cutoff=NOW + timedelta(seconds=1))


def test_uncertain_update_tracks_stale_and_inactive_players_and_reuses_scores(tmp_path, monkeypatch, predictor):
    store = ParquetStore(tmp_path)
    previous = NOW - timedelta(days=4)
    store.append({
        "players": pd.DataFrame([appearance(1, HOME), appearance(2, AWAY)]),
        "box_versions": pd.DataFrame([lineage("0022600001", "seed", previous)]),
        "rosters": pd.DataFrame([roster(1, HOME, previous, active=True), roster(2, AWAY, active=False)]),
        "injuries": pd.DataFrame([report(1, HOME, "probable", NOW - timedelta(hours=2))]),
    })
    initial = predictor.build(store.view(), GAME, NOW)
    assert "stale_roster" in initial.players[0]["data_warnings"]
    assert initial.players[1]["reason"] == "inactive_roster"
    unchanged = predictor.build(store.view(), GAME, NOW + timedelta(minutes=5))
    assert unchanged.input_hash == initial.input_hash
    store.append({"injuries": pd.DataFrame([report(1, HOME, "doubtful", NOW + timedelta(minutes=10))])})

    def error(*_, **__):
        raise AssertionError("Injury label alone must not rerun the academic models")

    monkeypatch.setattr("src.phase2.prediction.forecasts", error)
    change = predictor.build(store.view(), GAME, NOW + timedelta(minutes=11))
    assert change.players[0]["injury_status"] == "doubtful"
    assert change.input_hash != initial.input_hash
    assert change.predictions == initial.predictions


def test_new_target_configuration_cannot_relabel_frozen_probabilities():
    predictor = Predictor(targets={"pts": {"threshold": 25}, "minutes": {"threshold": 30}})
    view = View(players=[appearance(1, HOME), appearance(2, AWAY)],
                rosters=[roster(1, HOME), roster(2, AWAY)])
    batch = predictor.build(view, GAME, NOW)
    assert {(row["target"], row["threshold"]) for row in batch.predictions} == {("reb", 5), ("ast", 3)}


def test_roster_overlap_has_single_excluded_record_and_captures_known_trade(predictor):
    view = View(
        players=[appearance(1, HOME), appearance(2, HOME), appearance(3, AWAY)],
        rosters=[roster(1, HOME), roster(2, HOME), roster(1, AWAY), roster(3, AWAY)],
        roster_changes=[dict(player_id=2, team_id=HOME, previous_team_id=AWAY,
                             change="observed_team_change", retrieved_at=(NOW - timedelta(days=4)).isoformat())],
    )
    batch = predictor.build(view, GAME, NOW)
    players = {row["player_id"]: row for row in batch.players}
    assert len(batch.players) == len(players) == 3
    assert players[1]["reason"] == "ambiguous_roster_membership"
    assert players[1]["context_features"]["ambiguous_roster_team_ids"] == [HOME, AWAY]
    assert players[2]["context_features"]["recent_team_change"]
    assert players[2]["context_features"]["recent_minutes_last_7d"] == 24
