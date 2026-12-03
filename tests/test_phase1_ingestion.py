"""Exercise whole Phase 1 transactions without network access."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.phase1.config import Settings
from src.phase1.legacy import merge_phase1
from src.phase1.pipeline import Pipeline
from src.phase1.quality import report
from src.phase1.storage import ParquetStore, latest_box
from src.phase1.validation import TEAM_IDS
from src.preprocess import STATS

ATL, BOS = TEAM_IDS["ATL"], TEAM_IDS["BOS"]


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 3, 17, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


class FakeNba:
    def __init__(self, clock, games):
        self.clock, self.games = clock, games
        self.fail = set()
        self.calls = []
        self.revised = False
        self.traded = False

    def meta(self):
        return {"source": "https://example.org/nba", "retrieved_at": self.clock().isoformat()}

    def schedule(self, season):
        return [row | self.meta() for row in self.games if row["season"] == season]

    def box_score(self, game):
        game_id = game["game_id"]
        self.calls.append(game_id)
        if game_id in self.fail:
            raise ValueError("Missing final stats")
        players, teams = [], []
        for home, team, opponent, code, opp in [(True, ATL, BOS, "ATL", "BOS"), (False, BOS, ATL, "BOS", "ATL")]:
            context = self.meta() | dict(game_id=game_id, team_id=team, opponent_id=opponent, home=home,
                                        team=code, opponent=opp)
            for index in range(5):
                stat = dict.fromkeys(STATS, 0) | dict(minutes=48.0, fgm=1, fga=2, pts=2)
                if self.revised and home and index == 0:
                    stat["stl"] = 1
                players.append(context | stat | dict(
                    player_id=(team % 100) * 10 + index + (1000 if self.revised and home and index == 4 else 0),
                    player_name=f"Player {team} {index}", started=True, played=True))
            teams.append(context | dict.fromkeys(STATS, 0) | dict(minutes=48.0, fgm=5, fga=10,
                                                                 pts=10, stl=int(home and self.revised)))
        return players, teams

    def rosters(self, season):
        rows = [self.meta() | dict(team_id=team, player_id=pid, player_name=f"Player {pid}")
                for team, start in ((ATL, 1), (BOS, 101)) for pid in range(start, start + 6)]
        if self.traded:
            rows[5]["team_id"] = BOS
        return rows

    def lineups(self, games, rosters):
        return []


def game(game_id, date, status, season="2026-27"):
    return dict(game_id=game_id, season=season, game_date=date, tipoff_at=f"{date}T19:00:00-05:00",
                status=status, home_team_id=ATL, away_team_id=BOS, home_team="ATL", away_team="BOS",
                home_score=10 if status == "final" else None, away_score=10 if status == "final" else None)


@pytest.fixture
def setup(tmp_path):
    clock = Clock()
    games = [game("0022600010", "2026-12-01", "final"), game("0022600011", "2026-12-02", "final"),
             game("0022600012", "2026-12-03", "scheduled")]
    source = FakeNba(clock, games)
    pipeline = Pipeline(Settings.load(root=tmp_path), source, None, now=clock,
                        bootstrap=lambda _: {"games": pd.DataFrame([games[-1] | source.meta()])})
    return clock, games, source, pipeline


def test_incremental_missing_failed_and_repeated_updates(setup):
    clock, _, source, pipeline = setup
    source.fail.add("0022600011")
    assert pipeline.run(["completed"]) == {"completed": "partial"}
    view = pipeline.store.view()
    quality = report(view, "2026-27", clock())
    assert quality["games_stored"] == 1
    assert len(quality["missing_games"]) == 1
    assert quality["missing_games"][0]["game_id"] == "0022600011"
    assert set(source.calls) == {"0022600010", "0022600011"}
    assert len(view.read("box_versions")) == 1
    source.fail.clear()
    clock.now += timedelta(minutes=31)
    assert pipeline.run(["completed"]) == {"completed": "ok"}
    pipeline.run(["completed"])
    persisted = pipeline.store.view()
    assert len(persisted.read("box_versions")) == 2
    assert len(latest_box(persisted, "players")) == 20
    assert len(latest_box(persisted, "teams")) == 4
    assert source.calls.count("0022600010") == 1
    assert source.calls.count("0022600011") == 2
    assert "0022600012" not in source.calls
    assert report(persisted, "2026-27", clock())["missing_games"] == []


def test_corrections_preserve_full_versions_actual_starters_and_removed_players(setup):
    clock, _, source, pipeline = setup
    pipeline.run(["completed"])
    view_before = pipeline.store.view()
    removed = (ATL % 100) * 10 + 4
    assert removed in set(latest_box(view_before, "players").player_id)
    clock.now += timedelta(hours=13)
    source.revised = True
    pipeline.run(["completed"])
    revised = pipeline.store.view()
    assert len(revised.read("box_versions")) == 4
    assert len(revised.read("players")) == 40
    assert len(latest_box(revised, "players")) == 20
    assert removed not in set(latest_box(revised, "players").player_id)
    assert set(revised.read("player_removals").player_id) == {removed}
    assert len(revised.read("lineups")) == 40
    assert set(revised.read("lineups").status) == {"actual"}
    assert set(revised.read("lineups").published_at) == {None}
    assert len(view_before.read("players")) == 20
    clock.now += timedelta(hours=13)
    pipeline.run(["completed"])
    assert len(pipeline.store.view().read("box_versions")) == 4


def test_invalid_box_leaves_no_partial_team_or_player_data(setup):
    _, _, source, pipeline = setup
    box = source.box_score

    def invalid_box(g):
        players, teams = box(g)
        players[0]["ast"] = None
        return players, teams

    source.box_score = invalid_box
    pipeline.run(["completed"])
    published = pipeline.store.view()
    assert published.read("players").empty
    assert published.read("teams").empty
    assert published.read("box_versions").empty
    assert len(published.read("issues")) == 2
    assert set(published.read("issues").kind) == {"validation"}


def test_roster_change_across_independent_commits(setup):
    clock, _, source, pipeline = setup
    pipeline.run(["rosters"])
    clock.now += timedelta(hours=1)
    source.traded = True
    pipeline.run(["rosters"])
    changes = pipeline.store.view().read("roster_changes")
    assert set(changes.change) == {"added", "removed", "observed_team_change"}
    assert set(changes.player_id) == {6}
    assert len(pipeline.store.view().read("rosters")) == 24


def test_bridge_uses_verified_appearances_and_operational_schedule(setup):
    _, _, _, pipeline = setup
    pipeline.run(["completed", "rosters"])
    empty_history = pd.DataFrame(columns=["game_id"])
    games, rosters, history = merge_phase1(pipeline.store.view(), [], {}, empty_history)
    assert len(games) == 3 and games[-1]["status"] == 1
    assert len(rosters[ATL]["roster"]) == 6
    assert len(history) == 20
    assert history.player_id.nunique() == 10
    assert {"target_pts", "target_reb", "target_ast"} <= set(history)


def test_seeded_history_survives_unavailable_source(setup):
    _, _, source, pipeline = setup
    pipeline.run(["completed"])

    def unavailable(_):
        raise OSError("Offline")

    source.schedule = unavailable
    assert pipeline.run(["completed"]) == {"completed": "partial"}
    assert len(latest_box(ParquetStore(pipeline.settings.root).view(), "players")) == 20


def test_roster_refresh_and_nullable_schedule_numbers_do_not_rewrite_unchanged_rows(setup):
    clock, _, source, pipeline = setup
    source.games[0]["game_minutes"] = 48
    pipeline.run(["schedule", "rosters"])
    before = pipeline.store.view()
    clock.now += timedelta(hours=1)
    pipeline.run(["schedule", "rosters"])
    after = pipeline.store.view()
    assert len(after.read("games")) == len(before.read("games"))
    assert len(after.read("rosters")) == len(before.read("rosters"))
    assert len(after.read("roster_checks")) == 2


def test_frozen_model_forecast_can_save_point_in_time_inputs(tmp_path):
    import json
    import sqlite3

    from src.upcoming import save_forecast
    from src.preprocess import TARGETS

    date = datetime(2026, 12, 3, 18, tzinfo=timezone.utc)
    gid, pid = "0022600012", 1
    matchup = dict(game_id=gid, date="2026-12-03", tipoff="2026-12-04T01:00:00+00:00",
                   status=1, inactive=False, home={"code": "ATL"}, away={"code": "BOS"})
    player = dict(player_id=pid, player="Player")
    bundles = {name: {"version": "test", "columns": ["last_pts"]} for name in TARGETS}
    snapshot = pd.DataFrame([dict(game_id=gid, player_id=pid, last_pts=21.0)])
    path = tmp_path / "forecasts.sqlite3"
    record = save_forecast(matchup, "home", player, "selected", bundles,
                           dict.fromkeys(TARGETS, .5), "2026-12-02", date, date, path=path,
                           feature_snapshot=snapshot)
    with sqlite3.connect(path) as connection:
        payload = json.loads(connection.execute("SELECT payload FROM forecasts WHERE id = ?", (record,)).fetchone()[0])
    assert payload["prediction_cutoff_at"] == date.isoformat()
    assert payload["feature_snapshot"] == {"last_pts": 21.0}
    assert len(payload["feature_snapshot_id"]) == 64
    assert payload["versions"] == dict.fromkeys(TARGETS, "test")
