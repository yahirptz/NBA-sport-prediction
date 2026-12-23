"""Exercise scheduling, recovery, and the full autonomous game lifecycle."""
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import sqlite3

import pandas as pd
import pytest

from src.phase1.pipeline import Pipeline
from src.phase1.quality import report as quality_report
from src.phase1.storage import ParquetStore, latest_box, timestamp
from src.phase1.validation import TEAM_IDS
from src.phase2.backup import backup, restore
from src.phase2.config import ServiceSettings
from src.phase2.ledger import Ledger
from src.phase2.prediction import Predictor
from src.phase2.scheduler import Journal, daily_job, pregame_jobs, select_jobs
from src.phase2.service import Service
from src.preprocess import STATS

HOME, AWAY = TEAM_IDS["ATL"], TEAM_IDS["BOS"]
GAME = "0022600500"
TIP = datetime(2026, 12, 4, 0, 30, tzinfo=timezone.utc)
SOURCE = "https://example.invalid/fixture"


class Clock:
    def __init__(self):
        self.now = TIP - timedelta(hours=10)

    def __call__(self):
        return self.now

    def at(self, minutes):
        self.now = TIP + timedelta(minutes=minutes)


def matchup(game_id=GAME, tip=TIP, status="scheduled"):
    return {"game_id": game_id, "tipoff_at": tip.isoformat(), "season": "2026-27", "game_date": "2026-12-03",
            "status": status, "home_team_id": HOME, "away_team_id": AWAY, "home_team": "ATL", "away_team": "BOS"}


class BatchSpy:
    def __init__(self):
        self.batches = []

    @contextmanager
    def batch(self, game_count, priority):
        self.batches.append((game_count, priority))
        yield


class FixtureNba:
    def __init__(self, clock):
        self.clock = clock
        self.games = [matchup()]
        self.calls = []
        self.http = BatchSpy()
        self.corrected = False

    def stamp(self):
        return {"source": SOURCE, "retrieved_at": self.clock().isoformat()}

    def schedule(self, season):
        self.calls.append("schedule")
        return [game | self.stamp() for game in self.games]

    def rosters(self, season):
        self.calls.append("rosters")
        return [self.stamp() | dict(player_id=team * 10 + index, team_id=team, player_name=f"Fixture {team} {index}")
                for team in (HOME, AWAY) for index in range(8)]

    def lineups(self, games, rosters):
        self.calls.append("lineups")
        return []

    def box_score(self, game):
        self.calls.append("box")
        players, teams = [], []
        for home, team, opponent, code, other in [(True, HOME, AWAY, "ATL", "BOS"), (False, AWAY, HOME, "BOS", "ATL")]:
            metadata = self.stamp() | dict(game_id=game["game_id"], team_id=team, opponent_id=opponent,
                                         team=code, opponent=other, home=home)
            for index in range(7):
                player = metadata | dict(player_id=team * 10 + index, player_name=f"Fixture {team} {index}",
                                         started=index < 5, played=index < 6)
                if index < 6:
                    made = 9 if self.corrected and index == 0 and home else 12 if index == 0 else 1
                    player |= dict.fromkeys(STATS, 0) | dict(minutes=40, fgm=made, fga=made + 2, pts=2 * made,
                                                            oreb=1, dreb=4, reb=5, ast=int(index == 0) * 3)
                players.append(player)
            totals = {name: sum(row.get(name, 0) for row in players if row["team_id"] == team) for name in STATS}
            teams.append(metadata | totals | {"minutes": 48})
        return players, teams


class FixtureInjuries:
    failures = []

    def __init__(self, clock):
        self.clock = clock
        self.calls = 0
        self.successful_reports = []

    def reports(self, games, rosters, **_):
        self.calls += 1
        self.successful_reports = []
        if self.clock() < TIP - timedelta(hours=2) or self.calls != 2:
            return []
        published = (self.clock() - timedelta(minutes=1)).isoformat()
        self.successful_reports = [published]
        shared = dict(game_id=GAME, team_id=HOME, published_at=published, retrieved_at=self.clock().isoformat(),
                      report_id=published, event_time=TIP.isoformat(), submission_status="submitted", source=SOURCE)
        return [shared | dict(player_id=None, status="Unknown", availability="missing"),
                shared | dict(player_id=HOME * 10 + 5, status="Out", availability="confirmed_unavailable")]


def fixture_history(now):
    day = (TIP.date() - timedelta(days=4)).isoformat()
    gid = "0022600490"
    players = [dict.fromkeys(STATS, 0) | {
        "player_id": tid * 10 + index, "player_name": f"Fixture {tid} {index}", "game_id": gid, "game_date": day,
        "season": "2026-27", "team_id": tid, "opponent_id": opp, "team": code, "opponent": other,
        "home": tid == HOME, "played": True, "started": index < 5, "revision": "seed", "minutes": 30,
        "pts": 18, "fgm": 9, "fga": 16, "reb": 5, "oreb": 1, "dreb": 4, "ast": 3,
        "source": SOURCE, "retrieved_at": now.isoformat(),
    } for tid, opp, code, other in [(HOME, AWAY, "ATL", "BOS"), (AWAY, HOME, "BOS", "ATL")] for index in range(7)]
    return {"players": pd.DataFrame(players), "box_versions": pd.DataFrame(
        [dict(game_id=gid, revision="seed", reason="seed", retrieved_at=now.isoformat())])}


def test_game_windows_simultaneous_midnight_delay_and_cancel(tmp_path):
    settings = ServiceSettings.load(root=tmp_path).with_mode("detailed")
    together = [matchup(), matchup("0022600501")]
    now = timestamp(TIP) - timedelta(hours=3)
    assert select_jobs(together, {}, set(), now - timedelta(seconds=1), settings)[0] == ()
    initial = select_jobs(together, {}, set(), now, settings)[0]
    assert [job.stage for job in initial] == ["initial", "initial"]
    past_warmup = timestamp(TIP) - timedelta(minutes=5)
    assert len(select_jobs(together, {}, set(), past_warmup, settings)[0]) == 2
    assert len(select_jobs(together, {}, set(), past_warmup + timedelta(seconds=61), settings)[1]) == 2
    postponed = matchup(status="postponed")
    canceled = matchup("0022600501", status="canceled")
    assert not any(select_jobs([postponed, canceled], {}, set(), past_warmup, settings))
    delayed = matchup(tip=TIP + timedelta(hours=2))
    assert pregame_jobs(delayed, settings)[-1].schedule_key != pregame_jobs(together[0], settings)[-1].schedule_key
    assert select_jobs(together, {}, set(), timestamp(TIP) + timedelta(minutes=149), settings)[2] == ()
    due = select_jobs(together, {}, set(), timestamp(TIP) + timedelta(minutes=150), settings)[2]
    assert len(due) == 2
    assert daily_job("2026-11-01T14:00:00Z", settings.phase1.timezone, 8, "schedule") is not None
    assert daily_job("2026-11-01T13:59:00Z", settings.phase1.timezone, 8, "schedule") is None


def test_restart_retries_are_capped_and_completed_games_do_not_poll(tmp_path):
    settings = replace(ServiceSettings.load(root=tmp_path).with_mode("detailed"), final_max_attempts=2)
    journal = Journal(tmp_path)
    check = timestamp(TIP) + timedelta(minutes=150)
    game = matchup(status="in_progress")
    post = select_jobs([game], {}, set(), check, settings)[2][0]
    journal.checkpoint(post, check, "waiting", next_at=check + timedelta(minutes=20))
    assert select_jobs([game], Journal(tmp_path).records(), set(), check + timedelta(minutes=19), settings)[2] == ()
    due = select_jobs([game], Journal(tmp_path).records(), set(), check + timedelta(minutes=20), settings)[2]
    journal.checkpoint(due[0], check + timedelta(minutes=20), "failed")
    assert select_jobs([game], Journal(tmp_path).records(), set(), check + timedelta(hours=2), settings)[2] == ()
    assert select_jobs([game], {}, {GAME}, check + timedelta(hours=2), settings)[2] == ()


def test_autonomous_game_lifecycle(tmp_path):
    from src.phase2.evaluation import write_report

    clock = Clock()
    configuration = replace(ServiceSettings.load(root=tmp_path).with_mode("detailed"), environment="simulation")
    # Feature updating is exercised independently against the original full data.
    configuration = replace(configuration, phase1=replace(configuration.phase1, correction_hours=1,
                            intervals=configuration.phase1.intervals | {"features": 0}))
    nba, injury = FixtureNba(clock), FixtureInjuries(clock)
    pipeline = Pipeline(configuration.phase1, nba, injury, now=clock, bootstrap=fixture_history)
    ledger = Ledger(tmp_path, now=clock, environment="simulation")
    predictor = Predictor()

    class ShadowProbe:
        registrations = []

        def capture(self, game, snapshot_id):
            assert ledger.games(game["game_id"])[0]["official_snapshot_id"] == snapshot_id
            assert clock() < TIP
            self.registrations.append(snapshot_id)
            raise OSError("experimental archive unavailable")

    shadows = ShadowProbe()
    service = Service(configuration, pipeline, ledger, predictor, report_writer=write_report, shadows=shadows)
    clock.at(-600)
    service.tick()
    assert nba.calls == ["schedule"]
    clock.at(-200)
    service.tick()
    assert nba.calls == ["schedule"]
    clock.at(-180)
    assert service.tick()["saved"] == 1
    initial = ledger.snapshots(GAME)[0]
    assert initial["stage"] == "initial"
    model = [row for row in ledger.predictions(GAME) if row["kind"] == "model"]
    assert {row["team_id"] for row in model} == {HOME, AWAY}
    assert len(model) == 42
    clock.at(-120)
    service.tick()
    assert len(ledger.snapshots(GAME)) == 2
    assert next(row for row in ledger.snapshot_players(GAME) if row["player_id"] == HOME * 10 + 5)["availability"] == "confirmed_unavailable"
    clock.at(-60)
    service.tick()
    clock.at(-30)
    service.tick()
    clock.at(-10)
    service.tick()
    calls_before_final = list(nba.calls)
    assert not shadows.registrations
    clock.at(-5)
    service = Service(configuration, pipeline, ledger, predictor, report_writer=write_report, shadows=shadows)
    assert service.tick()["saved"] == 1
    assert nba.calls == calls_before_final
    official = ledger.games(GAME)[0]["official_snapshot_id"]
    assert official is not None
    assert shadows.registrations == [official]
    assert service.tick()["saved"] == 0
    clock.at(0)
    service.tick()
    assert ledger.games(GAME)[0]["lifecycle"] == "locked"
    assert len(nba.calls) == len(calls_before_final)
    clock.at(150)
    assert service.tick()["evaluated"] == 0
    assert "box" not in nba.calls
    nba.games[0]["status"] = "final"
    clock.at(170)
    assert service.tick()["evaluated"] > 0
    assert nba.calls.count("box") == 1
    evaluations = ledger.evaluations(GAME, official_only=True)
    row = next(item for item in evaluations if item["player_id"] == HOME * 10
               and item["target"] == "pts" and item["kind"] == "model")
    assert row["actual_value"] == 24 and row["outcome"] == 1
    assert row["brier"] == pytest.approx((1 - row["probability"]) ** 2)
    assert any(item["player_id"] == HOME * 10 + 6 and item["outcome"] is None
               and item["evaluation_status"].startswith("void") for item in evaluations)
    assert ledger.games(GAME)[0]["official_snapshot_id"] == official
    assert not (tmp_path / "predictions.sqlite3").exists()
    assert (tmp_path / "simulation-predictions.sqlite3").exists()
    finished = write_report(ledger, pipeline.store.view(), clock())
    assert finished["daily"]["new_training_examples"] > 0
    nba.corrected = True
    clock.at(810)  # 8 a.m. Central the next day
    assert service.tick()["evaluated"] > 0
    corrected = next(item for item in ledger.evaluations(GAME, official_only=True)
                     if item["player_id"] == HOME * 10 and item["target"] == "pts" and item["kind"] == "model")
    assert corrected["actual_value"] == 18 and corrected["outcome"] == 0
    assert corrected["probability"] == row["probability"]
    assert len([item for item in ledger.evaluations(GAME, official_only=True, history=True)
                if item["player_id"] == HOME * 10 and item["target"] == "pts" and item["kind"] == "model"]) == 2
    report = write_report(ledger, pipeline.store.view(), clock())
    assert report["metrics"]
    assert report["training_readiness"]["labeled_examples"] > 0
    assert report["daily"]["new_training_examples"] == 0
    assert report["daily"]["box_corrections"] == 1
    assert report["training_dataset"]["dataset"]


def test_backup_restore_keeps_sqlite_and_parquet_and_refuses_overwrite(tmp_path):
    store = ParquetStore(tmp_path / "actual")
    store.append({"games": pd.DataFrame([{"game_id": GAME}])})
    with sqlite3.connect(store.root / "usage.sqlite3") as connection:
        connection.execute("CREATE TABLE count (n INTEGER)")
        connection.execute("INSERT INTO count VALUES (3)")
    path = backup(store.root, tmp_path / "backups")
    copy = restore(path, tmp_path / "restored")
    assert ParquetStore(copy).view().read("games").game_id.tolist() == [GAME]
    with sqlite3.connect(copy / "usage.sqlite3") as connection:
        assert connection.execute("SELECT n FROM count").fetchone() == (3,)
    with pytest.raises(FileExistsError):
        restore(path, copy)
    (path / "data" / "usage.sqlite3").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="verification"):
        restore(path, tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()


def test_simultaneous_game_windows_share_a_single_collection_batch(tmp_path):
    clock = Clock()
    settings = replace(ServiceSettings.load(root=tmp_path), environment="simulation")
    nba, injury = FixtureNba(clock), FixtureInjuries(clock)
    nba.games.append(matchup("0022600501"))
    pipeline = Pipeline(settings.phase1, nba, injury, now=clock, bootstrap=fixture_history)
    ledger = Ledger(tmp_path, now=clock, environment="simulation")
    service = Service(settings, pipeline, ledger, Predictor())
    clock.at(-600)
    service.tick()
    clock.at(-180)
    assert service.tick()["saved"] == 2
    assert nba.calls.count("rosters") == 1
    assert injury.calls == 1
    assert nba.http.batches[-1] == (2, "normal")
    assert len(ledger.forecast_game_ids()) == 2


def test_morning_reconciliation_observes_a_final_after_retry_cap(tmp_path):
    clock = Clock()
    settings = replace(ServiceSettings.load(root=tmp_path).with_mode("detailed"), environment="simulation", final_max_attempts=1)
    nba, injury = FixtureNba(clock), FixtureInjuries(clock)
    pipeline = Pipeline(settings.phase1, nba, injury, now=clock, bootstrap=fixture_history)
    ledger = Ledger(tmp_path, now=clock, environment="simulation")
    service = Service(settings, pipeline, ledger, Predictor())
    clock.at(-600)
    service.tick()
    clock.at(150)
    service.tick()
    assert "box" not in nba.calls
    assert ledger.games(GAME)[0]["lifecycle"] == "missed"
    clock.at(190)
    service.tick()
    assert nba.calls.count("schedule") == 2
    nba.games[0]["status"] = "final"
    clock.at(810)
    service.tick()
    assert nba.calls.count("box") == 1
    assert GAME in set(pipeline.store.view().read("box_versions").game_id)
    assert not ledger.predictions(GAME)


def test_startup_recovers_new_finals_and_exhausted_games_after_pregame_forecast(tmp_path, monkeypatch):
    clock = Clock()
    settings = replace(ServiceSettings.load(root=tmp_path).with_mode("detailed"), environment="simulation",
                       final_max_attempts=1)
    nba, injury = FixtureNba(clock), FixtureInjuries(clock)
    known_id, discovered_id = "0022600498", "0022600499"
    past_tip = TIP - timedelta(days=2)
    past_day = timestamp(past_tip).tz_convert(settings.phase1.timezone).date().isoformat()
    nba.games.append(matchup(known_id, tip=past_tip) | {"game_date": past_day})
    pipeline = Pipeline(settings.phase1, nba, injury, now=clock, bootstrap=fixture_history)
    ledger = Ledger(tmp_path, now=clock, environment="simulation")
    predictor = Predictor()
    service = Service(settings, pipeline, ledger, predictor)
    service.journal.anchor(clock() - timedelta(days=3), settings.phase1.timezone)
    service.tick()
    service.tick()
    assert any(row["game_id"] == known_id and row["result"] == "failed"
               for row in service.journal.records().values())

    # The morning schedule predates two finals. A successful fallback can be reported as partial.
    nba.games[-1]["status"] = "final"
    nba.games.append(matchup(discovered_id, tip=past_tip, status="final") | {"game_date": past_day})
    schedule = nba.schedule
    nba.http.failures = []

    def fallback(season):
        nba.http.failures.append({"source": SOURCE, "message": "Official schedule unavailable"})
        return schedule(season)

    monkeypatch.setattr(nba, "schedule", fallback)
    nba.calls.clear()
    clock.at(-179)
    service = Service(settings, pipeline, ledger, predictor)
    service.start_recovery()
    first = service.tick()
    assert first["collection"]["schedule"] == "partial"
    assert first["saved"] == 1
    assert "box" not in nba.calls

    assert service.tick()["collection"]["completed"] == "ok"
    assert {known_id, discovered_id} <= set(pipeline.store.view().read("box_versions").game_id)
    assert nba.calls.count("schedule") == 1
    assert nba.calls.count("box") == 2
    service.tick()
    assert nba.calls.count("box") == 2


def test_startup_recovers_known_final_while_schedule_refresh_is_unavailable(tmp_path, monkeypatch):
    clock = Clock()
    settings = replace(ServiceSettings.load(root=tmp_path), environment="simulation")
    nba = FixtureNba(clock)
    pipeline = Pipeline(settings.phase1, nba, FixtureInjuries(clock), now=clock, bootstrap=fixture_history)
    ledger = Ledger(tmp_path, now=clock, environment="simulation")
    past_tip = TIP - timedelta(days=2)
    past_day = timestamp(past_tip).tz_convert(settings.phase1.timezone).date().isoformat()
    past = matchup(tip=past_tip, status="final") | nba.stamp() | {"game_date": past_day}
    pipeline.store.append({"games": pd.DataFrame([past])})

    def unavailable(_season):
        nba.calls.append("schedule")
        raise OSError("Schedule sources are unavailable")

    monkeypatch.setattr(nba, "schedule", unavailable)
    service = Service(settings, pipeline, ledger, Predictor())
    service.start_recovery()
    assert service.tick()["collection"]["schedule"] == "failed"
    assert service.tick()["collection"]["completed"] == "ok"
    assert GAME in set(pipeline.store.view().read("box_versions").game_id)
    assert nba.calls == ["schedule", "box"]


def test_cup_final_uses_game_windows_and_settles_outside_regular_season_coverage(tmp_path):
    clock = Clock()
    settings = replace(ServiceSettings.load(root=tmp_path), environment="simulation")
    nba = FixtureNba(clock)
    cup_id = "0062600001"
    nba.games[0] = matchup(cup_id) | {"game_type": "cup_final", "regular_season": False, "neutral_site": True}
    pipeline = Pipeline(settings.phase1, nba, FixtureInjuries(clock), now=clock, bootstrap=fixture_history)
    ledger = Ledger(tmp_path, now=clock, environment="simulation")
    service = Service(settings, pipeline, ledger, Predictor())

    service.tick()
    (game,) = pipeline.store.view().read("games").to_dict("records")
    assert game["game_type"] == "cup_final" and not game["regular_season"]
    check = pipeline.store.view().read("schedule_checks").iloc[-1]
    assert check["count"] == 1 and check["regular_count"] == 0

    clock.at(-180)
    assert service.tick()["saved"] == 1
    clock.at(-5)
    assert service.tick()["saved"] == 1
    assert ledger.games(cup_id)[0]["official_snapshot_id"] is not None
    assert len([row for row in ledger.predictions(cup_id, official_only=True) if row["kind"] == "model"]) == 42

    clock.at(180)
    nba.games[0]["status"] = "final"
    assert service.tick()["evaluated"] > 0
    view = pipeline.store.view()
    for table in ("players", "teams"):
        boxes = latest_box(view, table).loc[lambda rows: rows.game_id.eq(cup_id)]
        assert not boxes.empty and boxes.game_type.eq("cup_final").all()
        assert boxes.regular_season.eq(False).all() and boxes.neutral_site.eq(True).all()
    coverage = quality_report(view, "2026-27", clock())
    assert "2026-27" not in coverage["seasons"]
    assert coverage["latest_completed_game"]["game_id"] == cup_id
    assert coverage["missing_games"] == []
