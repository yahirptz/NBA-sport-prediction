"""Verify service schedules and actual managed transport attempts against a synthetic slate."""
from collections import Counter
from dataclasses import replace
from datetime import timedelta
import json

import requests

from src.phase1.http import Collector
from src.phase1.injuries import INDEX_URL
from src.phase1.pipeline import Pipeline
from src.phase1.sources import BOXSCORE_URL, SCOREBOARD_URL, SCHEDULE_URL, parse_official_scoreboard
from src.phase1.storage import timestamp
from src.phase2.config import ServiceSettings, current_api_mode, save_api_mode
from src.phase2.ledger import Ledger
from src.phase2.prediction import Predictor
from src.phase2.scheduler import Journal, daily_job, pregame_jobs, select_jobs
from src.phase2.service import STATUS_FILE, Service
from src.phase2.usage import UsageManager
from test_phase2_service import AWAY, GAME, HOME, TIP, Clock, FixtureInjuries, FixtureNba, fixture_history, matchup


SECOND_GAME = "0022600501"
ROSTER_URL = "https://basketball-data.billmill.org/nba/stats/rosters_daily/season=2027/data.parquet"


class MockTransport:
    def __init__(self):
        self.urls = []

    def get(self, url, **options):
        self.urls.append(url)
        response = requests.Response()
        response.url = url
        response.status_code = 200
        response._content = b"{}"
        return response


class LoggedNBA(FixtureNba):
    def __init__(self, clock, http):
        super().__init__(clock)
        self.http = http
        self.games.append(matchup(SECOND_GAME))

    def schedule(self, season):
        self.http.get(SCHEDULE_URL)
        return super().schedule(season)

    def rosters(self, season):
        self.http.get(ROSTER_URL)
        return super().rosters(season)

    def game_statuses(self, games):
        self.http.get(SCOREBOARD_URL)
        targets = {game["game_id"] for game in games}
        return [game | self.stamp() for game in self.games if game["game_id"] in targets]

    def box_score(self, game):
        self.http.get(BOXSCORE_URL.format(game_id=game["game_id"]))
        return super().box_score(game)


class LoggedInjuries(FixtureInjuries):
    def __init__(self, clock, http):
        super().__init__(clock)
        self.http = http

    def reports(self, *args, **kwargs):
        self.http.get(INDEX_URL)
        return super().reports(*args, **kwargs)


class PropSpy:
    def __init__(self):
        self.market_windows = []

    def pending_games(self):
        return ()

    def sync(self, games):
        return True

    def analyze(self, *args, **kwargs):
        return True

    def settle(self, *args):
        return 0

    def refresh(self, view, jobs, **kwargs):
        self.market_windows.append(tuple(job.stage for job in jobs))
        return {"status": "mock"}


def _service(root, mode, *, clock=None):
    clock = clock or Clock()
    config = replace(ServiceSettings.load(root=root).with_mode(mode), environment="simulation")
    config = replace(config, phase1=replace(config.phase1, historical_start=2026,
                                            intervals=config.phase1.intervals | {"features": 0}))
    usage = UsageManager(root / "api-usage.sqlite3", config.providers, now=clock)
    session = MockTransport()
    collector = Collector(root, session=session, usage=usage, now=clock, cache_ttl=config.cache_ttl, interval=0)
    nba = LoggedNBA(clock, collector)
    injury = LoggedInjuries(clock, collector)
    pipeline = Pipeline(config.phase1, nba, injury, now=clock, bootstrap=fixture_history)
    ledger = Ledger(root, now=clock, environment="simulation")
    return config, clock, usage, session, nba, injury, Service(config, pipeline, ledger, Predictor(), props=PropSpy())


def _replay_slate(root, mode):
    config, clock, usage, session, nba, injury, service = _service(root, mode)
    for value in (-600, -181, -180, -179, -120, -60, -30, -16, -15, -10, -5, 0):
        clock.at(value)
        service.tick()
    attempts_through_tipoff = Counter(session.urls)
    for game in nba.games:
        game["status"] = "in_progress"
    clock.at(config.final_check_minutes - 1)
    service.tick()
    assert Counter(session.urls) == attempts_through_tipoff
    clock.at(config.final_check_minutes)
    service.tick()
    assert nba.calls.count("box") == 0
    retry_at = config.final_check_minutes + config.final_retry_minutes
    for game in nba.games:
        game["status"] = "final"
    clock.at(retry_at - 1)
    service.tick()
    before = len(session.urls)
    clock.at(retry_at)
    result = service.tick()
    assert len(session.urls) > before
    assert result["evaluated"] > 0
    assert nba.calls.count("box") == 2
    clock.at(retry_at + 35)
    settled_count = len(session.urls)
    service.tick()
    assert len(session.urls) == settled_count
    assert all(row["official_snapshot_id"] for row in service.ledger.games())
    accounting = usage.summary()["month"]
    assert accounting["requests"] == settled_count
    assert accounting["requests_avoided_by_batch"] > 0
    return dict(attempts_through_tipoff=attempts_through_tipoff, total=Counter(session.urls),
                market_windows=service.props.market_windows, injuries=injury.calls, accounting=accounting)


def test_economy_reduces_measured_requests_for_shared_slate(tmp_path):
    economy = _replay_slate(tmp_path / "economy", "economy")
    detailed = _replay_slate(tmp_path / "detailed", "detailed")
    assert economy["attempts_through_tipoff"] == Counter({SCHEDULE_URL: 1, INDEX_URL: 2, ROSTER_URL: 1})
    assert economy["total"] == economy["attempts_through_tipoff"] + Counter({SCOREBOARD_URL: 2,
                                                                         BOXSCORE_URL.format(game_id=GAME): 1,
                                                                         BOXSCORE_URL.format(game_id=SECOND_GAME): 1})
    assert detailed["injuries"] == 5 and detailed["attempts_through_tipoff"][INDEX_URL] == 5
    assert sum(detailed["attempts_through_tipoff"].values()) == 8
    assert sum(detailed["total"].values()) == 12
    assert economy["market_windows"] == [] and len(detailed["market_windows"]) == 4
    assert economy["accounting"]["actual_credits"] is None  # Mock and free endpoints had no billed credit observations.


def test_mode_changes_are_local_and_do_not_repeat_an_earlier_refresh(tmp_path):
    config, clock, _, session, _, _, service = _service(tmp_path, "economy")
    assert current_api_mode(config) == "economy"
    for value in (-600, -180, -15):
        clock.at(value)
        assert service.tick()["saved"] == (0 if value == -600 else 2)
    before = list(session.urls)
    save_api_mode(config, "detailed")
    assert current_api_mode(config) == "detailed"
    clock.at(-12)
    assert service.tick()["saved"] == 0  # The earlier Detailed lineup window cannot replace T–15 evidence.
    clock.at(-10)
    assert service.tick()["saved"] == 0  # The new profile's last_external stage already ran.
    assert list(session.urls) == before
    status = json.loads((tmp_path / STATUS_FILE).read_text())
    assert status["api_usage_mode"] == "detailed"
    assert status["next_external_refresh_at"] == (TIP + timedelta(minutes=150)).isoformat()
    assert status["next_external_refresh_stage"] == "postgame"
    clock.at(-5)
    assert service.tick()["saved"] == 2
    assert list(session.urls) == before


def test_economy_retries_and_reconciliation_use_durable_calendar_slots(tmp_path):
    config = ServiceSettings.load(root=tmp_path)
    schedule = pregame_jobs(matchup(), config)
    assert [job.stage for job in schedule] == ["initial", "last_external", "final"]
    assert [int((timestamp(TIP) - timestamp(job.due_at)).total_seconds() / 60) for job in schedule] == [180, 15, 5]
    soon = timestamp(TIP) + timedelta(minutes=179)
    assert select_jobs([matchup()], {}, {}, soon, config)[2] == ()
    check = soon + timedelta(minutes=1)
    journal = Journal(tmp_path)
    for _ in range(config.final_max_attempts):
        job, = select_jobs([matchup()], journal.records(), {}, check, config)[2]
        journal.checkpoint(job, check, "waiting", next_at=check + timedelta(minutes=30))
        check += timedelta(minutes=30)
    assert select_jobs([matchup()], journal.records(), {}, check, config)[2] == ()
    zone = config.phase1.timezone
    previous = daily_job("2026-12-04T16:00:00Z", zone, 8, "historical_reconcile", every_days=7)
    next_slot = daily_job("2026-12-04T16:00:00Z", zone, 8, "historical_reconcile", every_days=7, upcoming=True)
    assert previous.schedule_key == "2026-11-30" and next_slot.schedule_key == "2026-12-07"


def test_weekly_recovery_collects_game_after_economy_retry_cap(tmp_path):
    config, clock, _, _, nba, _, service = _service(tmp_path, "economy")
    clock.at(-600)
    service.tick()
    for attempt in range(config.final_max_attempts):
        clock.at(config.final_check_minutes + config.final_retry_minutes * attempt)
        service.tick()
    for game in nba.games:
        game["status"] = "final"
    clock.at(810)  # Friday morning refresh observes finals without asking for their boxes.
    service.tick()
    assert nba.calls.count("box") == 0
    clock.at(4 * 1440 + 810)  # The next configured weekly slot is Monday morning.
    service.tick()
    assert nba.calls.count("box") == 2
    records = Journal(tmp_path).records()
    assert {key[1] for key in records if key[2] == "historical_reconcile"} == {"2026-11-30", "2026-12-07"}


def test_scoreboard_updates_only_matching_games_and_preserves_overtime():
    record = {"gameId": GAME, "gameStatus": 3, "gameStatusText": "Final/OT", "period": 5,
              "gameTimeUTC": TIP.isoformat(), "homeTeam": {"teamId": HOME, "score": 124},
              "awayTeam": {"teamId": AWAY, "score": 120}}
    fixture = {"scoreboard": {"leagueId": "00", "games": [record]}}
    result, = parse_official_scoreboard(fixture, [matchup(), matchup(SECOND_GAME)], {"source": SCOREBOARD_URL})
    assert result["game_id"] == GAME and result["status"] == "final"
    assert result["home_score"] == 124 and result["game_minutes"] == 53
    delayed = matchup(tip=TIP + timedelta(minutes=20))
    assert parse_official_scoreboard(fixture, [delayed], {}) == []
