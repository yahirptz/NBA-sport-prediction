from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import json
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from src.phase1.__main__ import due_jobs, serve
from src.phase1.config import JOBS, Settings
from src.phase1.http import CollectionDeadline, CollectionStopped, Collector, ProviderCooldown
from src.phase1.storage import JobBusy, ParquetStore, job_lock


def _rows(**columns):
    return pd.DataFrame([columns])


def test_staged_parquet_failure_keeps_previous_commit_and_can_resume(tmp_path, monkeypatch):
    store = ParquetStore(tmp_path)
    store.append({"games": _rows(game_id="complete-before")})
    prior_view = store.view()
    standard_writer = pd.DataFrame.to_parquet

    def interrupted(frame, path, **kwargs):
        if path.name == "players.parquet":
            raise OSError("Simulated storage interrupt")
        return standard_writer(frame, path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_parquet", interrupted)
        with pytest.raises(OSError, match="interrupt"):
            store.append({"games": _rows(game_id="complete-after"), "players": _rows(player_id=17)})

    assert store.view().read("games")["game_id"].tolist() == ["complete-before"]
    assert store.view().read("players").empty
    assert not list(store.directory.glob(".pending-*"))

    abandoned = store.directory / ".pending-abrupt-termination"
    abandoned.mkdir()
    _rows(game_id="orphan").to_parquet(abandoned / "games.parquet", index=False)
    assert store.view().read("games")["game_id"].tolist() == ["complete-before"]
    with job_lock(tmp_path):
        store.recover()
    assert not abandoned.exists()
    store.append({"games": _rows(game_id="complete-after"), "players": _rows(player_id=17)})
    assert prior_view.read("games")["game_id"].tolist() == ["complete-before"]
    assert store.view().read("games")["game_id"].tolist() == ["complete-before", "complete-after"]
    assert store.view().read("players")["player_id"].tolist() == [17]


def test_pipeline_lock_prevents_another_process_and_releases_after_owner_returns(tmp_path):
    worker = """
import sys
from pathlib import Path
from src.phase1.storage import JobBusy, job_lock
try:
    with job_lock(Path(sys.argv[1])):
        print("acquired")
except JobBusy:
    print("busy")
"""
    command = [sys.executable, "-c", worker, str(tmp_path)]
    with job_lock(tmp_path):
        contender = subprocess.run(command, capture_output=True, check=True, text=True, timeout=10)
    next_owner = subprocess.run(command, capture_output=True, check=True, text=True, timeout=10)
    assert contender.stdout.strip() == "busy"
    assert next_owner.stdout.strip() == "acquired"


def _settings(tmp_path, **intervals):
    original = Settings.load(root=tmp_path)
    return replace(original, intervals={name: intervals.get(name, 0) for name in JOBS})


def test_schedule_slot_follows_local_morning_and_due_intervals_survive_restart(tmp_path):
    store = ParquetStore(tmp_path)
    settings = _settings(tmp_path, schedule=1440, completed=10, quality=30)
    assert tuple(due_jobs(store.view(), settings, "2026-12-03T13:59:00Z")) == ("schedule", "completed", "quality")
    store.append({"runs": pd.DataFrame([
        {"job": "schedule", "finished_at": "2026-12-02T14:20:00Z"},
        {"job": "completed", "finished_at": "2026-12-03T13:55:00Z"},
        {"job": "quality", "finished_at": "2026-12-03T13:44:00Z"},
    ])})
    restarted = ParquetStore(tmp_path)
    assert tuple(due_jobs(restarted.view(), settings, "2026-12-03T13:59:00Z")) == ()
    assert tuple(due_jobs(restarted.view(), settings, "2026-12-03T14:00:00Z")) == ("schedule",)
    assert tuple(due_jobs(restarted.view(), settings, "2026-12-03T14:05:00Z")) == ("schedule", "completed")
    assert tuple(due_jobs(restarted.view(), settings, "2026-12-03T14:14:00Z")) == (
        "schedule", "completed", "quality"
    )


def test_scheduler_retries_overlap_and_exits_after_shutdown(tmp_path):
    now = datetime(2026, 12, 3, 14, tzinfo=timezone.utc)
    store = ParquetStore(tmp_path)
    attempts = []

    def run(jobs):
        attempts.append(jobs)
        if len(attempts) == 1:
            raise JobBusy("Fixture writer is already running")
        store.append({"runs": _rows(job="completed", finished_at=now.isoformat())})

    class Shutdown:
        def __init__(self):
            self.delays = []

        def wait(self, seconds):
            self.delays.append(seconds)

        def is_set(self):
            return len(self.delays) == 3

    shutdown = Shutdown()
    pipeline = SimpleNamespace(now=lambda: now, run=run, store=store, settings=_settings(tmp_path, completed=10))
    serve(pipeline, shutdown, poll_seconds=0.25)
    assert attempts == [("completed",), ("completed",)]
    assert shutdown.delays == [0.25, 0.25, 0.25]


class MockClock:
    def __init__(self):
        self.elapsed = 0
        self.delays = []
        self.start = datetime(2026, 12, 3, 14, tzinfo=timezone.utc)

    def clock(self):
        return self.elapsed

    def wait(self, seconds):
        self.delays.append(seconds)
        self.elapsed += seconds

    def now(self):
        return self.start + timedelta(seconds=self.elapsed)


class MockSession:
    def __init__(self, clock, responses):
        self.responses = iter(responses)
        self.clock = clock
        self.calls = []

    def get(self, url, *, headers, timeout):
        self.calls.append((self.clock.elapsed, headers.copy(), timeout))
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        status, response_headers, content = item
        response = requests.Response()
        response.status_code = status
        response.url = url
        response._content = content
        response.headers.update(response_headers)
        return response


def _collector(tmp_path, clock, responses, **settings):
    session = MockSession(clock, responses)
    collector = Collector(tmp_path, session=session, clock=clock.clock, wait=clock.wait, now=clock.now,
                          interval=0.25, **settings)
    return collector, session


@pytest.mark.parametrize("retry_after_format", ["seconds", "http-date"])
def test_http_respects_retry_after_and_uses_conditional_cache(tmp_path, retry_after_format):
    clock = MockClock()
    retry_after = ("7" if retry_after_format == "seconds"
                   else format_datetime(clock.start + timedelta(seconds=7), usegmt=True))
    modified = format_datetime(clock.start, usegmt=True)
    responses = [
        (429, {"Retry-After": retry_after}, b""),
        (200, {"ETag": '"fixture-v1"', "Last-Modified": modified}, b"valid NBA fixture bytes"),
        (304, {}, b""),
    ]
    collector, session = _collector(tmp_path, clock, responses, timeout=4)
    url = "https://nba.example/fixture"
    assert collector.get(url).content == b"valid NBA fixture bytes"
    assert collector.get(url).content == b"valid NBA fixture bytes"
    assert [call[0] for call in session.calls] == [0, 7, 7.25]
    assert session.calls[0][2] == (4, 4)
    assert session.calls[-1][1]["If-None-Match"] == '"fixture-v1"'
    assert session.calls[-1][1]["If-Modified-Since"] == modified
    assert len(list((tmp_path / "raw" / "objects").iterdir())) == 1
    metadata = [json.loads(file.read_text()) for file in (tmp_path / "raw" / "retrievals").iterdir()]
    assert sorted(row["http_status"] for row in metadata) == [200, 304]


def test_http_retries_transient_failures_with_exponential_backoff(tmp_path):
    clock = MockClock()
    responses = [requests.Timeout("fixture timeout"), (503, {}, b""), (200, {}, b"restored")]
    collector, session = _collector(tmp_path, clock, responses)
    assert collector.get("https://nba.example/fixture").content == b"restored"
    assert clock.delays == [1, 2]
    assert len(session.calls) == 3
    assert not collector.failures


def test_http_batch_deadline_limits_retries_without_affecting_later_work(tmp_path):
    clock = MockClock()
    collector, session = _collector(tmp_path, clock, [(503, {}, b""), (200, {}, b"restored")])
    url = "https://nba.example/fixture"
    with collector.batch(deadline=clock.now() + timedelta(seconds=1)):
        with pytest.raises(CollectionDeadline):
            collector.get(url, deadline=clock.now() + timedelta(seconds=4))
    assert [call[2] for call in session.calls] == [(0.5, 0.5)]
    assert not clock.delays
    assert collector.get(url).content == b"restored"
    assert len(session.calls) == 2


def test_http_long_provider_cooldown_is_reported_without_immediate_wait(tmp_path):
    clock = MockClock()
    collector, session = _collector(tmp_path, clock, [(429, {"Retry-After": "120"}, b"")])
    with pytest.raises(requests.HTTPError):
        collector.get("https://nba.example/fixture")
    assert clock.delays == []
    assert len(session.calls) == 1
    assert collector.failures[0]["source"] == "https://nba.example/fixture"

    restarted, later_session = _collector(tmp_path, clock, [(200, {}, b"independent"), (200, {}, b"resumed")])
    with pytest.raises(ProviderCooldown, match="120 more seconds"):
        restarted.get("https://nba.example/other-endpoint")
    assert later_session.calls == []
    assert restarted.get("https://archive.example/data").content == b"independent"
    assert clock.delays == []
    clock.wait(120)
    assert restarted.get("https://nba.example/fixture").content == b"resumed"
    assert [call[0] for call in later_session.calls] == [0, 120]


def test_http_shutdown_interrupts_retry_without_sending_another_request(tmp_path):
    clock = MockClock()
    stopped = False

    def interrupt_wait(seconds):
        nonlocal stopped
        assert seconds == 30
        stopped = True

    session = MockSession(clock, [(503, {"Retry-After": "30"}, b"")])
    collector = Collector(tmp_path, session=session, clock=clock.clock, wait=interrupt_wait, now=clock.now,
                          stop=lambda: stopped)
    with pytest.raises(CollectionStopped):
        collector.get("https://nba.example/source")
    assert len(session.calls) == 1
    restarted, _ = _collector(tmp_path, clock, [])
    with pytest.raises(ProviderCooldown, match="30 more seconds"):
        restarted.get("https://nba.example/source")
