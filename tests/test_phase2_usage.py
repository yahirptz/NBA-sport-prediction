from datetime import datetime, timedelta, timezone
import json

import pytest
import requests

from src.phase1.http import Collector, ProviderCooldown
from src.phase2.usage import BudgetExceeded, UsageManager


class Clock:
    def __init__(self, date=datetime(2026, 12, 3, 20, tzinfo=timezone.utc)):
        self.date = date
        self.elapsed = 0

    def now(self):
        return self.date + timedelta(seconds=self.elapsed)

    def monotonic(self):
        return self.elapsed

    def wait(self, seconds):
        self.elapsed += seconds


class Session:
    def __init__(self, clock, items):
        self.clock = clock
        self.calls = []
        self.items = iter(items)

    def get(self, url, *, headers, timeout):
        self.calls.append((url, dict(headers), self.clock.elapsed))
        status, data, received = next(self.items)
        result = requests.Response()
        result.status_code = status
        result.url = url
        result._content = data
        result.headers.update(received)
        return result


def _setup(tmp_path, clock, items, **settings):
    session = Session(clock, items)
    usage = UsageManager(tmp_path / "api.sqlite3", settings.pop("policies", None), now=clock.now)
    collector = Collector(tmp_path, usage=usage, interval=0, now=clock.now, session=session,
                          clock=clock.monotonic, wait=clock.wait, **settings)
    return collector, usage, session


def test_ttl_and_batch_avoid_requests_without_refreshing_source_timestamp(tmp_path):
    clock = Clock()
    url = "https://www.nba.com/players/injury-report"
    replies = [(200, b"report one", {}), (200, b"report two", {})]
    collector, usage, session = _setup(tmp_path, clock, replies, cache_ttl={"nba_injury": 120})
    with collector.batch(game_count=8, priority="important"):
        first = collector.get(url)
        reused = collector.get(url)
    clock.wait(119)
    cached = collector.get(url)
    assert first.content == reused.content == cached.content == b"report one"
    assert cached.collected_at == first.collected_at
    assert cached.served_from_cache and not first.served_from_cache
    assert len(session.calls) == 1
    clock.wait(1)
    assert collector.get(url).content == b"report two"
    today = usage.summary()["today"]
    assert today["requests"] == 2
    assert today["cache_hits"] == today["cache_misses"] == 2
    assert today["cache_hit_rate"] == 0.5
    assert today["duplicate_requests_prevented"] == 1
    assert today["requests_avoided_by_batch"] == 7


def test_force_refresh_can_revalidate_and_still_share_one_request(tmp_path):
    clock = Clock()
    url = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
    replies = [(200, b"schedule", {"ETag": "version"}), (304, b"", {})]
    collector, usage, session = _setup(tmp_path, clock, replies, cache_ttl=900)
    first = collector.get(url)
    clock.wait(15)
    with collector.batch(game_count=3, force=True):
        updated = collector.get(url)
        assert collector.get(url, force=True).content == b"schedule"
    assert updated.collected_at > first.collected_at
    assert session.calls[-1][1]["If-None-Match"] == "version"
    summary = usage.summary()
    assert summary["today"]["requests"] == 2
    assert summary["today"]["revalidated"] == 1
    assert summary["today"]["requests_avoided_by_batch"] == 2


def test_hard_daily_and_monthly_limits_survive_collectors_restarting(tmp_path):
    # Jan 1 UTC still belongs to December in Chicago.
    clock = Clock(datetime(2027, 1, 1, 5, 50, tzinfo=timezone.utc))
    reply = (200, b"source", {})
    url = "https://example.com/premium"
    policies = {"provider": {"hosts": ["example.com"], "daily_requests": 1, "monthly_requests": 2}}
    first, _, _ = _setup(tmp_path, clock, [reply], policies=policies)
    first.get(url)
    with pytest.raises(BudgetExceeded, match="daily_requests"):
        first.get(url)
    clock.wait(23 * 3600)
    restarted, usage, later = _setup(tmp_path, clock, [reply, reply], policies=policies)
    restarted.get(url)
    clock.wait(2 * 3600)
    restarted.get(url)
    clock.wait(24 * 3600)
    with pytest.raises(BudgetExceeded, match="monthly_requests"):
        restarted.get(url)
    assert len(later.calls) == 2
    result = usage.summary()
    assert result["today"]["requests"] == 0
    assert result["month"]["requests"] == 2
    assert result["month"]["blocked"] == 1


def test_credit_costs_headers_and_optional_budget_priority(tmp_path):
    clock = Clock()
    url = "https://paid.example.com/multi-stat"
    replies = [(200, b"one", {"X-Paid-Traces": "4", "X-RateLimit-Remaining": "80"}),
               (200, b"two", {})]
    policies = {"paid": {"hosts": ["paid.example.com"], "daily_credits": 10, "monthly_credits": 20,
                         "actual_credits_header": "X-Paid-Traces", "credits_per_request": 2,
                         "endpoint_credits": {url: 3, "https://paid.example.com/bulk": 4}, "optional_cutoff": 40}}
    collector, usage, session = _setup(tmp_path, clock, replies, policies=policies)
    collector.get(url)
    with collector.batch(priority="optional"):
        with pytest.raises(BudgetExceeded, match="optional request deferred"):
            collector.get(url)
    with collector.batch(priority="important"):
        collector.get(url)
        with pytest.raises(BudgetExceeded, match="daily_credits"):
            collector.get("https://paid.example.com/bulk")
    report = usage.summary()
    assert len(session.calls) == 2
    assert report["today"]["actual_credits"] == 4
    assert report["today"]["estimated_credits"] == 6
    assert report["today"]["budgeted_credits"] == 7
    paid = next(row for row in report["providers"] if row["provider"] == "paid")
    assert paid["remaining"]["daily_credits"] == 3
    assert paid["reported_quota"]["reported_remaining"] == 80
    assert any(row["threshold"] == 50 for row in report["warnings"])



def test_retries_charge_each_request_and_account_rate_limits(tmp_path):
    clock = Clock()
    url = "https://provider.example.com/results"
    replies = [(429, b"try again", {"Retry-After": "3"}), (200, b"result", {})]
    collector, usage, session = _setup(
        tmp_path, clock, replies,
        policies={"example": {"hosts": ["provider.example.com"], "credits_per_request": 1, "min_interval": 5}},
    )
    assert collector.get(url).content == b"result"
    assert [call[2] for call in session.calls] == [0, 5]
    today = usage.summary()["today"]
    assert today["requests"] == today["estimated_credits"] == 2
    assert today["failed"] == today["retried"] == today["successful"] == 1


def test_persistent_refusal_and_private_query_never_enter_logs_or_provenance(tmp_path, caplog):
    clock = Clock()
    url = "https://cdn.nba.com/live/game.json?api_key=fixture-secret"
    collector, usage, session = _setup(tmp_path, clock, [(403, b"denied", {})], refusal_seconds=60)
    with pytest.raises(requests.HTTPError) as denied:
        collector.get(url)
    assert "fixture-secret" not in str(denied.value)
    restarted, _, second = _setup(tmp_path, clock, [], refusal_seconds=60)
    with pytest.raises(ProviderCooldown) as hold:
        restarted.get("https://cdn.nba.com/other.json?api_key=fixture-secret")
    assert hold.value.response.status_code == 403
    assert not second.calls and len(session.calls) == 1
    assert "fixture-secret" not in json.dumps(usage.summary())
    assert "fixture-secret" not in json.dumps(collector.failures)
    assert "fixture-secret" not in caplog.text


def test_cache_identity_is_sensitive_to_headers_without_storing_credentials(tmp_path):
    clock = Clock()
    url = "https://paid.example.com/player?credential=fixture-secret"
    collector, _, session = _setup(tmp_path, clock, [(200, b"account A", {}), (200, b"account B", {})],
                                   cache_ttl=100)
    assert collector.get(url, headers={"Authorization": "Bearer account-A"}).content == b"account A"
    assert collector.get(url, headers={"Authorization": "Bearer account-B"}).content == b"account B"
    assert collector.get(url, headers={"Authorization": "Bearer account-A"}).content == b"account A"
    assert len(session.calls) == 2
    for metadata in (tmp_path / "raw" / "retrievals").glob("*.json"):
        payload = metadata.read_text()
        assert "fixture-secret" not in payload
        assert "Bearer" not in payload


def test_redirect_accounts_destination_before_sending_and_strips_logs(tmp_path):
    clock = Clock()
    origin = "https://example.org/official"
    destination = "https://storage.example/data?signature=fixture-secret"

    class RedirectSession(requests.Session):
        def __init__(self):
            super().__init__()
            self.transports = []

        def get(self, url, *, headers, allow_redirects, timeout):
            assert allow_redirects is False
            self.transports.append(url)
            response = requests.Response()
            response.status_code, response.url = 302, url
            response._next = requests.Request("GET", destination).prepare()
            return response

        def send(self, request, *, allow_redirects, timeout):
            assert allow_redirects is False
            self.transports.append(request.url)
            response = requests.Response()
            response.status_code, response.url = 200, request.url
            response._content = b"download"
            return response

    policy = {"storage": {"hosts": ["storage.example"], "daily_requests": 1}}
    usage = UsageManager(tmp_path / "api.sqlite3", policy, now=clock.now)
    session = RedirectSession()
    collector = Collector(tmp_path, usage=usage, session=session, interval=0, now=clock.now,
                          clock=clock.monotonic, wait=clock.wait)
    assert collector.get(origin).content == b"download"
    with pytest.raises(BudgetExceeded, match="storage daily_requests"):
        collector.get(origin, force=True)
    assert session.transports == [origin, destination, origin]
    summary = usage.summary()
    assert summary["today"]["requests"] == 3
    assert summary["today"]["redirected"] == 2
    assert summary["today"]["blocked"] == 1
    assert "fixture-secret" not in json.dumps(summary)


def test_legacy_download_preserves_verified_cache_and_uses_shared_budget(tmp_path, monkeypatch):
    from src import download_data
    from src.phase2 import runtime

    clock = Clock()
    source, usage, session = _setup(tmp_path, clock, [(200, b"PAR1synthetic fixturePAR1", {})])
    monkeypatch.setattr(download_data, "RAW", tmp_path / "academic")
    monkeypatch.setattr(download_data, "SEASONS", ["2024-25"])
    monkeypatch.setattr(runtime, "collector_for", lambda **options: source)
    monkeypatch.setattr(source.session, "close", lambda: None, raising=False)
    download_data.download()
    download_data.download()
    saved = json.loads((download_data.RAW / "manifest.json").read_text())
    assert len(session.calls) == 1
    assert saved["2024-25"]["downloaded_at"] == clock.now().isoformat()
    assert usage.summary()["today"]["requests"] == 1


def test_legacy_refresh_carries_usage_priority_into_workers(tmp_path, monkeypatch):
    from src import nba_data
    from src.phase2 import runtime

    clock = Clock()
    replies = [(200, b"fixture", {}), (200, b"fixture", {})]
    collector, usage, _ = _setup(tmp_path, clock, replies)
    monkeypatch.setattr(runtime, "collector_for", lambda: collector)
    monkeypatch.setattr(collector.session, "close", lambda: None, raising=False)
    monkeypatch.setattr(nba_data, "TEAM_SLUGS", {})

    def fake_refresh_parquet(url, name, columns, fetch):
        payload, retrieved = nba_data._fetched(fetch, url)
        assert payload == b"fixture"
        assert retrieved == clock.now().isoformat()

    monkeypatch.setattr(nba_data, "refresh_parquet", fake_refresh_parquet)
    assert nba_data.refresh(tmp_path / "operational") == []
    report = usage.summary()
    assert report["today"]["requests"] == 2
    assert {row["priority"] for row in report["recent"]} == {"optional"}
