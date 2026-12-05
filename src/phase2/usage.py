"""Durable, provider-specific request accounting and quota checks."""
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from math import isfinite
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import requests

from src.phase1.storage import utc_now

USAGE_FILE = "api-usage.sqlite3"
BUILTIN_HOSTS = {
    "cdn.nba.com": "nba_cdn",
    "www.nba.com": "nba_web",
    "stats.nba.com": "nba_web",
    "ak-static.cms.nba.com": "nba_injury",
    "official.nba.com": "nba_injury",
    "basketball-data.billmill.org": "nba_archive",
    "huggingface.co": "huggingface",
}
DEFAULT_WARNINGS = (50, 75, 90, 100)
LIMIT_FIELDS = ("daily_requests", "monthly_requests", "daily_credits", "monthly_credits")
PRIORITIES = {"important", "normal", "optional"}


class BudgetExceeded(requests.RequestException):
    """A provider request was blocked before it went over local budget."""


def endpoint_url(url):
    """Keep an endpoint label without credentials, query values or fragments."""
    details = urlsplit(url)
    hostname = details.hostname or ""
    host = f"[{hostname}]" if ":" in hostname else hostname
    if details.port:
        host = f"{host}:{details.port}"
    return f"{details.scheme}://{host}{details.path}"


def _numeric(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) and result >= 0 else None


@dataclass(frozen=True)
class Policy:
    hosts: tuple = ()
    daily_requests: int | None = None
    monthly_requests: int | None = None
    daily_credits: float | None = None
    monthly_credits: float | None = None
    credits_per_request: float = 0
    endpoint_credits: dict = field(default_factory=dict)
    warning_thresholds: tuple = DEFAULT_WARNINGS
    optional_cutoff: int = 90
    min_interval: float = 0
    actual_credits_header: str | None = None
    remaining_header: str | None = None
    remaining_unit: str | None = None
    respect_reported_credits: bool = False
    shared_prefixes: tuple = ()

    def __post_init__(self):
        for name in ("daily_requests", "monthly_requests"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        for value in (self.daily_credits, self.monthly_credits, self.credits_per_request, self.min_interval,
                      *self.endpoint_credits.values()):
            if value is not None and _numeric(value) is None:
                raise ValueError("Provider credit costs, budgets and intervals must be nonnegative numbers")
        if (not 0 <= self.optional_cutoff <= 100
                or any(not 0 < threshold <= 100 for threshold in self.warning_thresholds)):
            raise ValueError("Budget thresholds must be percentages")
        if self.remaining_unit not in {None, "credits", "requests"}:
            raise ValueError("Remaining provider quota unit must be credits or requests")
        if not isinstance(self.respect_reported_credits, bool):
            raise ValueError("Reported credit enforcement must be a boolean")
        if isinstance(self.hosts, str) or isinstance(self.shared_prefixes, str):
            raise ValueError("Provider hosts and shared prefixes must be arrays")

    def estimated_cost(self, endpoint):
        prefixes = sorted(self.endpoint_credits, key=len, reverse=True)
        return float(next((self.endpoint_credits[prefix] for prefix in prefixes if endpoint.startswith(prefix)),
                          self.credits_per_request))

    def limits(self):
        return {name: getattr(self, name) for name in LIMIT_FIELDS}


class UsageManager:
    """Reserve quota in SQLite before each actual HTTP attempt, including retries."""

    def __init__(self, path, policies=None, *, now=utc_now, timezone="America/Chicago"):
        self.path = Path(path)
        self.now = now
        self.zone = ZoneInfo(timezone) if isinstance(timezone, str) else timezone
        self.policies = {name: Policy(**options) for name, options in (policies or {}).items()}
        self.default_policy = Policy()
        self.hosts = dict(BUILTIN_HOSTS)
        for provider, policy in self.policies.items():
            self.hosts.update((host.lower(), provider) for host in policy.hosts)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS usage (
                    id INTEGER PRIMARY KEY,
                    provider TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    requested_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    status INTEGER,
                    outcome TEXT,
                    retried INTEGER NOT NULL DEFAULT 0,
                    considered INTEGER NOT NULL DEFAULT 1,
                    estimated_credits REAL NOT NULL DEFAULT 0,
                    actual_credits REAL,
                    reported_remaining REAL,
                    remaining_unit TEXT
                );
                CREATE INDEX IF NOT EXISTS usage_provider_date ON usage(provider, requested_at);
                CREATE INDEX IF NOT EXISTS usage_date ON usage(requested_at);
            """)

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    def provider(self, url):
        parts = urlsplit(url)
        if parts.hostname == "www.nba.com" and parts.path.startswith("/players/injury-report"):
            return "nba_injury"
        return self.hosts.get(parts.hostname, parts.hostname or "unknown")

    def policy(self, url):
        return self.policies.get(self.provider(url), self.default_policy)

    def shared_endpoint(self, url):
        provider = self.provider(url)
        path = urlsplit(url).path
        return (provider in {"nba_archive", "nba_injury", "huggingface"}
                or provider == "nba_cdn" and ("/staticData/" in path or "/scoreboard/" in path)
                or any(endpoint_url(url).startswith(prefix) for prefix in self.policy(url).shared_prefixes))

    def _dates(self, now):
        local = now.astimezone(self.zone)
        day = datetime.combine(local.date(), time.min, tzinfo=self.zone)
        month = day.replace(day=1)
        return day.astimezone(timezone.utc).isoformat(), month.astimezone(timezone.utc).isoformat()

    def _insert(self, db, url, now, kind, priority, **values):
        columns = ("provider", "endpoint", "requested_at", "kind", "priority", *values)
        records = (self.provider(url), endpoint_url(url), now.astimezone(timezone.utc).isoformat(), kind,
                   priority, *values.values())
        names = ", ".join(columns)
        bind = ", ".join("?" for _ in columns)
        return db.execute(f"INSERT INTO usage ({names}) VALUES ({bind})", records).lastrowid

    def reserve(self, url, *, priority="normal", retried=False, estimated_credits=None):
        if priority not in PRIORITIES:
            raise ValueError(f"Unsupported request priority {priority!r}")
        policy = self.policy(url)
        now = self.now()
        day, month = self._dates(now)
        estimated = policy.estimated_cost(endpoint_url(url))
        if estimated_credits is not None:
            requested_cost = _numeric(estimated_credits)
            if requested_cost is None:
                raise ValueError("Estimated provider credits must be nonnegative and finite")
            estimated = max(estimated, requested_cost)
        reason = None
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            provider = self.provider(url)
            if any(limit is not None for limit in policy.limits().values()):
                counts = db.execute("""
                    SELECT SUM(requested_at >= :day) AS daily_requests, COUNT(*) AS monthly_requests,
                           SUM(CASE WHEN requested_at >= :day
                               THEN COALESCE(actual_credits, estimated_credits) ELSE 0 END) AS daily_credits,
                           SUM(COALESCE(actual_credits, estimated_credits)) AS monthly_credits
                      FROM usage
                     WHERE provider = :provider AND requested_at >= :month AND kind = 'request'
                    """, dict(day=day, month=month, provider=provider)).fetchone()
                for name, maximum in policy.limits().items():
                    if maximum is None:
                        continue
                    used = counts[name] or 0
                    cost = 1 if name.endswith("_requests") else estimated
                    if cost > 0 and used + cost > maximum:
                        reason = f"{name} limit reached ({used:g}/{maximum:g})"
                        break
                    if priority == "optional" and cost > 0 and used >= maximum * policy.optional_cutoff / 100:
                        reason = f"optional request deferred near {name} limit ({used:g}/{maximum:g})"
                        break
            if not reason and policy.respect_reported_credits and estimated:
                remaining = self._reported_credits(db, provider, month)
                if remaining is not None and remaining < estimated:
                    reason = f"reported provider credits insufficient ({remaining:g} remaining, {estimated:g} needed)"
            if reason:
                self._insert(db, url, now, "blocked", priority, outcome=reason)
            else:
                return self._insert(db, url, now, "request", priority, retried=int(retried),
                                    estimated_credits=estimated, outcome="reserved")
        raise BudgetExceeded(f"{self.provider(url)} {reason} for {endpoint_url(url)}")

    @staticmethod
    def _reported_credits(db, provider, month):
        quota = db.execute("""
            SELECT id, reported_remaining FROM usage WHERE provider = ? AND requested_at >= ?
                   AND reported_remaining IS NOT NULL AND remaining_unit = 'credits'
            ORDER BY id DESC LIMIT 1
        """, (provider, month)).fetchone()
        if quota is None:
            return None
        unconfirmed = db.execute("""
            SELECT SUM(COALESCE(actual_credits, estimated_credits)) FROM usage
            WHERE provider = ? AND requested_at >= ? AND kind = 'request' AND (id > ? OR outcome = 'reserved')
        """, (provider, month, quota["id"])).fetchone()[0]
        return max(0, quota["reported_remaining"] - (unconfirmed or 0))

    def finish(self, event, url, response=None, *, error=None, redirected=False):
        headers = response.headers if response is not None else {}
        policy = self.policy(url)
        actual = _numeric(headers.get(policy.actual_credits_header)) if policy.actual_credits_header else None
        if actual is None:
            actual = _numeric(headers.get("X-Credits-Charged"))
        remaining_header = policy.remaining_header
        unit = policy.remaining_unit
        if not remaining_header:
            for candidate, candidate_unit in (("X-Credits-Remaining", "credits"),
                                              ("X-RateLimit-Remaining", "requests"),
                                              ("RateLimit-Remaining", "requests"),
                                              ("X-Requests-Remaining", "requests")):
                if candidate in headers:
                    remaining_header, unit = candidate, candidate_unit
                    break
        remaining = _numeric(headers.get(remaining_header)) if remaining_header else None
        status = response.status_code if response is not None else None
        outcome = "redirected" if redirected else "success" if status in {200, 304} and error is None else "failed"
        with self._connection() as db:
            db.execute("""
                UPDATE usage SET status=?, outcome=?, actual_credits=?, reported_remaining=?, remaining_unit=?
                WHERE id=? AND kind='request'
            """, (status, outcome, actual, remaining, unit if remaining is not None else None, event))

    def record(self, url, kind, *, priority="normal", count=1):
        if kind not in {"cache_hit", "cache_miss", "duplicate", "batched", "cooldown"}:
            raise ValueError(f"Unknown usage event kind {kind!r}")
        if count > 0:
            with self._connection() as db:
                self._insert(db, url, self.now(), kind, priority, considered=count)

    def summary(self):
        day, month = self._dates(self.now())
        with self._connection() as db:
            aggregates = db.execute("""
                SELECT provider, endpoint, CASE WHEN requested_at >= :day THEN 'today' ELSE 'earlier' END AS period,
                       SUM(kind = 'request') AS requests,
                       SUM(outcome IN ('success', 'redirected') AND kind = 'request') AS successful,
                       SUM(outcome = 'redirected' AND kind = 'request') AS redirected,
                       SUM(outcome = 'failed' AND kind = 'request') AS failed,
                       SUM(outcome = 'reserved' AND kind = 'request') AS pending,
                       SUM(retried) AS retried,
                       SUM(kind = 'request' AND status = 304) AS revalidated,
                       SUM(kind = 'cache_hit') AS cache_hits,
                       SUM(kind = 'cache_miss') AS cache_misses,
                       SUM(kind = 'duplicate') AS duplicate_requests_prevented,
                       SUM(CASE WHEN kind = 'batched' THEN considered ELSE 0 END) AS requests_avoided_by_batch,
                       SUM(kind = 'blocked') AS blocked,
                       SUM(kind = 'cooldown') AS cooldown,
                       SUM(estimated_credits) AS estimated_credits,
                       SUM(actual_credits) AS actual_credits,
                       SUM(actual_credits IS NOT NULL) AS actual_credit_observations,
                       SUM(COALESCE(actual_credits, estimated_credits)) AS budgeted_credits
                  FROM usage WHERE requested_at >= :month
                 GROUP BY provider, endpoint, period
            """, {"day": day, "month": month}).fetchall()
            quota = db.execute("""
                SELECT provider, reported_remaining, remaining_unit, requested_at
                  FROM usage WHERE id IN (
                      SELECT MAX(id) FROM usage WHERE reported_remaining IS NOT NULL GROUP BY provider
                  )
            """).fetchall()
            recent = db.execute("""
                SELECT provider, endpoint, requested_at, kind, priority, status, outcome, retried,
                       estimated_credits, actual_credits
                  FROM usage WHERE kind IN ('request', 'blocked', 'cooldown')
                 ORDER BY id DESC LIMIT 30
            """).fetchall()
        metrics = ("requests", "successful", "failed", "pending", "retried", "redirected", "revalidated", "cache_hits",
                   "cache_misses", "duplicate_requests_prevented", "requests_avoided_by_batch", "blocked",
                   "cooldown", "estimated_credits", "actual_credits", "actual_credit_observations", "budgeted_credits")
        empty = dict.fromkeys(metrics, 0)
        periods = {name: empty.copy() for name in ("today", "month")}
        providers = defaultdict(lambda: {name: empty.copy() for name in ("today", "month")})
        endpoints = defaultdict(lambda: {name: empty.copy() for name in ("today", "month")})
        for row in aggregates:
            for period in ("month", "today") if row["period"] == "today" else ("month",):
                for item in (periods, providers[row["provider"]], endpoints[(row["provider"], row["endpoint"])]):
                    for metric in metrics:
                        item[period][metric] += row[metric] or 0
        quotas = {row["provider"]: {key: row[key] for key in ("reported_remaining", "remaining_unit", "requested_at")}
                  for row in quota}
        warnings = []
        rows = []
        for name in sorted(set(BUILTIN_HOSTS.values()) | set(self.policies) | set(providers)):
            policy = self.policies.get(name, self.default_policy)
            data = providers[name]
            limits = policy.limits()
            remaining = {}
            for field_name, limit in limits.items():
                if limit is None:
                    continue
                period, measure = field_name.split("_", 1)
                used = data["today" if period == "daily" else "month"][
                    "requests" if measure == "requests" else "budgeted_credits"]
                remaining[field_name] = max(0, limit - used)
                percentage = used / limit * 100 if limit else 100
                level = max((threshold for threshold in policy.warning_thresholds if percentage >= threshold),
                            default=None)
                if level is not None:
                    warnings.append(dict(provider=name, limit=field_name, threshold=level, used=used, maximum=limit,
                                         message=f"{name} has used {used:g} of {limit:g} for {field_name}"))
            rows.append(dict(provider=name, **data, limits=limits, remaining=remaining,
                             reported_quota=quotas.get(name)))
        endpoint_rows = [dict(provider=key[0], endpoint=key[1], **data) for key, data in sorted(endpoints.items())]
        for group in (periods, *rows, *endpoint_rows):
            for period in ("today", "month"):
                data = group[period]
                if not data["actual_credit_observations"]:
                    data["actual_credits"] = None
                cache_total = data["cache_hits"] + data["cache_misses"]
                data["cache_hit_rate"] = data["cache_hits"] / cache_total if cache_total else None
        return dict(**periods, providers=rows, endpoints=endpoint_rows, warnings=warnings,
                    recent=[dict(row) for row in recent])
