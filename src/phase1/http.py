"""Rate-limited collection with conditional retrieval, quotas and shared responses."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
import logging
from math import isfinite
from pathlib import Path
from threading import RLock
from time import monotonic, sleep
from urllib.parse import urlsplit

import requests

from src.phase1.storage import atomic_bytes, utc_now
from src.phase2.usage import BudgetExceeded, PRIORITIES, endpoint_url

LOG = logging.getLogger(__name__)
RETRYABLE = {408, 429, 500, 502, 503, 504}
MAX_RETRY_DELAY = 60
USER_AGENT = "Mozilla/5.0"


class CollectionStopped(requests.RequestException):
    """The operator requested a graceful shutdown."""


class CollectionDeadline(requests.RequestException):
    """Optional work ran out of time before starting the next request."""


class ProviderCooldown(requests.HTTPError):
    """A provider's previously requested retry window is still in effect."""


@dataclass
class Batch:
    game_count: int = 1
    priority: str = "normal"
    force: bool = False
    deadline: datetime | None = None
    reused: set = field(default_factory=set)
    responses: set = field(default_factory=set)


class Collector:
    def __init__(self, root, *, timeout=12, retries=2, interval=0.35, session=None,
                 wait=sleep, clock=monotonic, now=utc_now, stop=None, usage=None,
                 cache_ttl=None, refusal_seconds=1800):
        self.root = Path(root) / "raw"
        self.timeout = timeout
        self.retries = retries
        self.interval = interval
        self.session = requests.Session() if session is None else session
        self.wait, self.clock, self.now = wait, clock, now
        self.stop = (lambda: False) if stop is None else stop
        self.usage = usage
        self.cache_ttl = cache_ttl if isinstance(cache_ttl, dict) else {"*": cache_ttl or 0}
        if any(not isfinite(seconds) or seconds < 0 for seconds in self.cache_ttl.values()):
            raise ValueError("Cache TTL must contain nonnegative seconds")
        if not isfinite(refusal_seconds) or refusal_seconds < 0:
            raise ValueError("Refusal cooldown must be nonnegative")
        self.refusal_seconds = refusal_seconds
        self.next_request = 0.0
        self.provider_slots = {}
        self.failures = []
        self._batch = ContextVar("provider_request_batch", default=None)
        self._lock = RLock()

    def close(self):
        self.session.close()

    @contextmanager
    def batch(self, game_count=1, priority="normal", force=False, *, deadline=None):
        """Consolidate equivalent requests made while processing one queue batch."""
        if type(game_count) is not int or game_count < 1 or priority not in PRIORITIES:
            raise ValueError("Invalid batch size or request priority")
        token = self._batch.set(Batch(game_count, priority, force, deadline))
        try:
            yield self
        finally:
            self._batch.reset(token)

    def _check_shutdown(self):
        if self.stop():
            raise CollectionStopped("Collection stopped during shutdown")

    def _seconds_before(self, deadline):
        if deadline is None:
            return float("inf")
        remaining = (deadline - self.now()).total_seconds()
        if remaining <= 0:
            raise CollectionDeadline("Optional collection deadline reached")
        return remaining

    def _pause(self, seconds, deadline=None):
        self._check_shutdown()
        if seconds >= self._seconds_before(deadline):
            raise CollectionDeadline("Retry or rate-limit wait would reach the optional collection deadline")
        self.wait(seconds)
        self._check_shutdown()

    def _delay(self, response, attempt):
        delay = 2 ** attempt
        retry_after = response.headers.get("Retry-After") if response is not None else None
        if retry_after:
            try:
                provider_delay = float(retry_after)
            except ValueError:
                try:
                    expires = parsedate_to_datetime(retry_after)
                    if expires.tzinfo is None:
                        expires = expires.replace(tzinfo=timezone.utc)
                    provider_delay = (expires - self.now()).total_seconds()
                except (TypeError, ValueError, OverflowError):
                    provider_delay = 0
            if isfinite(provider_delay):
                delay = max(delay, provider_delay)
        return delay

    def _hold(self, kind, key, delay, status):
        expiry = self.now().timestamp() + delay
        data = json.dumps({"expires_unix": expiry, "status": status}, allow_nan=False).encode()
        atomic_bytes(self._hold_path(kind, key), data)

    def _hold_path(self, kind, key):
        return self.root / kind / f"{sha256(key.encode()).hexdigest()}.json"

    def _check_hold(self, kind, key, url, priority):
        path = self._hold_path(kind, key)
        if not path.is_file():
            return
        hold = json.loads(path.read_text(encoding="utf-8"))
        remaining = hold["expires_unix"] - self.now().timestamp()
        if remaining > 0:
            reason = "access refusal" if kind == "refusals" else "cooldown"
            message = f"{key} {reason} in effect for {remaining:.0f} more seconds"
            self.failures.append({"source": endpoint_url(url), "message": message})
            self._record(url, "cooldown", priority)
            response = requests.Response()
            response.status_code = hold.get("status", 429)
            response.url = endpoint_url(url)
            raise ProviderCooldown(message, response=response)
        path.unlink(missing_ok=True)

    def _record(self, url, kind, priority, count=1):
        if self.usage is not None:
            self.usage.record(url, kind, priority=priority, count=count)

    def _ttl(self, url, hostname):
        endpoint = endpoint_url(url)
        prefixes = [key for key in self.cache_ttl if "://" in key and endpoint.startswith(key)]
        if prefixes:
            return self.cache_ttl[max(prefixes, key=len)]
        provider = self.usage.provider(url) if self.usage is not None else hostname
        return self.cache_ttl.get(hostname, self.cache_ttl.get(provider, self.cache_ttl.get("*", 0)))

    @staticmethod
    def _cache_key(url, headers):
        variants = sorted((key.lower(), value) for key, value in headers.items()
                          if key.lower() not in {"if-none-match", "if-modified-since"}
                          and (key.lower() != "user-agent" or value != USER_AGENT))
        identity = url if not variants else json.dumps((url, variants), separators=(",", ":"))
        return sha256(identity.encode()).hexdigest()

    @staticmethod
    def _cached_response(meta, body):
        response = requests.Response()
        response.status_code = 200
        response.url = meta["response_url"]
        response._content = body.read_bytes()
        response.headers.update(meta.get("response_headers", {}))
        if meta.get("last_modified"):
            response.headers.setdefault("Last-Modified", meta["last_modified"])
        response.encoding = requests.utils.get_encoding_from_headers(response.headers)
        response.collected_at = meta["retrieved_at"]
        response.served_from_cache = True
        return response

    @classmethod
    def read_cached(cls, root, url):
        """Read a stored response without contacting a provider or updating the cache."""
        raw = Path(root) / "raw"
        cache_key = cls._cache_key(url, {})
        try:
            meta = json.loads((raw / "index" / f"{cache_key}.json").read_text(encoding="utf-8"))
            digest = meta["sha256"]
            if (meta["source"] != endpoint_url(url) or not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                return None
            response = cls._cached_response(meta, raw / "objects" / digest)
            return response if sha256(response.content).hexdigest() == digest else None
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def get(self, url, headers=None, *, force=False, shared=None, estimated_credits=None, deadline=None,
            follow_redirects=True):
        """Use the managed cache and request budget to retrieve a response."""
        with self._lock:
            return self._get(url, headers, force=force, shared=shared, estimated_credits=estimated_credits,
                             deadline=deadline, follow_redirects=follow_redirects)

    def _get(self, url, headers, *, force, shared, estimated_credits, deadline, follow_redirects):
        self._check_shutdown()
        batch = self._batch.get() or Batch()
        if batch.deadline is not None:
            deadline = min(deadline, batch.deadline) if deadline is not None else batch.deadline
        self._seconds_before(deadline)
        hostname = urlsplit(url).hostname
        if not hostname:
            raise ValueError("HTTP source must include a hostname")
        public_url = endpoint_url(url)
        headers = {"User-Agent": USER_AGENT} | (headers or {})
        priority = batch.priority
        cache_key = self._cache_key(url, headers)
        index_path = self.root / "index" / f"{cache_key}.json"
        cached = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {}
        body = self.root / "objects" / cached.get("sha256", "_missing")
        if cached and body.is_file():
            duplicate = cache_key in batch.responses
            age = (self.now() - datetime.fromisoformat(cached["retrieved_at"])).total_seconds()
            fresh = (not force and not batch.force and not cached.get("must_revalidate")
                     and 0 <= age < self._ttl(url, hostname))
            if duplicate or fresh:
                self._record(url, "cache_hit", priority)
                if duplicate:
                    self._record(url, "duplicate", priority)
                batch.responses.add(cache_key)
                self._batch_saved(url, cache_key, batch, shared)
                return self._cached_response(cached, body)
            for request_header, response_header in [("If-None-Match", "etag"), ("If-Modified-Since", "last_modified")]:
                if cached.get(response_header):
                    headers.setdefault(request_header, cached[response_header])
        self._record(url, "cache_miss", priority)
        self._check_hold("cooldowns", hostname, url, priority)
        self._check_hold("refusals", self._refusal_key(url), url, priority)
        native_session = isinstance(self.session, requests.Session)
        for attempt in range(self.retries + 1):
            requested, prepared, redirects = url, None, 0
            while True:
                event = self._reserve_transport(requested, priority, attempt,
                                                estimated_credits if requested == url else None, deadline)
                response = None
                try:
                    timeout_step = min(self.timeout, self._seconds_before(deadline) / 2)
                    timeout = (timeout_step, timeout_step)
                    if prepared is not None:
                        response = self.session.send(prepared, allow_redirects=False, timeout=timeout)
                    elif native_session:
                        response = self.session.get(requested, headers=headers, allow_redirects=False, timeout=timeout)
                    else:
                        response = self.session.get(requested, headers=headers, timeout=timeout)
                    response.raise_for_status()
                except requests.RequestException as error:
                    self._finish(event, requested, response, error)
                    if isinstance(error, CollectionDeadline):
                        raise
                    host = urlsplit(requested).hostname
                    if not self._retry(requested, host, self._refusal_key(requested), response, error, attempt, deadline):
                        status = response.status_code if response is not None else None
                        message = self._error_message(endpoint_url(requested), error, status)
                        self.failures.append({"source": endpoint_url(requested), "message": message})
                        if response is not None:
                            response.url = endpoint_url(response.url or requested)
                        raise type(error)(message, response=response) from None
                    break
                if native_session and response.next is not None and follow_redirects:
                    # Requests prepares redirects and applies its normal cross-origin auth rules.
                    # Account for each hop and enforce the target provider's limits before sending.
                    next_url = response.next.url
                    redirects += 1
                    if redirects > self.session.max_redirects or urlsplit(next_url).scheme not in {"http", "https"}:
                        self._finish(event, requested, response, "unsafe or excessive redirects")
                        raise requests.TooManyRedirects(f"Redirect limit or protocol violation for {public_url}")
                    self._finish(event, requested, response, redirected=True)
                    requested, prepared = next_url, response.next
                    self._check_hold("cooldowns", urlsplit(requested).hostname, requested, priority)
                    self._check_hold("refusals", self._refusal_key(requested), requested, priority)
                    continue
                reusable = response.status_code == 304 and body.is_file()
                self._finish(event, requested, response,
                             error=None if reusable or response.status_code == 200 else "invalid response")
                if reusable or response.status_code == 200:
                    saved = self._archive(response, public_url, cache_key, index_path, cached, body, reusable)
                    if saved:
                        batch.responses.add(cache_key)
                    self._batch_saved(url, cache_key, batch, shared)
                    return response
                message = f"Unexpected HTTP {response.status_code} for {public_url}"
                self.failures.append({"source": public_url, "message": message})
                raise ValueError(message)
        raise AssertionError("Request retry loop exited unexpectedly")

    @staticmethod
    def _refusal_key(url):
        hostname = urlsplit(url).hostname
        return hostname if hostname == "cdn.nba.com" else endpoint_url(url)

    def _reserve_transport(self, url, priority, attempt, estimated_credits, deadline):
        provider = self.usage.provider(url) if self.usage is not None else urlsplit(url).hostname
        min_interval = self.usage.policy(url).min_interval if self.usage is not None else 0
        remaining = max(self.next_request, self.provider_slots.get(provider, 0)) - self.clock()
        if remaining > 0:
            self._pause(remaining, deadline)
        self._check_shutdown()
        self._seconds_before(deadline)
        try:
            cost = {"estimated_credits": estimated_credits} if estimated_credits is not None else {}
            event = self.usage.reserve(url, priority=priority, retried=bool(attempt), **cost) if self.usage else None
        except BudgetExceeded as error:
            self.failures.append({"source": endpoint_url(url), "message": str(error)})
            raise
        self.next_request = self.clock() + self.interval
        self.provider_slots[provider] = self.clock() + min_interval
        return event

    def _finish(self, event, url, response, error=None, *, redirected=False):
        if event is not None:
            self.usage.finish(event, url, response, error=error, redirected=redirected)

    def _batch_saved(self, url, cache_key, batch, shared):
        if self.usage is None or batch.game_count < 2 or cache_key in batch.reused:
            return
        if shared is True or (shared is None and self.usage.shared_endpoint(url)):
            self._record(url, "batched", batch.priority, batch.game_count - 1)
            batch.reused.add(cache_key)

    @staticmethod
    def _error_message(endpoint, error, status):
        return f"HTTP {status} for {endpoint}" if status else f"{type(error).__name__} for {endpoint}"

    def _retry(self, url, hostname, refusal_key, response, error, attempt, deadline):
        status = response.status_code if response is not None else None
        delay = self._delay(response, attempt)
        if status in {401, 403} and self.refusal_seconds:
            self._hold("refusals", refusal_key, self.refusal_seconds, status)
        elif status == 429 or status == 503 and response.headers.get("Retry-After"):
            self._hold("cooldowns", hostname, delay, status)
            destination = urlsplit(response.url or url).hostname
            if destination and destination != hostname:
                self._hold("cooldowns", destination, delay, status)
        transient = isinstance(error, (requests.Timeout, requests.ConnectionError)) or status in RETRYABLE
        if not transient or attempt == self.retries or delay > MAX_RETRY_DELAY:
            return False
        if delay >= self._seconds_before(deadline):
            raise CollectionDeadline("Retry would reach the optional collection deadline")
        endpoint = endpoint_url(url)
        LOG.warning("Retrying %s in %.1f seconds after %s", endpoint, delay, self._error_message(endpoint, error, status))
        self._pause(delay, deadline)
        return True

    def _archive(self, response, public_url, cache_key, index_path, cached, body, reusable):
        retrieved = self.now().astimezone(timezone.utc).isoformat()
        response.collected_at = retrieved
        response.served_from_cache = False
        response.url = endpoint_url(response.url or public_url)
        directives = {item.partition("=")[0].strip().lower() for item in response.headers.get("Cache-Control", "").split(",")}
        if reusable:
            response._content = body.read_bytes()
            response.status_code = 200
            response.url = cached["response_url"]
            for name, value in cached.get("response_headers", {}).items():
                response.headers.setdefault(name, value)
            if cached.get("last_modified"):
                response.headers.setdefault("Last-Modified", cached["last_modified"])
            response.encoding = requests.utils.get_encoding_from_headers(response.headers)
            meta = cached | {"retrieved_at": retrieved, "http_status": 304}
        else:
            digest = sha256(response.content).hexdigest()
            meta = dict(source=public_url, response_url=response.url, retrieved_at=retrieved,
                        sha256=digest, etag=response.headers.get("ETag"),
                        last_modified=response.headers.get("Last-Modified"), http_status=200,
                        must_revalidate="no-cache" in directives,
                        response_headers={key: response.headers[key] for key in ("Content-Type",) if key in response.headers})
        if "no-store" in directives:
            index_path.unlink(missing_ok=True)
            return False
        destination = self.root / "objects" / meta["sha256"]
        if not destination.exists():
            atomic_bytes(destination, response.content)
        encoded = json.dumps(meta, ensure_ascii=False).encode("utf-8")
        snapshot_key = sha256(f"{cache_key}|{retrieved}|{meta['sha256']}".encode()).hexdigest()
        atomic_bytes(self.root / "retrievals" / f"{snapshot_key}.json", encoded)
        atomic_bytes(index_path, encoded)
        return True
