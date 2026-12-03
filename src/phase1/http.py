"""Rate-limited HTTP collection with conditional requests and raw provenance."""
from datetime import timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
import logging
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit

import requests

from src.phase1.storage import atomic_bytes, utc_now

LOG = logging.getLogger(__name__)
RETRYABLE = {408, 429, 500, 502, 503, 504}
MAX_RETRY_DELAY = 60


class CollectionStopped(requests.RequestException):
    """The operator requested a graceful shutdown."""


class ProviderCooldown(requests.HTTPError):
    """A provider's previously requested retry window is still in effect."""


class Collector:
    def __init__(self, root, *, timeout=12, retries=2, interval=0.35, session=None,
                 wait=sleep, clock=monotonic, now=utc_now, stop=None):
        self.root = Path(root) / "raw"
        self.timeout = timeout
        self.retries = retries
        self.interval = interval
        self.session = requests.Session() if session is None else session
        self.wait, self.clock, self.now = wait, clock, now
        self.stop = (lambda: False) if stop is None else stop
        self.next_request = 0.0
        self.failures = []

    def close(self):
        self.session.close()

    def _check_shutdown(self):
        if self.stop():
            raise CollectionStopped("Collection stopped during shutdown")

    def _pause(self, seconds):
        self._check_shutdown()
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

    def _cooldown_path(self, hostname):
        return self.root / "cooldowns" / f"{sha256(hostname.encode()).hexdigest()}.json"

    def _defer(self, hostname, delay):
        path = self._cooldown_path(hostname)
        expiry = self.now().timestamp() + delay
        data = json.dumps({"hostname": hostname, "expires_unix": expiry}, allow_nan=False).encode()
        atomic_bytes(path, data)

    def _check_cooldown(self, hostname, url):
        path = self._cooldown_path(hostname)
        if not path.is_file():
            return
        with path.open(encoding="utf-8") as handle:
            expiry = json.load(handle)["expires_unix"]
        remaining = expiry - self.now().timestamp()
        if remaining > 0:
            message = f"{hostname} cooldown in effect for {remaining:.0f} more seconds"
            self.failures.append({"source": url, "message": message})
            raise ProviderCooldown(message)
        path.unlink(missing_ok=True)

    def get(self, url, headers=None):
        """Fetch and archive a public response, reusing validated bytes for a 304."""
        self._check_shutdown()
        hostname = urlsplit(url).hostname
        if not hostname:
            raise ValueError(f"HTTP source must include a hostname: {url!r}")
        self._check_cooldown(hostname, url)
        headers = {"User-Agent": "Mozilla/5.0"} | (headers or {})
        cache_key = sha256(url.encode()).hexdigest()
        index_path = self.root / "index" / f"{cache_key}.json"
        cached = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
        body = self.root / "objects" / cached.get("sha256", "_missing")
        if cached and body.is_file():
            for request_header, response_header in [("If-None-Match", "etag"), ("If-Modified-Since", "last_modified")]:
                if cached.get(response_header):
                    headers.setdefault(request_header, cached[response_header])
        for attempt in range(self.retries + 1):
            remaining = self.next_request - self.clock()
            if remaining > 0:
                self._pause(remaining)
            self._check_shutdown()
            self.next_request = self.clock() + self.interval
            response = None
            try:
                response = self.session.get(url, headers=headers, timeout=(self.timeout, self.timeout))
                response.raise_for_status()
            except requests.RequestException as error:
                transient = isinstance(error, (requests.Timeout, requests.ConnectionError)) or (
                    response is not None and response.status_code in RETRYABLE)
                delay = self._delay(response, attempt)
                retry_after = response.headers.get("Retry-After") if response is not None else None
                throttled = response is not None and (response.status_code == 429
                                                       or response.status_code == 503 and retry_after)
                if throttled:
                    self._defer(hostname, delay)
                    destination = urlsplit(response.url or url).hostname
                    if destination and destination != hostname:
                        self._defer(destination, delay)
                # Persist long provider cooldowns without holding the update lock.
                if not transient or attempt == self.retries or delay > MAX_RETRY_DELAY:
                    self.failures.append({"source": url, "message": str(error)})
                    raise
                LOG.warning("Retrying %s in %.1f seconds after %s", url, delay, error)
                self._pause(delay)
                continue
            retrieved = self.now().isoformat()
            if response.status_code == 304 and body.is_file():
                response._content = body.read_bytes()
                response.status_code = 200
                response.url = cached["response_url"]
                if cached.get("last_modified"):
                    response.headers.setdefault("Last-Modified", cached["last_modified"])
                meta = cached | {"retrieved_at": retrieved, "http_status": 304}
            elif response.status_code == 200:
                digest = sha256(response.content).hexdigest()
                destination = self.root / "objects" / digest
                if not destination.exists():
                    atomic_bytes(destination, response.content)
                meta = dict(source=url, response_url=response.url or url, retrieved_at=retrieved,
                            sha256=digest, etag=response.headers.get("ETag"),
                            last_modified=response.headers.get("Last-Modified"), http_status=200)
            else:
                self.failures.append({"source": url, "message": f"Unexpected HTTP {response.status_code}"})
                raise ValueError(f"Unexpected HTTP {response.status_code} for {url}")
            encoded = json.dumps(meta, ensure_ascii=False).encode("utf-8")
            snapshot_key = sha256(f"{url}|{retrieved}|{meta['sha256']}".encode()).hexdigest()
            atomic_bytes(self.root / "retrievals" / f"{snapshot_key}.json", encoded)
            atomic_bytes(index_path, encoded)
            return response
