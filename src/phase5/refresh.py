"""One bounded manual refresh request, serviced by the existing collection worker."""

from datetime import timedelta
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from src.phase1.storage import atomic_bytes, job_lock, timestamp, utc_now


ALLOWED_JOBS = frozenset({"schedule", "rosters", "injuries"})
COOLDOWN = timedelta(minutes=30)
ACTIVE_AGE = timedelta(minutes=3)


def _path(root, environment):
    return Path(root) / "phase5" / environment / "refresh" / "latest.json"


def read_request(root, environment):
    try:
        return json.loads(_path(root, environment).read_bytes())
    except FileNotFoundError:
        return {}


def _write(root, environment, request):
    atomic_bytes(_path(root, environment), json.dumps(request, allow_nan=False).encode())


def _worker_available(root, at):
    try:
        status = json.loads((Path(root) / "service.json").read_bytes())
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    beat = status.get("heartbeat_at", status.get("started_at"))
    return (status.get("status") == "running" and bool(beat)
            and timedelta(0) <= at - timestamp(beat) <= ACTIVE_AGE)


def request_refresh(root, environment, game_ids, kinds, *, now=None, require_worker=True):
    """Queue only essential known jobs. Reuse an active request across analysis runs."""
    at = timestamp(now if now is not None else utc_now())
    games, kinds = sorted(set(game_ids)), sorted(set(kinds))
    if not kinds or not games:
        return {"status": "fresh", "external_requests": 0}
    if set(kinds) - ALLOWED_JOBS or len(games) > 30 or any(not isinstance(gid, str) or len(gid) != 10 or
                                                          not gid.isascii() or not gid.isdecimal() for gid in games):
        raise ValueError("Only bounded essential collection for known NBA IDs is supported")
    if require_worker and not _worker_available(root, at):
        return {"status": "worker_unavailable", "external_requests": 0}
    with job_lock(_path(root, environment).parent):
        previous = read_request(root, environment)
        if previous and timestamp(previous["requested_at"]) <= at < timestamp(previous["requested_at"]) + COOLDOWN:
            if previous["status"] in {"queued", "collecting"} and at < timestamp(previous["expires_at"]):
                return previous | {"shared": True}
            return {"status": "cooldown", "external_requests": 0}
        row = {"id": uuid4().hex, "status": "queued", "requested_at": at.isoformat(),
               "expires_at": (at + ACTIVE_AGE).isoformat(), "kinds": kinds, "game_ids": games}
        _write(root, environment, row)
        return row


def claim_refresh(root, environment, games, now, *, next_final=None):
    """Claim only when existing final-window protection leaves spare headroom."""
    at = timestamp(now)
    row = read_request(root, environment)
    if not row or row["status"] != "queued" or timestamp(row["requested_at"]) > at:
        return None
    if timestamp(row["expires_at"]) <= at:
        return None
    if next_final is not None and timestamp(next_final) - at <= timedelta(minutes=3):
        return None
    scope = {gid for gid in row["game_ids"] if gid in games and games[gid]["status"] == "scheduled"
             and games[gid].get("tipoff_at") and at < timestamp(games[gid]["tipoff_at"])}
    kinds = ALLOWED_JOBS.intersection(row["kinds"])
    with job_lock(_path(root, environment).parent):
        if read_request(root, environment) != row:
            return None
        updated = row | {"status": "collecting" if scope and kinds else "no_upcoming_games", "started_at": at.isoformat(),
                         "game_ids": sorted(scope), "kinds": sorted(kinds)}
        _write(root, environment, updated)
    return updated if scope and kinds else None


def finish_refresh(root, environment, row, results, *, transports=None, now=None):
    at = timestamp(now if now is not None else utc_now())
    with job_lock(_path(root, environment).parent):
        latest = read_request(root, environment)
        if latest.get("id") != row["id"] or latest.get("status") != "collecting":
            return
        observed = {job: results.get(job, "unavailable") for job in row["kinds"]}
        _write(root, environment, latest | {"status": "completed", "finished_at": at.isoformat(),
                                           "collection": observed, "shared_collection_transports": transports})


def transport_count(root):
    path = Path(root) / "api-usage.sqlite3"
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
        return db.execute("SELECT COUNT(*) FROM usage WHERE kind='request'").fetchone()[0]
