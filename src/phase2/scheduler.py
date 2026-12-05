"""Game-relative scheduling and restart-safe job checkpoints."""
from contextlib import closing
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import sqlite3

from src.phase1.storage import timestamp
from src.phase2.config import PREGAME

PREGAME_COLLECTION = {
    "initial": ("rosters", "injuries"),
    "two_hours": ("injuries",),
    "one_hour": ("injuries",),
    "lineups": ("injuries", "lineups"),
    "last_external": ("schedule", "injuries", "lineups"),
}
LIVE_GAME_STATUSES = {"scheduled", "in_progress", "final"}
RECONCILE_EPOCH = date(1970, 1, 5)  # Monday slots for a seven-day interval.


@dataclass(frozen=True)
class Job:
    game_id: str
    schedule_key: str
    stage: str
    due_at: str

    @property
    def key(self):
        return self.game_id, self.schedule_key, self.stage


class Journal:
    """Store coordinator checkpoints separately from immutable forecast evidence."""

    def __init__(self, root):
        self.path = Path(root) / "scheduler.sqlite3"

    def _connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (
                game_id TEXT NOT NULL, schedule_key TEXT NOT NULL, stage TEXT NOT NULL,
                due_at TEXT NOT NULL, attempted_at TEXT NOT NULL, result TEXT NOT NULL,
                attempts INTEGER NOT NULL, next_at TEXT, message TEXT,
                PRIMARY KEY (game_id, schedule_key, stage)
            );
            CREATE INDEX IF NOT EXISTS jobs_attempted ON jobs(attempted_at);
        """)
        return connection

    def anchor(self, now, zone):
        proposed = timestamp(now).tz_convert(zone).normalize().tz_convert("UTC").isoformat()
        with closing(self._connection()) as connection, connection:
            connection.execute("INSERT OR IGNORE INTO metadata VALUES ('first_day', ?)", (proposed,))
            return timestamp(connection.execute("SELECT value FROM metadata WHERE key='first_day'").fetchone()[0])

    def checkpoint(self, job, now, result, *, next_at=None, message=None):
        with closing(self._connection()) as connection, connection:
            connection.execute("""
                INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                ON CONFLICT (game_id, schedule_key, stage) DO UPDATE SET
                    attempted_at=excluded.attempted_at, result=excluded.result,
                    attempts=jobs.attempts + 1, next_at=excluded.next_at, message=excluded.message
            """, (*job.key, job.due_at, timestamp(now).isoformat(), result,
                  timestamp(next_at).isoformat() if next_at is not None else None, message))

    def records(self, since=None):
        if not self.path.exists():
            return {}
        with closing(sqlite3.connect(self.path, timeout=10)) as connection:
            connection.row_factory = sqlite3.Row
            query = ("SELECT * FROM jobs WHERE attempted_at>=?", (timestamp(since).isoformat(),)) if since else (
                "SELECT * FROM jobs", ())
            return {(row["game_id"], row["schedule_key"], row["stage"]): dict(row)
                    for row in connection.execute(*query)}


def tipoff(game):
    # An actual earlier start supersedes the pregame clock immediately.
    if game.get("actual_tipoff_at"):
        return min(timestamp(game["tipoff_at"]), timestamp(game["actual_tipoff_at"]))
    return timestamp(game["tipoff_at"])


def pregame_jobs(game, settings):
    tip = tipoff(game)
    key = timestamp(game["tipoff_at"]).isoformat()
    return [Job(game["game_id"], key, stage, (tip - timedelta(minutes=settings.windows[stage])).isoformat())
            for stage in PREGAME if stage in settings.windows]


def collection_jobs(stage, mode):
    """Economy and Balanced use morning schedule and roster work independently of injuries."""
    jobs = PREGAME_COLLECTION[stage]
    return jobs if mode == "detailed" else tuple(name for name in jobs if name not in {"schedule", "rosters"})


def final_deadline(job, settings):
    return timestamp(job.due_at) + timedelta(seconds=settings.final_grace_seconds)


def select_jobs(games, checkpoints, collected, now, settings):
    """Choose one pregame window or one typed postgame check per matchup."""
    now = timestamp(now)
    pregame, expired, postgame, pending = [], [], [], []
    latest_attempt = {}
    for (game_id, schedule_key, stage), record in checkpoints.items():
        if stage in PREGAME:
            key = game_id, schedule_key
            due_at = record["due_at"]
            latest_attempt[key] = max(due_at, latest_attempt.get(key, due_at))
    for game in games:
        if not game.get("tipoff_at") or game["status"] not in LIVE_GAME_STATUSES:
            continue
        tip = tipoff(game)
        if game["status"] == "scheduled" and now < tip:
            windows = pregame_jobs(game, settings)
            final = windows[-1]
            due = [job for job in windows if timestamp(job.due_at) <= now]
            pending.extend(job for job in windows if job.key not in checkpoints and timestamp(job.due_at) > now)
            if due:
                job = due[-1]
                earlier = latest_attempt.get((job.game_id, job.schedule_key))
                newer_done = job.stage != "final" and earlier and timestamp(earlier) > timestamp(job.due_at)
                if job.key not in checkpoints and not newer_done:
                    if job == final and now >= final_deadline(job, settings):
                        expired.append(job)
                    else:
                        pregame.append(job)
        if game["game_id"] in collected:
            continue
        schedule_key = timestamp(game["tipoff_at"]).isoformat()
        start_at = game["tipoff_at"] if settings.api_mode == "economy" else game.get("actual_tipoff_at") or game["tipoff_at"]
        start = timestamp(start_at) + timedelta(minutes=settings.final_check_minutes)
        job = Job(game["game_id"], schedule_key, "postgame", start.isoformat())
        record = checkpoints.get(job.key)
        if record and (record["result"] == "done" or record["attempts"] >= settings.final_max_attempts):
            continue
        due_at = timestamp(record["next_at"]) if record and record["next_at"] else start
        due_job = Job(job.game_id, job.schedule_key, job.stage, due_at.isoformat())
        if due_at <= now:
            postgame.append(due_job)
        else:
            pending.append(due_job)
    sort_key = lambda job: (job.due_at, job.game_id)
    return tuple(sorted(pregame, key=sort_key)), tuple(expired), tuple(sorted(postgame, key=sort_key)), tuple(sorted(pending, key=sort_key))


def daily_job(now, zone, hour, stage, *, initialize=False, every_days=1, upcoming=False):
    local = timestamp(now).tz_convert(zone)
    elapsed = (local.date() - RECONCILE_EPOCH).days % every_days
    scheduled = local.normalize().tz_localize(None) + timedelta(hours=hour, days=-elapsed)
    if upcoming and local.tz_localize(None) >= scheduled:
        scheduled += timedelta(days=every_days)
    due = scheduled.tz_localize(zone, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC")
    if upcoming or initialize or timestamp(now) >= due:
        return Job("", scheduled.date().isoformat(), stage, due.isoformat())
    return None
