"""Durable local training slots and a non-blocking worker supervisor."""
from datetime import timedelta
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

from src.phase1.storage import JobBusy, atomic_bytes, job_lock, timestamp, utc_now

LOG = logging.getLogger(__name__)
SLOTS = re.compile(r"(?:\d{4}-\d{2}-\d{2}|manual-[0-9a-f]+)-(nightly|weekly|monthly)")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_json(path, value):
    atomic_bytes(path, json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False).encode())


def phase3_root(root, environment):
    return Path(root) / ("phase3-simulation" if environment == "simulation" else "phase3")


def training_slot(now, zone, settings):
    local = timestamp(now).tz_convert(zone)
    if local.hour < settings.nightly_hour:
        return None
    cadence = ("monthly" if local.day == settings.monthly_day else "weekly" if local.day_of_week == settings.weekly_day
               else "nightly")
    return f"{local.date()}-{cadence}"


def next_training(now, zone, settings):
    local = timestamp(now).tz_convert(zone)
    day = local.tz_localize(None).normalize()
    if local.hour >= settings.nightly_hour:
        day += timedelta(days=1)
    return (day + timedelta(hours=settings.nightly_hour)).tz_localize(
        zone, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC").isoformat()


class TrainingJournal:
    def __init__(self, root, *, now=utc_now):
        self.root = Path(root)
        self.lock_root = self.root / "training-lock"
        self.now = now

    def path(self, slot):
        if not SLOTS.fullmatch(slot):
            raise ValueError(f"Invalid training slot {slot!r}")
        return self.root / "runs" / f"{slot}.json"

    def get(self, slot):
        return read_json(self.path(slot))

    def record(self, slot, status, **values):
        previous = self.get(slot)
        event = {"status": status, "at": timestamp(self.now()).isoformat()} | values
        document = previous | {"slot": slot, "cadence": slot.split("-")[-1], "status": status,
                               "updated_at": event["at"], "events": [*previous.get("events", []), event]} | values
        write_json(self.path(slot), document)
        return document

    def history(self, limit=30):
        if not (self.root / "runs").is_dir():
            return []
        recent = sorted((self.root / "runs").glob("*.json"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
        return [read_json(path) for path in (recent[:limit] if limit is not None else recent)]

    def last_trained(self):
        return next((run for run in self.history(limit=None) if run.get("status") == "completed" and
                     run.get("candidates")), {})


class LearningSupervisor:
    """Start local training only when due. Prediction jobs stay in the existing main service."""

    def __init__(self, service_settings, settings, *, service_config="phase1.toml", clock=utc_now,
                 spawn=subprocess.Popen, wall=monotonic):
        self.service_settings, self.settings = service_settings, settings
        self.path = phase3_root(service_settings.phase1.root, service_settings.environment)
        self.journal = TrainingJournal(self.path, now=clock)
        self.service_config = Path(service_config).resolve()
        self.clock, self.spawn, self.wall = clock, spawn, wall
        self.child = None
        self.known_finished = set()
        self.log_path = self.path / "training.log"

    def _poll(self):
        if self.child is None:
            return False
        child, slot, started = self.child
        job = self.journal.get(slot)
        expired = self.wall() - started > self.settings.seconds(slot.split("-")[-1])
        if child.poll() is None:
            if expired:
                try:
                    child.terminate()
                except ProcessLookupError:
                    pass
            return True
        if job.get("status") not in {"completed", "skipped", "failed"}:
            self.journal.record(slot, "failed", reason="training time limit exceeded" if expired else
                                f"worker exited with status {child.returncode}")
        self.known_finished.add(slot)
        self.child = None
        return False

    def poll(self, pending=()):
        if not self.settings.enabled or self._poll():
            return
        now = timestamp(self.clock())
        zone = self.service_settings.phase1.timezone
        slot = training_slot(now, zone, self.settings)
        if not slot or slot in self.known_finished:
            return
        existing = self.journal.get(slot)
        if existing.get("status") in {"completed", "skipped", "failed"}:
            self.known_finished.add(slot)
            return
        cutoff = now + timedelta(minutes=self.settings.min_minutes_to_pregame)
        if any(job.get("stage") != "postgame" and now - timedelta(seconds=30) <= timestamp(job["due_at"]) <= cutoff
               for job in pending):
            if existing.get("status") != "deferred":
                self.journal.record(slot, "deferred", reason="upcoming pregame workload")
            return
        # A previous service may have left a healthy worker. Wait for its lock or durable result.
        try:
            with job_lock(self.journal.lock_root):
                if existing.get("status") == "running":
                    self.journal.record(slot, "interrupted", reason="previous worker expired without a completion record")
                if existing.get("status") == "queued" and now - timestamp(existing["updated_at"]) < timedelta(seconds=30):
                    return
                self.journal.record(slot, "queued", reason=None)
        except JobBusy:
            return
        command = [sys.executable, "-m", "src.phase3", "--config", str(self.service_config),
                   "--root", str(self.service_settings.phase1.root.resolve()), "worker", slot]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        environment = os.environ | {key: str(self.settings.threads) for key in
                                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
        try:
            with self.log_path.open("ab") as handle:
                process = self.spawn(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, env=environment)
        except OSError as error:
            self.journal.record(slot, "failed", reason=str(error))
            self.known_finished.add(slot)
        else:
            self.child = process, slot, self.wall()
            LOG.info("Started local training worker for %s", slot)

    def close(self):
        if self.child is None:
            return
        child, slot, _ = self.child
        if child.poll() is None:
            try:
                child.terminate()
                child.wait(timeout=5)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
            if self.journal.get(slot).get("status") in {"queued", "running"}:
                self.journal.record(slot, "interrupted", reason="service stopped")
        self.child = None

    def status(self):
        return {"enabled": self.settings.enabled, "last_run": next(iter(self.journal.history(1)), None),
                "next_scheduled": next_training(self.clock(), self.service_settings.phase1.timezone, self.settings)}
