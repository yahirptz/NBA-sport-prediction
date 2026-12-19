"""Durable per-environment lifecycle for manually requested research sessions."""

from contextlib import closing, contextmanager
from datetime import timedelta
import json
import logging
from pathlib import Path
import sqlite3
from uuid import uuid4

from src.phase1.storage import JobBusy, job_lock, timestamp, utc_now
from src.phase2.ledger import _json

ACTIVE = ("queued", "running")
TERMINAL = ("completed", "partial", "cancelled", "failed", "interrupted")
QUEUED_TIMEOUT = timedelta(minutes=2)
LOG = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    status TEXT NOT NULL, request TEXT NOT NULL, cancel_requested INTEGER NOT NULL DEFAULT 0,
    report TEXT, publication TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_live_run ON analyses ((1))
    WHERE status IN ('queued', 'running');
CREATE TABLE IF NOT EXISTS analysis_events (
    sequence INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES analyses(id),
    observed_at TEXT NOT NULL, event TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_run ON analysis_events(run_id, sequence);
CREATE TABLE IF NOT EXISTS research_grades (
    sequence INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES analyses(id),
    revision TEXT NOT NULL, evaluated_at TEXT NOT NULL, payload TEXT NOT NULL,
    UNIQUE(run_id, revision)
);
"""


def _stamp(value):
    return timestamp(value).isoformat(timespec="microseconds")


def _record_memory(db, write, *args, label="Analyst memory"):
    db.execute("SAVEPOINT analyst_memory_write")
    try:
        write(db, *args)
    except (sqlite3.Error, ValueError, TypeError, KeyError, OverflowError):
        db.execute("ROLLBACK TO analyst_memory_write")
        LOG.exception("%s could not be recorded", label)
    finally:
        db.execute("RELEASE analyst_memory_write")


class AnalysisBusy(RuntimeError):
    """Another operator or dashboard session has already requested analysis."""

    def __init__(self, run_id):
        self.run_id = run_id
        super().__init__("An AI research run is already queued or running.")


class AnalysisCancelled(RuntimeError):
    """An operator cancelled a run before its worker could start."""


class AnalysisStore:
    """Own only AI records. Forecast and model databases remain untouched."""

    def __init__(self, root, environment="production", *, now=utc_now):
        if environment not in {"production", "simulation"}:
            raise ValueError("Invalid research environment")
        self.directory = Path(root) / "phase5" / environment
        self.path = self.directory / "research.sqlite3"
        self.environment = environment
        self.now = now

    def _connection(self, *, read_only=False):
        source = self.path.resolve().as_uri() + "?mode=ro" if read_only else self.path
        db = sqlite3.connect(source, timeout=8, uri=read_only)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _write(self, *, initialize=False):
        self.directory.mkdir(parents=True, exist_ok=True)
        with closing(self._connection()) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            if initialize:
                db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            yield db

    def _read(self, query, args=()):
        if not self.path.is_file():
            return []
        with closing(self._connection(read_only=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='analyses'").fetchone() is None:
                return []  # A concurrent first writer may not have initialized the schema.
            return db.execute(query, args).fetchall()

    def _at(self, now):
        return _stamp(self.now() if now is None else now)

    @staticmethod
    def _run(db, run_id):
        if not (row := db.execute("SELECT * FROM analyses WHERE id=?", (run_id,)).fetchone()):
            raise ValueError("Unknown AI research run")
        return row

    @staticmethod
    def _event(db, run_id, at, event, payload):
        db.execute("INSERT INTO analysis_events(run_id,observed_at,event,payload) VALUES (?,?,?,?)",
                   (run_id, at, event, _json(payload, canonical=True)))

    def _row(self, record):
        record = dict(record)
        return record | {"request": json.loads(record["request"]), "cancel_requested": bool(record["cancel_requested"]),
                         "environment": self.environment}

    def active(self):
        records = self._read("SELECT id,status,created_at,updated_at,request,cancel_requested FROM analyses "
                             "WHERE status IN ('queued','running') ORDER BY created_at,id LIMIT 1")
        return self._row(records[0]) if records else None

    def start(self, request, *, run_id=None, now=None):
        """Atomically reserve one run. A duplicate click cannot launch a second process."""
        if not isinstance(request, dict):
            raise TypeError("A research request must be an object")
        self.recover(now=now)
        at, identifier = self._at(now), run_id or uuid4().hex
        if not isinstance(identifier, str) or not 1 <= len(identifier) <= 96:
            raise ValueError("Invalid AI research identifier")
        with self._write(initialize=True) as db:
            current = db.execute("SELECT id FROM analyses WHERE status IN ('queued','running')").fetchone()
            if current:
                raise AnalysisBusy(current["id"])
            if db.execute("SELECT 1 FROM analyses WHERE id=?", (identifier,)).fetchone():
                raise ValueError("This AI research identifier was already used")
            db.execute("INSERT INTO analyses(id,created_at,updated_at,status,request) VALUES (?,?,?,?,?)",
                       (identifier, at, at, "queued", _json(request, canonical=True)))
            self._event(db, identifier, at, "queued", {})
            return self._row(self._run(db, identifier))

    @staticmethod
    def _terminal(db, row, at, status, report=None, publication=None):
        instant = max(at, row["updated_at"])
        report_json = _json(report, canonical=True) if report is not None else None
        publication_json = _json(publication, canonical=True) if publication is not None else None
        db.execute("UPDATE analyses SET status=?,updated_at=?,report=?,publication=? WHERE id=?",
                   (status, instant, report_json, publication_json, row["id"]))
        AnalysisStore._event(db, row["id"], instant, status, {})

    def recover(self, *, now=None):
        """Mark a dead worker or old unclaimed reservation while preserving fresh launches."""
        request = self.active()
        if not request:
            return None
        at = self._at(now)
        if request["status"] == "queued" and timestamp(at) - timestamp(request["created_at"]) < QUEUED_TIMEOUT:
            return request
        try:
            with job_lock(self.directory / "worker"), self._write() as db:
                row = self._run(db, request["id"])
                if row["status"] == "running" or (row["status"] == "queued" and
                        timestamp(at) - timestamp(row["created_at"]) >= QUEUED_TIMEOUT):
                    end = "cancelled" if row["cancel_requested"] else "interrupted"
                    self._terminal(db, row, at, end)
        except JobBusy:
            return request
        return self.active()

    @contextmanager
    def worker(self, run_id, *, now=None):
        """Hold the worker lease until the explicitly started run ends."""
        with job_lock(self.directory / "worker"):
            at = self._at(now)
            with self._write() as db:
                row = self._run(db, run_id)
                if row["status"] == "cancelled":
                    raise AnalysisCancelled("This queued AI analysis was cancelled.")
                if row["status"] != "queued" or at < row["created_at"]:
                    raise ValueError("Only an existing queued analysis may begin")
                db.execute("UPDATE analyses SET status='running',updated_at=? WHERE id=?", (at, run_id))
                self._event(db, run_id, at, "running", {})
            try:
                yield self
            finally:
                # A process killed before this block releases its OS lock. A later
                # manual visit can recover the abandoned row and existing checkpoints.
                with self._write() as db:
                    row = self._run(db, run_id)
                    if row["status"] == "running":
                        end = "cancelled" if row["cancel_requested"] else "interrupted"
                        self._terminal(db, row, self._at(now), end)

    def checkpoint(self, run_id, event, payload, *, now=None):
        if not isinstance(event, str) or not event.strip() or event in (*ACTIVE, *TERMINAL, "cancel_requested"):
            raise ValueError("Use a descriptive checkpoint event")
        at = self._at(now)
        with self._write() as db:
            row = self._run(db, run_id)
            if row["status"] != "running" or at < row["updated_at"]:
                raise ValueError("Only a running analysis may append a current checkpoint")
            self._event(db, run_id, at, event, payload)
            db.execute("UPDATE analyses SET updated_at=? WHERE id=?", (at, run_id))

    def cancel(self, run_id, *, now=None):
        """Request cancellation durably and never erase a completed report."""
        at = self._at(now)
        with self._write() as db:
            row = self._run(db, run_id)
            if row["status"] not in ACTIVE or row["cancel_requested"]:
                return False
            at = max(at, row["updated_at"])
            self._event(db, run_id, at, "cancel_requested", {})
            db.execute("UPDATE analyses SET cancel_requested=1,updated_at=? WHERE id=?", (at, run_id))
            if row["status"] == "queued":
                self._terminal(db, row, at, "cancelled")
        return True

    def cancelled(self, run_id):
        rows = self._read("SELECT cancel_requested,status FROM analyses WHERE id=?", (run_id,))
        return bool(rows and (rows[0]["cancel_requested"] or rows[0]["status"] == "cancelled"))

    def finish(self, run_id, status, report=None, *, games=(), forecasts=(), expectations=(), now=None):
        """Publish an immutable report and register a valid pregame evaluation receipt."""
        if status not in TERMINAL:
            raise ValueError("Invalid terminal research status")
        at = self._at(now)
        with self._write() as db:
            row = self._run(db, run_id)
            if row["status"] in TERMINAL:
                raise ValueError("An archived AI report cannot be changed")
            if status == "completed" and (row["status"] != "running" or at < row["updated_at"]):
                raise ValueError("A complete report must be published by its active worker")
            status = "cancelled" if row["cancel_requested"] else status
            publication = None
            if status == "completed":
                from src.phase5.settlement import publication_at

                publication = publication_at(games, forecasts, expectations, at)
                if report and any(item.get("consolidated_prediction") for item in forecasts) and json.loads(row["request"]).get("register", True):
                    from src.phase5.report import reconcile_publication

                    report = reconcile_publication(report, publication, json.loads(row["request"]))
            self._terminal(db, row, max(at, row["updated_at"]), status, report, publication)
            if report:
                from src.phase5.accountability import record_report
                from src.phase5.memory import archive_memory

                _record_memory(db, archive_memory, run_id, max(at, row["updated_at"]), report, publication)
                _record_memory(db, record_report, run_id, report, publication, label="Analyst accountability")
        return self.get(run_id)

    def history(self, *, limit=50):
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("Request between 1 and 500 archived analyses")
        return [self._row(row) for row in self._read(
            """SELECT id,status,created_at,updated_at,request,cancel_requested,
                      report IS NOT NULL AS has_report,
                      (SELECT evaluated_at FROM research_grades
                         WHERE run_id=analyses.id ORDER BY sequence DESC LIMIT 1) AS evaluated_at
               FROM analyses ORDER BY created_at DESC,id DESC LIMIT ?""", (limit,))]

    def prediction_history(self, *, limit=150):
        """Read saved combinations and their latest grades without decoding research packets."""
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("Request between 1 and 500 archived analyses")
        records = self._read(
            """SELECT id, created_at, request,
                      json_extract(report,'$.model.digest') AS model_digest,
                      json_extract(report,'$.final_prediction.primary') AS primary_combination,
                      json_extract(report,'$.final_prediction.alternatives') AS alternatives,
                      json_extract(publication,'$.published_at') AS published_at,
                      json_extract(publication,'$.forecasts') AS published_forecasts,
                      (SELECT json_extract(payload,'$.forecasts') FROM research_grades
                       WHERE run_id=analyses.id ORDER BY sequence DESC LIMIT 1) AS grades
               FROM analyses
               WHERE status='completed' AND json_type(report,'$.final_prediction')='object'
                 AND (json_type(report,'$.final_prediction.primary')='object'
                      OR json_array_length(report,'$.final_prediction.alternatives') > 0)
               ORDER BY created_at DESC,id DESC LIMIT ?""", (limit,))
        result = []
        for record in records:
            primary = json.loads(record["primary_combination"] or "null")
            alternatives = json.loads(record["alternatives"] or "[]")
            published = {row["id"] for row in json.loads(record["published_forecasts"] or "[]")}
            grades = {row["id"]: row for row in json.loads(record["grades"] or "[]")}
            entries = [("primary", primary)] if primary else []
            entries.extend(("alternative", item) for item in alternatives)
            for kind, combination in entries:
                identity = combination["id"]
                result.append({"run_id": record["id"], "created_at": record["created_at"],
                               "request": json.loads(record["request"]), "model_digest": record["model_digest"],
                               "combination": combination, "kind": kind, "grade": grades.get(identity),
                               "published_at": record["published_at"] if identity in published else None})
        return result

    def get(self, run_id, *, events=True):
        records = self._read("SELECT * FROM analyses WHERE id=?", (run_id,))
        if not records:
            return None
        result = self._row(records[0])
        for key in ("report", "publication"):
            result[key] = json.loads(result[key]) if result[key] else None
        if events:
            result["events"] = self.checkpoints(run_id)
        result["settlement"] = self.grades(run_id, latest=True)
        return result

    def checkpoints(self, run_id, *events):
        """Read a bounded event subset for live progress without reopening the evidence packet."""
        match = " AND event IN (" + ",".join("?" for _ in events) + ")" if events else ""
        return [dict(row) | {"payload": json.loads(row["payload"])} for row in self._read(
            "SELECT sequence,observed_at,event,payload FROM analysis_events WHERE run_id=?" + match
            + " ORDER BY sequence", (run_id, *events))]

    def publications(self):
        """Read only the settlement receipts, rather than reloading full reports."""
        return [(row["id"], json.loads(row["publication"])) for row in self._read(
            "SELECT id,publication FROM analyses WHERE publication IS NOT NULL ORDER BY created_at,id")]

    def grades(self, run_id, *, latest=False):
        mode = "ORDER BY sequence DESC LIMIT 1" if latest else "ORDER BY sequence"
        records = self._read(f"SELECT payload FROM research_grades WHERE run_id=? {mode}", (run_id,))
        result = [json.loads(row["payload"]) for row in records]
        return next(iter(result), None) if latest else result

    def append_grade(self, run_id, revision, grade):
        """Accept one new verified outcome revision and retain every earlier grade."""
        with self._write() as db:
            row = self._run(db, run_id)
            if not row["publication"]:
                raise ValueError("Only a published report can receive an evaluation")
            previous = db.execute(
                "SELECT evaluated_at FROM research_grades WHERE run_id=? ORDER BY sequence DESC LIMIT 1", (run_id,)).fetchone()
            if previous and grade["evaluated_at"] < previous["evaluated_at"]:
                return False
            recorded = db.execute(
                "INSERT OR IGNORE INTO research_grades(run_id,revision,evaluated_at,payload) VALUES (?,?,?,?)",
                (run_id, revision, grade["evaluated_at"], _json(grade, canonical=True)))
            if recorded.rowcount:
                from src.phase5.accountability import record_grade
                from src.phase5.memory import review_memory

                derived_grade = grade | {"version": revision}
                _record_memory(db, review_memory, run_id, derived_grade)
                _record_memory(db, record_grade, run_id, derived_grade, label="Analyst accountability")
            return bool(recorded.rowcount)
