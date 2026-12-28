"""Transactional, replayable prospective predictions and outcome revisions."""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import math
from numbers import Integral, Real
from pathlib import Path
import sqlite3

from src.phase1.storage import timestamp, utc_now
from src.phase2.targets import OPERATORS, STATS, target_value

STAGES = {"initial", "updated", "final"}


SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY,
    season TEXT NOT NULL,
    game_date TEXT NOT NULL,
    tipoff_at TEXT,
    actual_tipoff_at TEXT,
    status TEXT NOT NULL,
    lifecycle TEXT NOT NULL,
    official_snapshot_id INTEGER,
    locked_at TEXT,
    reason TEXT,
    updated_at TEXT NOT NULL,
    schedule TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS schedule_events (
    id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games,
    observed_at TEXT NOT NULL,
    schedule TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS payloads (
    id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games,
    input_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    freshness TEXT NOT NULL,
    context TEXT NOT NULL,
    UNIQUE (game_id, input_hash)
);
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games,
    payload_id INTEGER NOT NULL REFERENCES payloads,
    stage TEXT NOT NULL,
    window TEXT NOT NULL,
    scheduled_tipoff_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    cutoff_at TEXT NOT NULL,
    freshness TEXT NOT NULL,
    UNIQUE (game_id, scheduled_tipoff_at, window, payload_id)
);
CREATE TABLE IF NOT EXISTS players (
    payload_id INTEGER NOT NULL REFERENCES payloads,
    player_id INTEGER NOT NULL,
    team_id INTEGER NOT NULL,
    opponent_id INTEGER NOT NULL,
    eligibility TEXT NOT NULL,
    availability TEXT NOT NULL,
    player TEXT NOT NULL,
    PRIMARY KEY (payload_id, player_id)
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    payload_id INTEGER NOT NULL,
    player_id INTEGER NOT NULL,
    target TEXT NOT NULL,
    threshold REAL NOT NULL,
    comparison TEXT NOT NULL,
    kind TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    probability REAL CHECK (probability >= 0 AND probability <= 1),
    predicted_class INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
    classification_cutoff REAL CHECK (classification_cutoff BETWEEN 0 AND 1),
    feature_schema TEXT,
    prediction TEXT NOT NULL,
    FOREIGN KEY (payload_id, player_id) REFERENCES players(payload_id, player_id),
    UNIQUE (payload_id, player_id, target, threshold, comparison, kind, model_name, model_version)
);
CREATE TABLE IF NOT EXISTS evaluation_batches (
    id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games,
    box_revision TEXT NOT NULL,
    evaluated_at TEXT NOT NULL,
    UNIQUE (game_id, box_revision)
);
CREATE TABLE IF NOT EXISTS evaluations (
    batch_id INTEGER NOT NULL REFERENCES evaluation_batches,
    prediction_id INTEGER NOT NULL REFERENCES predictions,
    status TEXT NOT NULL,
    reason TEXT,
    actual_value REAL,
    outcome INTEGER CHECK (outcome IN (0, 1)),
    correct INTEGER CHECK (correct IN (0, 1)),
    brier REAL,
    error REAL,
    actual TEXT,
    PRIMARY KEY (batch_id, prediction_id)
);
CREATE INDEX IF NOT EXISTS snapshots_game ON snapshots(game_id);
CREATE INDEX IF NOT EXISTS evaluations_prediction ON evaluations(prediction_id);
CREATE INDEX IF NOT EXISTS predictions_payload ON predictions(payload_id);
CREATE INDEX IF NOT EXISTS games_date ON games(game_date);
"""


def _normal(value):
    """Convert pandas/numpy scalars and missing values to durable JSON values."""
    if isinstance(value, dict):
        return {str(key): _normal(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normal(item) for item in value]
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if hasattr(value, "item"):
        return _normal(value.item())
    if hasattr(value, "isoformat"):
        stamp = value.isoformat()
        return None if stamp == "NaT" else stamp
    if type(value).__name__ == "NAType":
        return None
    raise TypeError(f"Value cannot be recorded in the ledger: {type(value).__name__}")


def _json(value, *, canonical=False):
    return json.dumps(_normal(value), ensure_ascii=False, allow_nan=False, sort_keys=canonical, separators=(",", ":"))


def _digest(value):
    return sha256(_json(value, canonical=True).encode()).hexdigest()


def _stamp(value):
    return timestamp(value).isoformat() if value is not None else None


def _positive(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0 or int(value) != value:
        raise ValueError(f"Invalid NBA identifier {value!r}")
    return int(value)


def _rows(records):
    if hasattr(records, "to_dict"):
        records = records.to_dict("records")
    return [_normal(row) for row in records]


def _canonical_prediction(prediction):
    target = prediction.get("target") or prediction.get("statistic")
    comparison = prediction.get("operator") or prediction.get("comparison") or ">="
    threshold = prediction.get("threshold")
    probability = prediction.get("probability")
    cutoff = prediction.get("classification_cutoff", .5)
    model_name = prediction.get("model_name") or prediction.get("model")
    version = prediction.get("model_version")
    kind = prediction.get("kind", prediction.get("model_kind", "model"))
    predicted = prediction.get("predicted_class", prediction.get("predicted_binary"))
    if target not in STATS or comparison not in OPERATORS or kind not in {"model", "baseline", "shadow"}:
        raise ValueError("Invalid prediction target, operator or kind")
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid target threshold")
    if not model_name or not version:
        raise ValueError("Each prediction must identify its model and version")
    if ((probability is None and kind in {"model", "shadow"})
            or (probability is not None and (isinstance(probability, bool) or not isinstance(probability, Real)
                                             or not 0 <= probability <= 1))):
        raise ValueError("Invalid or missing predicted probability")
    if probability is not None and (not isinstance(cutoff, Real) or not 0 <= cutoff <= 1):
        raise ValueError("A probability requires a valid classification cutoff")
    if predicted is None and probability is not None:
        predicted = int(probability >= cutoff)
    if predicted not in {0, 1} or (probability is not None and predicted != int(probability >= cutoff)):
        raise ValueError("Invalid predicted outcome")
    return prediction | dict(target=target, threshold=threshold, operator=comparison, probability=probability,
                             model_name=model_name, model_version=str(version), kind=kind,
                             predicted_class=int(predicted), classification_cutoff=cutoff)


class Ledger:
    """SQLite manages concurrent reads and durable writes beside the Phase 1 Parquet store."""

    def __init__(self, root, *, now=utc_now, environment="production"):
        self.root = Path(root)
        if environment not in {"production", "simulation"}:
            raise ValueError("Environment must be production or simulation")
        self.environment = environment
        self.path = self.root / ("predictions.sqlite3" if environment == "production" else "simulation-predictions.sqlite3")
        self.now = now

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def _transaction(self):
        exists = self.path.exists()
        self.root.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            if not exists:
                connection.executescript(SCHEMA)
            # An interrupted first initialization can leave a database without the schema.
            schema = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evaluations'").fetchone()
            if schema is None:
                connection.executescript(SCHEMA)
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("INSERT OR IGNORE INTO settings VALUES ('environment', ?)", (self.environment,))
                if connection.execute("SELECT value FROM settings WHERE name='environment'").fetchone()[0] != self.environment:
                    raise ValueError("The prediction ledger belongs to a different environment")
                yield connection

    def _query(self, sql, params=()):
        if not self.path.exists():
            return []
        with closing(self._connect()) as connection:
            exists = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='games'").fetchone()
            if exists is None:
                return []
            return [dict(row) for row in connection.execute(sql, params)]

    def _game(self, connection, game, now):
        game = _normal(game)
        game_id, season = str(game["game_id"]), str(game["season"])
        tipoff = _stamp(game.get("tipoff_at"))
        actual = _stamp(game.get("actual_tipoff_at"))
        status = game["status"]
        if status not in {"scheduled", "in_progress", "final", "postponed", "canceled", "unknown"}:
            raise ValueError(f"Unrecognized game status {status!r}")
        if actual is not None and timestamp(actual) > now:
            raise ValueError("Actual tipoff cannot be in the future")
        before = connection.execute("SELECT * FROM games WHERE game_id=?", (game_id,)).fetchone()
        old_schedule = json.loads(before["schedule"]) if before else {}
        new_retrieval = _stamp(game.get("retrieved_at"))
        old_retrieval = _stamp(old_schedule.get("retrieved_at"))
        stale = before and old_retrieval and new_retrieval and timestamp(new_retrieval) < timestamp(old_retrieval)
        if stale or (before and before["status"] in {"in_progress", "final"} and status in {"scheduled", "unknown"}):
            game = old_schedule
            tipoff, actual, status = before["tipoff_at"], before["actual_tipoff_at"], before["status"]
        game["tipoff_at"], game["actual_tipoff_at"] = tipoff, actual or (before["actual_tipoff_at"] if before else None)
        actual = game["actual_tipoff_at"]
        official = before["official_snapshot_id"] if before else None
        lock = before["locked_at"] if before else None
        reason = before["reason"] if before else None
        lifecycle = before["lifecycle"] if before else "upcoming"
        if status in {"postponed", "canceled"} and lifecycle != "locked":
            lifecycle, reason = status, status
        elif (status in {"in_progress", "final"} or actual is not None
              or (tipoff is not None and now >= timestamp(tipoff) and status not in {"postponed", "canceled"})):
            if official is None:
                lifecycle, reason = "missed", reason if lifecycle == "missed" else "no saved final pregame snapshot"
            else:
                lifecycle, reason = "locked", None
            if lock is None:
                lock = actual or (tipoff if tipoff and timestamp(tipoff) <= now else now.isoformat())
        elif status == "scheduled" and (lifecycle in {"postponed", "canceled"} or
                (lifecycle == "missed" and before and before["tipoff_at"] != tipoff and
                 actual is None and before["status"] in {"scheduled", "postponed", "canceled"})):
            lifecycle, lock, reason = ("final_ready" if official else "upcoming"), None, None
        date = str(game.get("game_date") or (timestamp(tipoff).tz_convert("America/Chicago").date() if tipoff else ""))
        schedule = _json(game)
        changes = (tipoff, actual, status, lifecycle, official, lock, reason)
        previous = tuple(before[key] for key in ("tipoff_at", "actual_tipoff_at", "status", "lifecycle",
                                                 "official_snapshot_id", "locked_at", "reason")) if before else None
        if not before or before["schedule"] != schedule or changes != previous:
            connection.execute(
                """INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(game_id) DO UPDATE SET season=excluded.season, game_date=excluded.game_date,
                   tipoff_at=excluded.tipoff_at, actual_tipoff_at=excluded.actual_tipoff_at, status=excluded.status,
                   lifecycle=excluded.lifecycle, official_snapshot_id=excluded.official_snapshot_id,
                   locked_at=excluded.locked_at, reason=excluded.reason, updated_at=excluded.updated_at,
                   schedule=excluded.schedule""",
                (game_id, season, date, *changes, now.isoformat(), schedule),
            )
        if not before or (tipoff, actual, status) != (before["tipoff_at"], before["actual_tipoff_at"], before["status"]):
            connection.execute("INSERT INTO schedule_events(game_id, observed_at, schedule) VALUES (?, ?, ?)",
                               (game_id, now.isoformat(), schedule))
        return connection.execute("SELECT * FROM games WHERE game_id=?", (game_id,)).fetchone()

    @staticmethod
    def _expand_game(row):
        row = dict(row)
        return json.loads(row["schedule"]) | {key: value for key, value in row.items() if key != "schedule"}

    def sync_game(self, game):
        with self._transaction() as connection:
            return self._expand_game(self._game(connection, game, timestamp(self.now())))

    def sync_games(self, games):
        if not games:
            return []
        with self._transaction() as connection:
            now = timestamp(self.now())
            return [self._expand_game(self._game(connection, game, now)) for game in games]

    def mark_missed(self, game, reason="final pregame window elapsed"):
        with self._transaction() as connection:
            now = timestamp(self.now())
            row = self._game(connection, game, now)
            if row["official_snapshot_id"] is None and row["lifecycle"] not in {"canceled", "postponed", "locked"}:
                connection.execute("UPDATE games SET lifecycle='missed', reason=?, updated_at=? WHERE game_id=?",
                                   (reason, now.isoformat(), row["game_id"]))

    @staticmethod
    def _assert_pregame(row, tipoff, now, deadline):
        if row["tipoff_at"] != tipoff or row["status"] != "scheduled" or row["actual_tipoff_at"] is not None:
            raise ValueError("The saved schedule no longer permits this pregame prediction")
        if tipoff is None or now >= timestamp(tipoff) or (deadline is not None and now >= deadline):
            raise ValueError("The pregame prediction deadline has elapsed")
        if row["lifecycle"] in {"missed", "locked", "canceled", "postponed"}:
            raise ValueError("This game is already closed for official predictions")

    def save_snapshot(self, game, stage, players, *, predictions=None, freshness=None, context=None,
                      input_hash=None, final_deadline=None, window=None):
        """Store pregame inputs, eligible players, probabilities and an immutable audit reference."""
        if stage not in STAGES:
            raise ValueError(f"Unknown snapshot stage {stage!r}")
        tipoff = _stamp(game.get("tipoff_at"))
        deadline = timestamp(final_deadline) if final_deadline is not None else None
        player_rows = _rows(players)
        if not player_rows:
            raise ValueError("A prediction snapshot requires a recorded roster")
        predictions_by_player = {}
        for prediction in _rows(predictions if predictions is not None else []):
            predictions_by_player.setdefault(_positive(prediction["player_id"]), []).append(prediction)
        prepared = {}
        matchups = {game.get("home_team_id"), game.get("away_team_id")}
        for player in player_rows:
            identity = _positive(player["player_id"])
            team, opponent = _positive(player["team_id"]), _positive(player["opponent_id"])
            if identity in prepared or team == opponent or {team, opponent} != matchups:
                raise ValueError("Duplicate player identity or team mismatch in prediction inputs")
            forecasts = [*player.get("predictions", []), *predictions_by_player.pop(identity, [])]
            availability, eligibility = player.get("availability", "missing"), player.get("eligibility", "eligible")
            if forecasts and (eligibility != "eligible" or availability in {"confirmed_unavailable", "out"}):
                raise ValueError("An excluded player cannot receive a prospective prediction")
            payload = {key: value for key, value in player.items() if key != "predictions"}
            entries = [_canonical_prediction(prediction) for prediction in forecasts]
            entries += [_baseline(entry, name, value) for entry in entries if entry["kind"] == "model"
                        for name, value in entry.get("baselines", {}).items()]
            prepared[identity] = (payload | dict(player_id=identity, team_id=team, opponent_id=opponent,
                                                  availability=availability, eligibility=eligibility), entries)
        if predictions_by_player:
            raise ValueError("A prediction references a player absent from the captured roster")
        digest = input_hash or _digest([prepared[key] for key in sorted(prepared)])
        with self._transaction() as connection:
            now = timestamp(self.now())
            row = self._game(connection, game, now)
            self._assert_pregame(row, tipoff, now, deadline)
            game_id = row["game_id"]
            if stage == "final" and row["official_snapshot_id"] is not None:
                return int(row["official_snapshot_id"])
            if row["official_snapshot_id"] is not None:
                raise ValueError("The official final snapshot is already recorded")
            recorded = connection.execute("SELECT id FROM payloads WHERE game_id=? AND input_hash=?",
                                          (game_id, digest)).fetchone()
            if recorded is None:
                payload_id = connection.execute(
                    "INSERT INTO payloads(game_id, input_hash, created_at, freshness, context) VALUES (?, ?, ?, ?, ?)",
                    (game_id, digest, now.isoformat(), _json(freshness or {}), _json(context or {})),
                ).lastrowid
                self._store_payload(connection, payload_id, prepared)
            else:
                payload_id = recorded["id"]
            window_id = str(window or stage)
            snapshot = connection.execute(
                "SELECT id FROM snapshots WHERE game_id=? AND scheduled_tipoff_at=? AND window=? AND payload_id=?",
                (game_id, tipoff, window_id, payload_id),
            ).fetchone()
            observed = timestamp(self.now())
            self._assert_pregame(row, tipoff, observed, deadline)
            supplied_cutoff = (freshness or {}).get("data_cutoff_at")
            data_cutoff = timestamp(supplied_cutoff) if supplied_cutoff is not None else now
            if data_cutoff > now:
                raise ValueError("The pregame data cutoff cannot be in the future")
            snapshot_id = int(snapshot["id"]) if snapshot else connection.execute(
                """INSERT INTO snapshots(game_id, payload_id, stage, window, scheduled_tipoff_at, created_at,
                   cutoff_at, freshness) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (game_id, payload_id, stage, window_id, tipoff, observed.isoformat(), data_cutoff.isoformat(),
                 _json(freshness or {})),
            ).lastrowid
            if stage == "final":
                connection.execute("UPDATE games SET official_snapshot_id=?, lifecycle='final_ready' WHERE game_id=?",
                                   (snapshot_id, game_id))
            return int(snapshot_id)

    @staticmethod
    def _store_payload(connection, payload_id, prepared):
        connection.executemany(
            "INSERT INTO players VALUES (?, ?, ?, ?, ?, ?, ?)",
            ((payload_id, pid, player["team_id"], player["opponent_id"], player["eligibility"],
              player["availability"], _json(player)) for pid, (player, _) in prepared.items()),
        )
        connection.executemany(
            """INSERT INTO predictions(payload_id, player_id, target, threshold, comparison, kind, model_name,
               model_version, probability, predicted_class, classification_cutoff, feature_schema, prediction)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                (payload_id, pid, pred["target"], pred["threshold"], pred["operator"], pred["kind"], pred["model_name"],
                 pred["model_version"], pred["probability"], pred["predicted_class"], pred["classification_cutoff"],
                 pred.get("feature_schema") or player.get("feature_schema"), _json(pred))
                for pid, (player, predictions) in prepared.items() for pred in predictions
            ),
        )

    def evaluate_game(self, game, players, box_revision):
        """Evaluate forecasts against a validated final. Corrections append new outcomes."""
        if game.get("status") != "final":
            raise ValueError("Only a verified final can be evaluated")
        revision = str(box_revision.get("revision")) if isinstance(box_revision, dict) else str(box_revision)
        if box_revision is None or not revision or revision == "None":
            raise ValueError("Evaluation requires an identifiable box score revision")
        actual_rows = _rows(players)
        actual = {}
        game_id = str(game["game_id"])
        if not actual_rows:
            raise ValueError("Evaluation requires a stored final player box score")
        for player in actual_rows:
            identity = _positive(player["player_id"])
            if identity in actual or str(player.get("game_id", game_id)) != game_id:
                raise ValueError("The final box score contains a duplicate player or a different game")
            if player.get("revision") is not None and str(player["revision"]) != revision:
                raise ValueError("The player box score does not belong to the selected revision")
            actual[identity] = player
        with self._transaction() as connection:
            now = timestamp(self.now())
            recorded = connection.execute("SELECT game_id FROM games WHERE game_id=?", (game_id,)).fetchone()
            if not recorded:
                return 0
            stored = self._game(connection, game, now)
            if stored["status"] != "final" or (stored["tipoff_at"] and now <= timestamp(stored["tipoff_at"])):
                raise ValueError("The ledger has no eligible final observation for this game")
            prior = connection.execute("SELECT id FROM evaluation_batches WHERE game_id=? AND box_revision=?",
                                       (game_id, revision)).fetchone()
            if prior is not None:
                return 0
            predictions = connection.execute(
                """SELECT p.*, roster.team_id FROM predictions p
                   JOIN payloads payload ON payload.id=p.payload_id
                   JOIN players roster ON roster.payload_id=p.payload_id AND roster.player_id=p.player_id
                   WHERE payload.game_id=?""", (game_id,),
            ).fetchall()
            if not predictions:
                return 0
            batch_id = connection.execute(
                "INSERT INTO evaluation_batches(game_id, box_revision, evaluated_at) VALUES (?, ?, ?)",
                (game_id, revision, now.isoformat()),
            ).lastrowid
            values = [_result(batch_id, pred, actual.get(pred["player_id"])) for pred in predictions]
            connection.executemany("INSERT INTO evaluations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", values)
            return len(values)

    def games(self, game_id=None):
        where, args = ("WHERE game_id=?", (str(game_id),)) if game_id is not None else ("", ())
        return [self._expand_game(row) for row in self._query(
            f"SELECT * FROM games {where} ORDER BY game_date, tipoff_at, game_id", args)]

    def snapshots(self, game_id=None):
        where, args = ("WHERE s.game_id=?", (str(game_id),)) if game_id is not None else ("", ())
        rows = self._query(f"""SELECT s.*, p.input_hash, p.created_at AS input_created_at, p.context,
                            (s.id=g.official_snapshot_id) AS official, g.lifecycle
                            FROM snapshots s JOIN payloads p ON p.id=s.payload_id
                            JOIN games g ON g.game_id=s.game_id {where} ORDER BY s.id""", args)
        return [row | {"freshness": json.loads(row["freshness"]), "context": json.loads(row["context"]),
                       "environment": self.environment} for row in rows]

    def forecast_game_ids(self):
        return {row["game_id"] for row in self._query("SELECT DISTINCT game_id FROM snapshots")}

    def evaluation_revisions(self):
        rows = self._query(
            """SELECT b.game_id, b.box_revision FROM evaluation_batches b JOIN
               (SELECT game_id, MAX(id) AS id FROM evaluation_batches GROUP BY game_id) latest ON latest.id=b.id"""
        )
        return {row["game_id"]: row["box_revision"] for row in rows}

    def first_labeled_at(self):
        """Return first valid training labels without loading prediction feature payloads."""
        found = self._query("""
            SELECT b.game_id, p.player_id, p.target, p.threshold, p.comparison, MIN(b.evaluated_at) AS first_at
              FROM evaluations e JOIN evaluation_batches b ON b.id=e.batch_id
              JOIN predictions p ON p.id=e.prediction_id
             WHERE e.status='evaluated' AND p.kind='model'
             GROUP BY b.game_id, p.player_id, p.target, p.threshold, p.comparison
        """)
        return {(row["game_id"], row["player_id"], row["target"], row["threshold"], row["comparison"]):
                row["first_at"] for row in found}

    def predictions(self, game_id=None, *, official_only=False, since=None, snapshot_id=None):
        """Read prospective predictions with the latest box result where available."""
        return self._prediction_rows(game_id, official_only=official_only, since=since, snapshot_id=snapshot_id)

    def evaluations(self, game_id=None, *, official_only=False, since=None, history=False, model_only=False):
        return self._prediction_rows(game_id, official_only=official_only, since=since, evaluated=True,
                                     history=history, model_only=model_only)

    def official_evaluation_revisions(self):
        """List the latest labels attached to locked forecasts without loading player payloads."""
        return self._query("""
            SELECT g.game_id, g.official_snapshot_id AS snapshot_id, b.box_revision
            FROM games g JOIN evaluation_batches b ON b.game_id=g.game_id
            WHERE g.official_snapshot_id IS NOT NULL
              AND b.id=(SELECT MAX(other.id) FROM evaluation_batches other WHERE other.game_id=g.game_id)
            ORDER BY g.game_date, g.game_id
        """)

    def _prediction_rows(self, game_id, *, official_only, since, evaluated=False, history=False, model_only=False,
                         snapshot_id=None):
        filters, parameters = [], []
        if game_id is not None:
            filters.append("s.game_id=?")
            parameters.append(str(game_id))
        if official_only:
            filters.append("s.id=g.official_snapshot_id")
        if snapshot_id is not None:
            filters.append("s.id=?")
            parameters.append(snapshot_id)
        if since is not None:
            filters.append("g.game_date>=?")
            parameters.append(str(since)[:10])
        if evaluated:
            filters.append("b.id IS NOT NULL")
        if model_only:
            filters.append("p.kind='model'")
        where = f"WHERE {' AND '.join(filters)}" if filters else ""
        revisions = ("SELECT id, game_id, box_revision, evaluated_at FROM evaluation_batches" if history else
                     """SELECT b.id, b.game_id, b.box_revision, b.evaluated_at FROM evaluation_batches b JOIN
                        (SELECT game_id, MAX(id) AS id FROM evaluation_batches GROUP BY game_id) latest ON latest.id=b.id""")
        records = self._query(f"""
            SELECT s.id AS snapshot_id, s.game_id, s.stage, s.window, s.created_at, s.cutoff_at, s.scheduled_tipoff_at,
                   s.freshness, (s.id=g.official_snapshot_id) AS official, g.game_date, g.season, g.status AS game_status,
                   g.lifecycle, g.actual_tipoff_at, g.locked_at, p.*, p.id AS prediction_id,
                   roster.team_id, roster.opponent_id, roster.eligibility, roster.availability, roster.player,
                   b.box_revision, b.evaluated_at, e.status AS evaluation_status, e.reason AS evaluation_reason,
                   e.actual_value, e.outcome, e.correct, e.brier, e.error, e.actual
            FROM snapshots s
            JOIN games g ON g.game_id=s.game_id
            JOIN predictions p ON p.payload_id=s.payload_id
            JOIN players roster ON roster.payload_id=s.payload_id AND roster.player_id=p.player_id
            LEFT JOIN ({revisions}) b ON b.game_id=s.game_id
            LEFT JOIN evaluations e ON e.batch_id=b.id AND e.prediction_id=p.id
            {where} ORDER BY s.id, p.id, b.id
        """, parameters)
        output = []
        for stored in records:
            player = json.loads(stored.pop("player"))
            prediction = json.loads(stored.pop("prediction"))
            actual = stored.pop("actual")
            stored["actual"] = json.loads(actual) if actual else None
            stored["freshness"] = json.loads(stored["freshness"])
            stored["operator"] = stored.pop("comparison")
            stored["evaluation_status"] = stored["evaluation_status"] or (
                stored["game_status"] if stored["game_status"] in {"canceled", "postponed"} else "awaiting_result"
            )
            output.append(player | prediction | stored | {"environment": self.environment})
        return output

    def coverage(self, game_id=None, *, official_only=False, latest_only=False):
        conditions, parameters = [], []
        if game_id is not None:
            conditions.append("s.game_id=?")
            parameters.append(str(game_id))
        if official_only:
            conditions.append("s.id=g.official_snapshot_id")
        elif latest_only:
            conditions.append("s.id=(SELECT MAX(recent.id) FROM snapshots recent WHERE recent.game_id=s.game_id)")
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        counts = self._query(f"""
            SELECT s.game_id, s.id AS snapshot_id, s.stage, s.window, s.created_at, g.game_date,
                   (s.id=g.official_snapshot_id) AS official, g.lifecycle, COUNT(*) AS roster,
                   SUM(pl.eligibility='eligible') AS eligible, SUM(pl.eligibility<>'eligible') AS excluded,
                   SUM(pl.eligibility IN ('missing_history', 'insufficient_history', 'no_history')) AS missing_history,
                   SUM(pl.availability IN ('confirmed_unavailable', 'out')) AS unavailable,
                   SUM(pl.availability IN ('questionable', 'probable', 'doubtful', 'uncertain')) AS uncertain,
                   SUM(pl.availability IN ('missing', 'unknown', 'unreported')) AS unknown_availability,
                   SUM(EXISTS(SELECT 1 FROM predictions p WHERE p.payload_id=s.payload_id AND
                              p.player_id=pl.player_id AND p.kind='model')) AS predicted
            FROM snapshots s JOIN games g ON g.game_id=s.game_id JOIN players pl ON pl.payload_id=s.payload_id
            {where} GROUP BY s.id ORDER BY s.id
        """, parameters)
        return [row | {"coverage": row["predicted"] / row["roster"]} for row in counts]

    def snapshot_players(self, game_id, *, latest_only=True, snapshot_id=None):
        filters, parameters = ["s.game_id=?"], [str(game_id)]
        if snapshot_id is not None:
            filters.append("s.id=?")
            parameters.append(snapshot_id)
        elif latest_only:
            filters.append("s.id=(SELECT MAX(id) FROM snapshots WHERE game_id=s.game_id)")
        rows = self._query(f"""
            SELECT s.id AS snapshot_id, s.stage, s.created_at, s.cutoff_at, s.freshness, g.lifecycle,
                   (s.id=g.official_snapshot_id) AS official, pl.player, pl.eligibility, pl.availability
            FROM snapshots s JOIN games g ON g.game_id=s.game_id JOIN players pl ON pl.payload_id=s.payload_id
            WHERE {' AND '.join(filters)}
            ORDER BY s.id, pl.team_id, pl.player_id
        """, parameters)
        return [json.loads(row["player"]) | {key: value for key, value in row.items() if key != "player"}
                | {"freshness": json.loads(row["freshness"])} for row in rows]


def _baseline(prediction, name, comparison):
    probability = comparison.get("probability") if isinstance(comparison, dict) else comparison
    predicted = comparison.get("prediction") if isinstance(comparison, dict) else None
    return _canonical_prediction({
        "target": prediction["target"], "threshold": prediction["threshold"], "operator": prediction["operator"],
        "model_name": name, "model_version": f"{name}:{prediction['model_version']}", "kind": "baseline",
        "probability": probability, "predicted_class": predicted,
        "classification_cutoff": .5 if probability is not None else None,
        "feature_schema": prediction["feature_schema"], "reference_model_version": prediction["model_version"],
        "features": {feature: value for feature, value in prediction.get("features", {}).items()
                     if feature in (f"mean_{prediction['target']}_10", f"hit_{prediction['target']}_10")},
    })


def _result(batch_id, prediction, actual):
    identity = prediction["id"]
    payload = _json(actual) if actual is not None else None
    missing = (None, None, None, None, None, payload)
    if actual is None:
        return (batch_id, identity, "unresolved", "player absent from final box; participation unverified", *missing)
    if actual.get("played") is False:
        return (batch_id, identity, "void_nonparticipation",
                actual.get("participation_reason") or "did not play", *missing)
    if actual.get("played") is not True:
        return (batch_id, identity, "unresolved", "participation unverified", *missing)
    if actual.get("team_id") is not None and int(actual["team_id"]) != prediction["team_id"]:
        return (batch_id, identity, "invalid", "player appeared for a different team", *missing)
    value = target_value(prediction["target"], actual)
    if value is None:
        return (batch_id, identity, "unresolved", "required final statistic missing", *missing)
    outcome = int(OPERATORS[prediction["comparison"]](value, prediction["threshold"]))
    correct = int(prediction["predicted_class"] == outcome)
    probability = prediction["probability"]
    error = probability - outcome if probability is not None else None
    return (batch_id, identity, "evaluated", actual.get("participation_reason"), value, outcome, correct,
            error ** 2 if error is not None else None, error, payload)
