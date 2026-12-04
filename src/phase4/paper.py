"""Immutable prospective player-prop selections and append-only outcome revisions."""
from contextlib import closing, contextmanager
from datetime import timedelta
from hashlib import sha256
import json
import math
from numbers import Real
from pathlib import Path
import sqlite3

from src.phase1.storage import timestamp, utc_now
from src.phase2.ledger import _normal
from src.phase2.targets import OPERATORS, STATS, target_value
from src.phase3.distribution import SUPPORTED_TARGETS
from src.phase4.market_pricing import DEFAULT_MAX_AGE_MINUTES

MODES = {"paper", "shadow"}
CLOSED = {"locked", "missed", "postponed", "canceled"}
STATUSES = {"scheduled", "in_progress", "final", "postponed", "canceled", "unknown"}
GROUPS = (
    "leg_count", "statistic", "player_id", "team_id", "model_version",
    "probability_range", "price_range", "selection_policy_version", "availability", "threshold",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (
    environment TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    lifecycle TEXT NOT NULL,
    tipoff_at TEXT,
    actual_tipoff_at TEXT,
    snapshot_id INTEGER REFERENCES snapshots,
    locked_at TEXT,
    reason TEXT,
    schedule TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games,
    tipoff_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    cutoff_at TEXT NOT NULL,
    deadline TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    state TEXT NOT NULL,
    reason TEXT,
    audit TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS selections (
    id TEXT PRIMARY KEY,
    snapshot_id INTEGER NOT NULL REFERENCES snapshots,
    mode TEXT NOT NULL CHECK (mode IN ('paper','shadow')),
    selection TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY,
    snapshot_id INTEGER NOT NULL REFERENCES snapshots,
    revision TEXT NOT NULL,
    evaluated_at TEXT NOT NULL,
    provenance TEXT NOT NULL,
    UNIQUE (snapshot_id, revision)
);
CREATE TABLE IF NOT EXISTS outcomes (
    selection_id TEXT NOT NULL REFERENCES selections,
    batch_id INTEGER NOT NULL REFERENCES batches,
    result TEXT NOT NULL,
    PRIMARY KEY (selection_id,batch_id)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games,
    observed_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    details TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS snapshots_game ON snapshots(game_id);
CREATE INDEX IF NOT EXISTS selections_snapshot ON selections(snapshot_id);
CREATE INDEX IF NOT EXISTS batches_snapshot ON batches(snapshot_id);
CREATE INDEX IF NOT EXISTS events_game ON events(game_id);
"""


def _json(value):
    return json.dumps(_normal(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _stamp(value):
    return timestamp(value).isoformat(timespec="microseconds") if value is not None else None


def _probability(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def _identifier(value):
    try:
        identity = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid NBA identifier {value!r}") from error
    if isinstance(value, bool) or identity < 1 or (isinstance(value, Real) and identity != value):
        raise ValueError(f"Invalid NBA identifier {value!r}")
    return identity


def _legs(legs):
    result = []
    for leg in legs:
        if hasattr(leg, "to_dict"):
            leg = leg.to_dict()
        leg = _normal(dict(leg))
        stat = leg.get("stat", leg.get("statistic"))
        operator = leg.get("operator")
        line = leg.get("threshold", leg.get("line"))
        if (stat not in SUPPORTED_TARGETS or operator not in OPERATORS or isinstance(line, bool)
                or not isinstance(line, Real) or not math.isfinite(line) or line < 0):
            raise ValueError(f"Invalid player-prop leg {leg!r}")
        extras = {key: value for key, value in leg.items() if key not in {"statistic", "line"}}
        result.append(extras | {"stat": stat, "operator": operator, "threshold": float(line)})
    if not 1 <= len(result) <= 4 or len(_leg_key(result)) != len(set(_leg_key(result))):
        raise ValueError("A selection requires one to four distinct statistical legs")
    return result


def _leg_key(legs):
    return tuple(sorted((leg["stat"], leg["operator"], leg["threshold"]) for leg in legs))


def _prepared(selection, environment):
    selection = dict(selection)
    legs = _legs(selection.pop("legs"))
    selection = _normal(selection)
    probability = selection.get("probability", selection.get("joint_probability"))
    mode = selection.get("mode", "paper")
    model = selection.get("model_version")
    if mode not in MODES or not _probability(probability) or not isinstance(model, str) or not model.strip():
        raise ValueError("A selection requires a supported mode, joint probability, and model version")
    if environment == "production" and (selection.get("environment") == "simulation"
                                        or selection.get("data_scope") == "simulation"):
        raise ValueError("Simulated selections belong in the simulation ledger")
    player_id = _identifier(selection["player_id"])
    if any(leg.get("player_id") is not None and _identifier(leg["player_id"]) != player_id for leg in legs):
        raise ValueError("All selection legs must use the same NBA player")
    for field in ("team_id", "opponent_id"):
        if selection.get(field) is not None:
            selection[field] = _identifier(selection[field])
    return selection | {
        "legs": legs, "probability": probability, "mode": mode, "player_id": player_id,
        "selection_policy_version": selection.get("selection_policy_version", selection.get("policy_version")),
    }


def _identity(selection):
    return selection["mode"], selection["model_version"], selection["player_id"], _leg_key(selection["legs"])


def _loss(probability, outcome):
    # Limit finite log-loss for a prediction of exactly 0 or 1.
    p = min(max(probability, 1e-15), 1 - 1e-15)
    return {"brier": (probability - outcome) ** 2, "log_loss": -math.log(p if outcome else 1 - p)}


def _priced_outcome(selection, status, leg_results, cutoff, tipoff, environment, reason):
    quote = selection.get("quote")
    if (environment != "production" or selection["mode"] != "paper"
            or not isinstance(quote, dict) or selection.get("price_issue")):
        return None
    rules = quote.get("settlement_rules")
    odds = quote.get("decimal_odds")
    freshness_limit = selection.get("quote_max_age_minutes", DEFAULT_MAX_AGE_MINUTES)
    if (quote.get("verified_actual") is not True or quote.get("source_kind") not in {"provider", "historical"}
            or quote.get("status") not in {"active", "open", "offered"} or not quote.get("quote_id")
            or not quote.get("provider") or not quote.get("sportsbook") or not isinstance(rules, dict)
            or not isinstance(rules.get("rule_id"), str) or not rules["rule_id"].strip()
            or rules.get("push_policy") not in {"refund", "all_or_nothing"}
            or not isinstance(odds, Real) or isinstance(odds, bool) or not math.isfinite(odds) or odds <= 1
            or not isinstance(freshness_limit, Real) or isinstance(freshness_limit, bool)
            or not math.isfinite(freshness_limit) or not 0 <= freshness_limit <= 1440):
        return None
    try:
        if (
            str(quote["game_id"]) != selection["game_id"]
            or _identifier(quote["player_id"]) != selection["player_id"]
            or any(selection.get(field) is None or _identifier(quote[field]) != selection[field]
                   for field in ("team_id", "opponent_id"))
            or _leg_key(_legs(quote["legs"])) != _leg_key(selection["legs"])
            or not timestamp(quote["published_at"]) <= timestamp(quote["retrieved_at"]) <= timestamp(cutoff)
            or timestamp(cutoff) - timestamp(quote["published_at"]) > timedelta(minutes=freshness_limit)
            or timestamp(quote["tipoff_at"]) != timestamp(tipoff)
        ):
            return None
    except (KeyError, TypeError, ValueError):
        return None
    if any(leg["outcome"] == "push" for leg in leg_results):
        policy = rules.get("push_policy") if len(leg_results) == 1 else rules.get("combination_push_policy")
        if policy == "refund":
            return {"status": "push", "net_units": 0.0, "rule_id": rules["rule_id"]}
        if status != "lost" or policy != "losing_leg_controls":
            return None
    if status in {"won", "lost"}:
        return {"status": status, "net_units": odds - 1 if status == "won" else -1.0, "rule_id": rules["rule_id"]}
    void_policy = rules.get("void_policy")
    if status == "void" and void_policy == "refund" and reason in {"did_not_play", "canceled", "rescheduled"}:
        return {"status": "void", "net_units": 0.0, "rule_id": rules["rule_id"]}
    return None


def _result(selection, player, cutoff, tipoff, environment, invalid_reason=None):
    observed = []
    status = "unresolved"
    reason = invalid_reason
    joint_hit = None
    if reason in {"rescheduled", "canceled", "prediction_after_actual_tipoff"}:
        status = "void"
    elif player is None:
        reason = "player_absent_from_final_box"
    elif selection.get("team_id") is not None and player.get("team_id") != selection["team_id"]:
        reason = "player_team_mismatch"
    elif player.get("played") is False:
        status, reason = "void", "did_not_play"
    elif player.get("played") is not True:
        reason = "participation_unverified"
    else:
        for leg in selection["legs"]:
            stat = leg["stat"]
            value = target_value(stat, player) if stat in STATS else player.get(stat)
            operator, line = leg["operator"], leg["threshold"]
            if value is None or isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                outcome = "unresolved"
            elif OPERATORS[operator](value, line):
                outcome = "won"
            elif operator in {">", "<"} and value == line:
                outcome = "push"
            else:
                outcome = "lost"
            observed.append(leg | {"actual_value": value, "outcome": outcome})
        outcomes = {leg["outcome"] for leg in observed}
        if "unresolved" in outcomes:
            reason = "statistic_missing_from_final_box"
        else:
            # A strict comparison is false at equality. Score that forecast even when a market would refund it.
            joint_hit = int(outcomes == {"won"})
            status = "lost" if "lost" in outcomes else ("push" if "push" in outcomes else "won")
    scored = _loss(selection["probability"], joint_hit) if joint_hit is not None else {}
    priced = _priced_outcome(selection, status, observed, cutoff, tipoff, environment, reason)
    return {
        "status": status, "reason": reason, "joint_hit": joint_hit, "leg_results": observed,
        "brier": scored.get("brier"), "log_loss": scored.get("log_loss"),
        "probability_error": selection["probability"] - joint_hit if joint_hit is not None else None,
        "settlement_status": priced["status"] if priced else ("pending" if status == "unresolved" else "unsupported"),
        "paper_net_units": priced["net_units"] if priced else None,
        "settlement_rule_id": priced["rule_id"] if priced else None,
        "actual": player,
    }


class PaperLedger:
    """Store complete immutable selection snapshots and their independently revised results."""

    def __init__(self, root, *, environment="production", now=utc_now):
        if environment not in {"production", "simulation"}:
            raise ValueError("Environment must be production or simulation")
        self.environment = environment
        self.root = Path(root) / "phase4"
        self.path = self.root / ("paper.sqlite3" if environment == "production" else "simulation-paper.sqlite3")
        self.now = now

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _check_environment(self, connection):
        environments = {row[0] for row in connection.execute("SELECT environment FROM metadata")}
        if environments != {self.environment}:
            raise ValueError("This paper-testing ledger belongs to a different environment")

    @contextmanager
    def _write(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
            connection.execute("INSERT INTO metadata SELECT ? WHERE NOT EXISTS (SELECT 1 FROM metadata)",
                               (self.environment,))
            self._check_environment(connection)
            yield connection

    def _query(self, sql, parameters=()):
        if not self.path.is_file():
            return []
        with closing(self._connect()) as connection:
            exists = connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'metadata'").fetchone()
            if not exists or not connection.execute("SELECT 1 FROM metadata").fetchone():
                return []
            self._check_environment(connection)
            return [dict(row) for row in connection.execute(sql, parameters)]

    @staticmethod
    def _event(connection, game_id, now, kind, details):
        connection.execute("INSERT INTO events(game_id, observed_at, kind, details) VALUES (?, ?, ?, ?)",
                           (game_id, _stamp(now), kind, _json(details)))

    @staticmethod
    def _append(connection, snapshot_id, revision, now, provenance, actual, environment, invalid_reason=None):
        previous = connection.execute("SELECT 1 FROM batches WHERE snapshot_id = ? AND revision = ?",
                                      (snapshot_id, revision)).fetchone()
        if previous:
            return 0
        snapshot = connection.execute("SELECT * FROM snapshots WHERE id = ?", (snapshot_id,)).fetchone()
        rows = connection.execute("SELECT id, selection FROM selections WHERE snapshot_id = ?", (snapshot_id,))
        outcomes = []
        for row in rows:
            selection = json.loads(row["selection"])
            result = _result(selection, actual.get(selection["player_id"]), snapshot["cutoff_at"],
                             snapshot["tipoff_at"], environment, invalid_reason)
            outcomes.append((row["id"], _json(result)))
        batch = connection.execute(
            "INSERT INTO batches(snapshot_id, revision, evaluated_at, provenance) VALUES (?, ?, ?, ?)",
            (snapshot_id, revision, _stamp(now), _json(provenance)),
        ).lastrowid
        connection.executemany("INSERT INTO outcomes VALUES (?, ?, ?)",
                               ((identity, batch, data) for identity, data in outcomes))
        return len(outcomes)

    def _sync(self, connection, game, now):
        game = _normal(dict(game))
        game_id = str(game["game_id"])
        status = game["status"]
        if not game_id or game_id == "None" or status not in STATUSES:
            raise ValueError("A valid NBA game ID and schedule status are required")
        tipoff = _stamp(game.get("tipoff_at"))
        actual = _stamp(game.get("actual_tipoff_at"))
        if actual is not None and timestamp(actual) > now:
            raise ValueError("An observed actual tipoff cannot be in the future")
        old = connection.execute("SELECT * FROM games WHERE game_id = ?", (game_id,)).fetchone()
        if old:
            previous = json.loads(old["schedule"])
            previous_stamp = previous.get("retrieved_at")
            new_stamp = game.get("retrieved_at")
            newer_status = old["status"] in {"in_progress", "final", "canceled"} and status in {"scheduled", "unknown"}
            stale = previous_stamp and new_stamp and timestamp(new_stamp) < timestamp(previous_stamp)
            terminal_regression = old["status"] in {"final", "canceled"} and status not in {old["status"], "final"}
            if stale or newer_status or terminal_regression:
                game, status, tipoff, actual = previous, old["status"], old["tipoff_at"], old["actual_tipoff_at"]
            tipoff = tipoff or old["tipoff_at"]
            actual = actual or old["actual_tipoff_at"]
        game |= {"game_id": game_id, "tipoff_at": tipoff, "actual_tipoff_at": actual}
        snapshot_id = old["snapshot_id"] if old else None
        lifecycle = old["lifecycle"] if old else "pending"
        locked = old["locked_at"] if old else None
        reason = old["reason"] if old else None
        previous_snapshot = connection.execute("SELECT tipoff_at FROM snapshots WHERE id = ?",
                                               (snapshot_id,)).fetchone() if snapshot_id else None
        prior_tipoff = previous_snapshot["tipoff_at"] if previous_snapshot else (old["tipoff_at"] if old else None)
        revised = (
            old and old["status"] in {"postponed", "scheduled", "unknown"}
            and prior_tipoff != tipoff and status == "scheduled" and tipoff
            and now < timestamp(tipoff) and actual is None
        )
        rescheduled_occurrence = (
            old and old["status"] == "postponed" and old["actual_tipoff_at"] is None
            and snapshot_id is not None and prior_tipoff != tipoff
            and status in {"scheduled", "in_progress", "final"} and tipoff
        )
        if rescheduled_occurrence:
            self._append(connection, snapshot_id, f"schedule:rescheduled:{tipoff}", now, game, {},
                         self.environment, "rescheduled")
            snapshot_id, lifecycle, locked, reason = None, "pending", None, None
        elif revised and snapshot_id is None:
            lifecycle, locked, reason = "pending", None, None
        if status == "canceled":
            lifecycle, reason = "canceled", "canceled"
        elif status == "postponed" and actual is None:
            lifecycle, reason = "postponed", "postponed"
        elif (status in {"in_progress", "final"} or actual is not None
              or (tipoff is not None and now >= timestamp(tipoff))):
            lifecycle = "locked" if snapshot_id is not None else "missed"
            reason = None if snapshot_id is not None else (reason if old and old["lifecycle"] == "missed"
                                                           else "no final pregame selection snapshot")
            locked = actual or locked or (tipoff if tipoff and timestamp(tipoff) <= now else _stamp(now))
        elif old and old["lifecycle"] == "postponed" and status == "scheduled":
            lifecycle, reason = ("final" if snapshot_id is not None else "pending"), None
        fields = (status, lifecycle, tipoff, actual, snapshot_id, locked, reason, _json(game))
        if old is None or fields != tuple(old[key] for key in (
            "status", "lifecycle", "tipoff_at", "actual_tipoff_at", "snapshot_id", "locked_at", "reason", "schedule"
        )):
            connection.execute(
                """INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id) DO UPDATE SET status=excluded.status, lifecycle=excluded.lifecycle,
                    tipoff_at=excluded.tipoff_at, actual_tipoff_at=excluded.actual_tipoff_at,
                    snapshot_id=excluded.snapshot_id, locked_at=excluded.locked_at, reason=excluded.reason,
                    schedule=excluded.schedule""",
                (game_id, *fields),
            )
            before = (old["status"], old["lifecycle"], old["tipoff_at"], old["actual_tipoff_at"]) if old else None
            if before != (status, lifecycle, tipoff, actual):
                self._event(connection, game_id, now, "schedule", game | {"lifecycle": lifecycle, "reason": reason})
        if status == "canceled" and snapshot_id is not None:
            self._append(connection, snapshot_id, "schedule:canceled", now, game, {}, self.environment, "canceled")
        if actual is not None and snapshot_id is not None:
            snapshot = connection.execute("SELECT created_at FROM snapshots WHERE id = ?", (snapshot_id,)).fetchone()
            if timestamp(snapshot["created_at"]) >= timestamp(actual):
                self._append(connection, snapshot_id, f"schedule:late:{actual}", now, game, {}, self.environment,
                             "prediction_after_actual_tipoff")
        return connection.execute("SELECT * FROM games WHERE game_id = ?", (game_id,)).fetchone()

    @staticmethod
    def _expand_game(row):
        data = dict(row)
        return json.loads(data.pop("schedule")) | data

    def sync_game(self, game):
        return self.sync_games([game])[0]

    def sync_games(self, games):
        games = list(games)
        if not games:
            return []
        with self._write() as connection:
            now = timestamp(self.now())
            return [self._expand_game(self._sync(connection, game, now)) for game in games]

    def miss(self, game, reason="final pregame window elapsed"):
        with self._write() as connection:
            now = timestamp(self.now())
            row = self._sync(connection, game, now)
            if row["snapshot_id"] is None and row["status"] not in {"postponed", "canceled"}:
                if row["lifecycle"] != "missed" or row["reason"] != reason:
                    connection.execute("UPDATE games SET lifecycle = 'missed', reason = ? WHERE game_id = ?",
                                       (reason, row["game_id"]))
                    self._event(connection, row["game_id"], now, "missed", {"reason": reason})
                row = connection.execute("SELECT * FROM games WHERE game_id = ?", (row["game_id"],)).fetchone()
            return self._expand_game(row)

    @staticmethod
    def _snapshot(connection, snapshot_id):
        row = dict(connection.execute("SELECT * FROM snapshots WHERE id = ?", (snapshot_id,)).fetchone())
        row["audit"] = json.loads(row["audit"])
        row["snapshot_id"] = row["id"]
        row["selection_count"] = connection.execute("SELECT COUNT(*) FROM selections WHERE snapshot_id = ?",
                                                   (snapshot_id,)).fetchone()[0]
        return row

    def save_final(self, game, selections, *, cutoff_at, deadline=None, state="final", reason=None, audit=None):
        """Freeze both modes together in a final pregame transaction; exact retries reuse the snapshot."""
        proposed_tipoff = _stamp(game.get("tipoff_at"))
        deadline = (
            _stamp(min(timestamp(deadline), timestamp(proposed_tipoff)))
            if deadline is not None and proposed_tipoff else proposed_tipoff
        )
        cutoff = _stamp(cutoff_at)
        prepared = sorted((_prepared(item, self.environment) for item in selections), key=_identity)
        identities = [_identity(item) for item in prepared]
        if len(identities) != len(set(identities)):
            raise ValueError("Duplicate selections for the same game, model, mode, player, and legs")
        game_id = str(game["game_id"])
        if any(str(item.get("game_id", game_id)) != game_id for item in prepared):
            raise ValueError("Selections must refer to the scheduled game")
        if state not in {"final", "no_selection"} or (state == "no_selection" and prepared):
            raise ValueError("Only a final or empty selection snapshot can be frozen")
        state = state if prepared else "no_selection"
        payload = {"selections": prepared, "tipoff": proposed_tipoff, "cutoff": cutoff, "deadline": deadline,
                   "state": state, "reason": reason, "audit": audit}
        digest = sha256(_json(payload).encode()).hexdigest()
        error = None
        with self._write() as connection:
            now = timestamp(self.now())
            row = self._sync(connection, game, now)
            game_id = row["game_id"]
            if row["snapshot_id"] is not None:
                snapshot = self._snapshot(connection, row["snapshot_id"])
                if snapshot["payload_hash"] == digest:
                    return snapshot
                error = "The original final pregame selections are already immutable"
            elif not cutoff or not deadline or timestamp(cutoff) > now or timestamp(cutoff) >= timestamp(deadline):
                error = "Prediction cutoff must be observable before the final deadline"
            elif (row["status"] != "scheduled" or row["lifecycle"] in CLOSED or row["actual_tipoff_at"] is not None
                    or row["tipoff_at"] != proposed_tipoff or now >= timestamp(deadline)):
                error = "The final pregame prediction window is closed"
                if (row["status"] == "scheduled" and row["lifecycle"] == "pending"
                        and row["tipoff_at"] == proposed_tipoff and now >= timestamp(deadline)):
                    connection.execute("UPDATE games SET lifecycle = 'missed', reason = ? WHERE game_id = ?",
                                       (error, game_id))
                    self._event(connection, game_id, now, "missed", {"reason": error})
            else:
                snapshot_id = connection.execute(
                    """INSERT INTO snapshots(game_id, tipoff_at, created_at, cutoff_at, deadline,
                       payload_hash, state, reason, audit) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (game_id, proposed_tipoff, _stamp(now), cutoff, deadline, digest, state, reason, _json(audit)),
                ).lastrowid
                for item in prepared:
                    key = (self.environment, game_id, snapshot_id, _identity(item))
                    selection_id = sha256(_json(key).encode()).hexdigest()
                    stored = item | {
                        "id": selection_id, "combination_id": selection_id, "game_id": game_id,
                        "environment": self.environment, "created_at": _stamp(now), "cutoff_at": cutoff,
                        "scheduled_tipoff_at": proposed_tipoff,
                    }
                    connection.execute("INSERT INTO selections VALUES (?, ?, ?, ?)",
                                       (selection_id, snapshot_id, item["mode"], _json(stored)))
                connection.execute("UPDATE games SET lifecycle = 'final', snapshot_id = ?, reason = ? WHERE game_id = ?",
                                   (snapshot_id, reason, game_id))
                self._event(connection, game_id, now, "final", {"snapshot_id": snapshot_id, "state": state, "reason": reason})
                return self._snapshot(connection, snapshot_id)
        raise ValueError(error)

    def settle(self, game, box_revision, box_rows, *, evaluated_at=None):
        """Evaluate a verified final player's full game, including overtime, against an immutable snapshot."""
        if game.get("status") != "final":
            raise ValueError("Paper evaluation requires a verified final game")
        metadata = _normal(box_revision) if isinstance(box_revision, dict) else {"revision": box_revision}
        revision = metadata.get("revision")
        if revision is None or not str(revision).strip() or str(revision).startswith("schedule:"):
            raise ValueError("Paper evaluation requires an identifiable official box revision")
        revision = str(revision)
        if hasattr(box_rows, "to_dict"):
            box_rows = box_rows.to_dict("records")
        player_rows = {}
        game_id = str(game["game_id"])
        for player in box_rows:
            row = _normal(dict(player))
            player_id = _identifier(row["player_id"])
            if player_id in player_rows or str(row.get("game_id", game_id)) != game_id:
                raise ValueError("A verified final box must contain unique players from one game")
            if row.get("revision") is not None and str(row["revision"]) != revision:
                raise ValueError("A result uses a different official box revision")
            if row.get("team_id") is not None:
                row["team_id"] = _identifier(row["team_id"])
            player_rows[player_id] = row
        if not player_rows:
            raise ValueError("An official final must include verified player rows")
        with self._write() as connection:
            now = timestamp(self.now())
            evaluated = timestamp(evaluated_at) if evaluated_at is not None else now
            retrieved = metadata.get("retrieved_at")
            if evaluated > now or (retrieved and timestamp(retrieved) > evaluated):
                raise ValueError("An evaluation cannot predate its box or occur in the future")
            row = self._sync(connection, game, now)
            if row["status"] != "final" or not row["tipoff_at"] or evaluated <= timestamp(row["tipoff_at"]):
                raise ValueError("There is no verified final observation of this game yet")
            if row["snapshot_id"] is None:
                return 0
            snapshot = self._snapshot(connection, row["snapshot_id"])
            if row["actual_tipoff_at"] and timestamp(snapshot["created_at"]) >= timestamp(row["actual_tipoff_at"]):
                return 0
            latest = connection.execute(
                """SELECT provenance FROM batches WHERE snapshot_id = ? AND revision NOT LIKE 'schedule:%'
                   ORDER BY id DESC LIMIT 1""", (row["snapshot_id"],),
            ).fetchone()
            prior_retrieval = json.loads(latest["provenance"]).get("retrieved_at") if latest else None
            if retrieved and prior_retrieval and timestamp(retrieved) < timestamp(prior_retrieval):
                return 0
            count = self._append(connection, row["snapshot_id"], revision, evaluated, metadata, player_rows, self.environment)
            if count:
                self._event(connection, game_id, now, "evaluation", {"revision": revision, "evaluated": count})
            return count

    def games(self, game_id=None):
        where, values = ("WHERE game_id = ?", (str(game_id),)) if game_id is not None else ("", ())
        return [self._expand_game(row) for row in self._query(
            f"SELECT * FROM games {where} ORDER BY tipoff_at, game_id", values)]

    def pending_game_ids(self):
        return [row["game_id"] for row in self._query(
            """SELECT DISTINCT w.game_id FROM games g JOIN snapshots w ON w.id = g.snapshot_id
               JOIN selections s ON s.snapshot_id = w.id
               LEFT JOIN batches b ON b.id = (SELECT MAX(id) FROM batches WHERE snapshot_id = w.id)
               LEFT JOIN outcomes o ON o.batch_id = b.id AND o.selection_id = s.id
               WHERE b.id IS NULL OR json_extract(o.result, '$.status') = 'unresolved' ORDER BY w.game_id""")]

    def latest_evaluated_revisions(self):
        rows = self._query(
            """SELECT g.game_id, b.revision FROM games g JOIN batches b ON b.snapshot_id = g.snapshot_id
               WHERE b.revision NOT LIKE 'schedule:%' AND b.id = (
               SELECT MAX(id) FROM batches WHERE snapshot_id = g.snapshot_id AND revision NOT LIKE 'schedule:%')""")
        return {row["game_id"]: row["revision"] for row in rows}

    def audit(self, game_id=None):
        where, values = ("WHERE e.game_id = ?", (str(game_id),)) if game_id is not None else ("", ())
        rows = self._query(f"SELECT e.* FROM events e {where} ORDER BY e.id", values)
        for row in rows:
            row["details"] = json.loads(row["details"])
        snapshots = {row["id"]: json.loads(row["audit"]) for row in self._query("SELECT id, audit FROM snapshots")}
        for row in rows:
            if row["kind"] == "final":
                row["details"]["analysis"] = snapshots[row["details"]["snapshot_id"]]
        return rows

    def records(self, game_id=None, mode=None, *, history=False):
        if mode is not None and mode not in MODES:
            raise ValueError("Unknown paper-testing mode")
        clauses, parameters = [], []
        if game_id is not None:
            clauses.append("w.game_id = ?")
            parameters.append(str(game_id))
        if mode is not None:
            clauses.append("s.mode = ?")
            parameters.append(mode)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        batch = "" if history else "AND b.id = (SELECT MAX(id) FROM batches WHERE snapshot_id = w.id)"
        rows = self._query(
            f"""SELECT w.id AS snapshot_id, s.selection, g.lifecycle, g.status AS game_status,
                g.locked_at, w.deadline, b.revision AS box_revision, b.evaluated_at,
                b.provenance AS evaluation_provenance, o.result
                FROM selections s JOIN snapshots w ON w.id = s.snapshot_id JOIN games g ON g.game_id = w.game_id
                LEFT JOIN batches b ON b.snapshot_id = w.id {batch}
                LEFT JOIN outcomes o ON o.batch_id = b.id AND o.selection_id = s.id
                {where} ORDER BY w.id, s.id, b.id""", parameters)
        records = []
        for row in rows:
            selection = json.loads(row.pop("selection"))
            result = json.loads(row.pop("result") or "{}")
            provenance = row.pop("evaluation_provenance")
            records.append(selection | row | result | {
                "evaluation_provenance": json.loads(provenance) if provenance else None,
                "evaluation_status": result.get("status", "awaiting_result"),
                "validation_status": selection.get("validation_status", selection.get("status")),
                "settlement_status": result.get("settlement_status", "pending"),
                "genuine_prospective": self.environment == "production" and result.get("reason") != "prediction_after_actual_tipoff",
            })
        return records

    def summary(self, mode="paper", *, game_id=None, group_by=None, include_breakdowns=False):
        rows = self.records(game_id=game_id, mode=mode)
        if group_by is not None:
            return _breakdown(rows, group_by)
        game_rows = self.games(game_id)
        result = _summary(rows) | {
            "environment": self.environment, "mode": mode,
            "coverage": {
                "tracked_games": len(game_rows), "games_with_selection": len({row["game_id"] for row in rows}),
                "scheduled_or_played_games": sum(game["status"] in {"scheduled", "in_progress", "final"}
                                                  for game in game_rows),
                "games_with_final_snapshot": sum(game["snapshot_id"] is not None for game in game_rows),
                "missed_games": sum(game["lifecycle"] == "missed" for game in game_rows),
            },
        }
        if include_breakdowns:
            result["breakdowns"] = {group: _breakdown(rows, group) for group in GROUPS}
        return result

    def paired_evidence(self, candidate_version, champion_version, *, mode=None):
        """Match pregame candidate and champion probabilities from the same immutable cutoff."""
        if self.environment != "production":
            return []
        pairs = {}
        for row in self.records(mode=mode):
            if row["model_version"] not in {candidate_version, champion_version} or row.get("joint_hit") is None:
                continue
            key = row["snapshot_id"], row["player_id"], _leg_key(row["legs"])
            versions = pairs.setdefault(key, {})
            previous = versions.get(row["model_version"])
            if previous is None or row["mode"] == "paper":
                versions[row["model_version"]] = row
        results = []
        for versions in pairs.values():
            candidate, champion = versions.get(candidate_version), versions.get(champion_version)
            if candidate and champion and candidate["joint_hit"] == champion["joint_hit"]:
                results.append({
                    "game_id": candidate["game_id"], "player_id": candidate["player_id"],
                    "scheduled_tipoff_at": candidate["scheduled_tipoff_at"],
                    "cutoff_at": candidate["cutoff_at"], "legs": candidate["legs"], "outcome": candidate["joint_hit"],
                    "candidate_probability": candidate["probability"], "champion_probability": champion["probability"],
                })
        return results


def _average(values):
    return sum(values) / len(values) if values else None


def _confidence(scored):
    """Game-clustered interval for the observed hit fraction."""
    game_counts = {}
    for row in scored:
        group = game_counts.setdefault(row["game_id"], [0, 0])
        group[0] += row["joint_hit"]
        group[1] += 1
    games = len(game_counts)
    if games < 10:
        return None
    observed = sum(total for total, _ in game_counts.values()) / len(scored)
    if observed in {0, 1}:
        return None
    variance = sum((total - observed * count) ** 2 for total, count in game_counts.values())
    standard_error = math.sqrt(variance * games / (games - 1)) / len(scored)
    return [max(0, observed - 1.96 * standard_error), min(1, observed + 1.96 * standard_error)]


def _probability_range(probability):
    bucket = min(9, int(10 * probability))
    return f"{bucket / 10:.1f}–{(bucket + 1) / 10:.1f}"


def _calibration(scored):
    bins = {}
    for row in scored:
        bins.setdefault(_probability_range(row["probability"]), []).append(row)
    return [{
        "probability_range": name, "sample_size": len(rows),
        "games": len({row["game_id"] for row in rows}),
        "mean_probability": _average([row["probability"] for row in rows]),
        "observed_rate": _average([row["joint_hit"] for row in rows]),
    } for name, rows in sorted(bins.items())]


def _summary(rows):
    scored = [row for row in rows if row.get("joint_hit") is not None]
    priced = [row for row in rows if row.get("paper_net_units") is not None]
    pending = sum(row["evaluation_status"] in {"awaiting_result", "unresolved"} for row in rows)
    baselines = {}
    for field in ("independence", "independent_probability", "independent_baseline_probability",
                  "historical_joint", "historical_joint_hit_rate", "phase3_joint"):
        matched = [row for row in scored if _probability(row.get(field))]
        if matched:
            baselines[field] = {"sample_size": len(matched),
                                "model_brier": _average([row["brier"] for row in matched]),
                                "baseline_brier": _average([(row[field] - row["joint_hit"]) ** 2 for row in matched])}
    return {
        "total_selections": len(rows), "evaluated_selections": len(rows) - pending, "pending_selections": pending,
        "successful_combinations": sum(row["evaluation_status"] == "won" for row in rows),
        "unsuccessful_combinations": sum(row["evaluation_status"] == "lost" for row in rows),
        "void_selections": sum(row["evaluation_status"] == "void" for row in rows),
        "push_outcomes": sum(row["evaluation_status"] == "push" for row in rows),
        "scored_selections": len(scored), "observed_joint_success_rate": _average([row["joint_hit"] for row in scored]),
        "average_predicted_probability": _average([row["probability"] for row in scored]),
        "average_selection_probability": _average([row["probability"] for row in rows]),
        "joint_brier_score": _average([row["brier"] for row in scored]),
        "joint_log_loss": _average([row["log_loss"] for row in scored]),
        "mean_probability_error": _average([row["probability_error"] for row in scored]),
        "calibration": _calibration(scored), "baseline_comparisons": baselines,
        "scored_game_clusters": len({row["game_id"] for row in scored}),
        "scored_player_game_clusters": len({(row["game_id"], row["player_id"]) for row in scored}),
        "observed_success_95_ci": _confidence(scored),
        "confidence_interval_method": "Game-clustered normal interval for nonconstant samples from at least 10 games",
        "priced_evaluations": len(priced),
        "theoretical_net_units": sum(row["paper_net_units"] for row in priced) if priced else None,
        "theoretical_return_per_unit": _average([row["paper_net_units"] for row in priced]),
    }


def _labels(row, group):
    if group == "leg_count":
        return [len(row["legs"])]
    if group == "statistic":
        return sorted({leg["stat"] for leg in row["legs"]})
    if group == "threshold":
        return sorted({f"{leg['stat']} {leg['operator']} {leg['threshold']:g}" for leg in row["legs"]})
    if group == "probability_range":
        return [_probability_range(row["probability"])]
    if group == "price_range":
        quote = row.get("quote")
        odds = quote.get("decimal_odds") if isinstance(quote, dict) and quote.get("verified_actual") is True else None
        if not isinstance(odds, Real) or isinstance(odds, bool) or odds <= 1:
            return ["unpriced"]
        return [next((label for maximum, label in ((2, "1–2"), (3, "2–3"), (5, "3–5")) if odds < maximum), "5+")]
    return [row.get(group) or "unknown"]


def _breakdown(rows, group):
    if group not in GROUPS:
        raise ValueError(f"Unsupported paper-testing grouping {group!r}")
    groups = {}
    for row in rows:
        for label in _labels(row, group):
            groups.setdefault(str(label), []).append(row)
    return {label: _summary(values) for label, values in sorted(groups.items())}
