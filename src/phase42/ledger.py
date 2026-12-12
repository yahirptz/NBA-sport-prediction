"""Immutable slate forecasts and append-only official result revisions."""
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from hashlib import sha256
import json
from math import isfinite, log
from numbers import Real
from pathlib import Path
import sqlite3

import pandas as pd

from src.phase1.storage import timestamp, utc_now
from src.phase2.ledger import _normal
from src.phase42.slate import SlateLeg, _identity, combination_groups, combination_issues, player_value, team_value
from src.phase43.odds import odds_band, paper_unit_return

MODES = {"individual", "shadow", "paper"}
ENVIRONMENTS = {"production", "simulation"}
STATUSES = {"scheduled", "in_progress", "final", "canceled", "postponed", "unknown"}
TERMINAL = {"won", "lost", "push", "void"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS slate_meta (environment TEXT NOT NULL PRIMARY KEY);
CREATE TABLE IF NOT EXISTS slate_games (
    game_id TEXT PRIMARY KEY, known_at TEXT NOT NULL, status TEXT NOT NULL, game TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS slate_selections (
    id TEXT PRIMARY KEY, mode TEXT NOT NULL CHECK(mode IN ('individual','shadow','paper')),
    created_at TEXT NOT NULL, cutoff_at TEXT NOT NULL, lock_at TEXT NOT NULL, forecast TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS slate_legs (
    selection_id TEXT NOT NULL REFERENCES slate_selections(id), ordinal INTEGER NOT NULL,
    game_id TEXT NOT NULL, tipoff_at TEXT NOT NULL, leg TEXT NOT NULL, PRIMARY KEY(selection_id, ordinal)
);
CREATE TABLE IF NOT EXISTS slate_results (
    id INTEGER PRIMARY KEY, game_id TEXT NOT NULL, revision TEXT NOT NULL, source_at TEXT NOT NULL,
    observed_at TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('official','schedule')),
    UNIQUE(game_id, revision, kind)
);
CREATE TABLE IF NOT EXISTS slate_leg_results (
    selection_id TEXT NOT NULL, ordinal INTEGER NOT NULL, batch_id INTEGER NOT NULL REFERENCES slate_results(id),
    outcome TEXT NOT NULL, PRIMARY KEY(selection_id, ordinal, batch_id),
    FOREIGN KEY(selection_id, ordinal) REFERENCES slate_legs(selection_id, ordinal)
);
CREATE INDEX IF NOT EXISTS slate_legs_game ON slate_legs(game_id, selection_id);
CREATE INDEX IF NOT EXISTS slate_results_game ON slate_results(game_id, kind, source_at);
"""


def _json(value):
    return json.dumps(_normal(value), allow_nan=False, sort_keys=True, separators=(",", ":"))


def _stamp(value):
    return timestamp(value).isoformat(timespec="microseconds")


def _probability(value):
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("A saved prediction requires a finite probability between zero and one")
    return float(value)


def _game(game, now):
    row = _normal(dict(game))
    game_id = str(row.get("game_id") or "").strip()
    status = row.get("status")
    if not game_id or status not in STATUSES:
        raise ValueError("An observed NBA game and recognized status are required")
    date = row.get("tipoff_at", row.get("scheduled_tipoff_at"))
    home_id, away_id = _identity(row["home_team_id"]), _identity(row["away_team_id"])
    if home_id == away_id:
        raise ValueError("A game must have different participating teams")
    row |= {"game_id": game_id, "home_team_id": home_id, "away_team_id": away_id, "tipoff_at": _stamp(date) if date else None}
    for key in ("actual_tipoff_at", "retrieved_at"):
        if row.get(key):
            if timestamp(row[key]) > now:
                raise ValueError("A game observation cannot be dated in the future")
            row[key] = _stamp(row[key])
    return row


def _mapping(games):
    if isinstance(games, dict):
        games = [games] if "game_id" in games else games.values()
    return {str(row["game_id"]): row for row in games}


def _score(frame, game):
    ids = game["home_team_id"], game["away_team_id"]
    if frame:
        teams = {_identity(row["team_id"]): row.get("pts") for row in frame}
        if len(teams) != len(frame) or set(teams) != set(ids):
            raise ValueError("Official team boxes must identify exactly the game's two teams")
        data = [teams[key] for key in ids]
    else:
        data = [game.get("home_score"), game.get("away_score")]
    if not all(isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
               and value >= 0 and int(value) == value for value in data) or data[0] == data[1]:
        return None
    return int(data[0]), int(data[1])


def _result(leg, players, score, game):
    if leg.market_type == "player_prop":
        row = players.get(leg.player_id)
        if row is None or leg.team_id is not None and row.get("team_id") != leg.team_id:
            return {"status": "pending", "reason": "verified_player_box_unavailable"}
        if row.get("played") is False:
            return {"status": "void", "reason": "verified_non_participation"}
        if row.get("played") is not True and not (row.get("minutes") or 0) > 0:
            return {"status": "pending", "reason": "verified_participation_unavailable"}
        value = player_value(leg.stat, row)
    else:
        value = team_value(leg, *score, game["home_team_id"], game["away_team_id"]) if score else None
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value):
        return {"status": "pending", "reason": "verified_statistic_unavailable"}
    win, push = leg.masks(value)
    return {"status": "won" if bool(win) else "push" if bool(push) else "lost", "actual_value": float(value)}


def _schedule_reason(row, game):
    if game["status"] in {"canceled", "postponed"}:
        return game["status"]
    revised = game["tipoff_at"]
    original = row["tipoff_at"]
    if revised and revised != original and (timestamp(revised).tz_convert("America/New_York").date()
                                             != timestamp(original).tz_convert("America/New_York").date()):
        return "rescheduled_to_another_game_day"
    actual = game.get("actual_tipoff_at")
    if actual and actual <= row["created_at"]:
        return "actual_tipoff_preceded_capture"
    return None


class SlateLedger:
    """Persist one immutable selection and independent official outcomes for every leg."""

    def __init__(self, root, *, environment="production", now=utc_now):
        if environment not in ENVIRONMENTS:
            raise ValueError("Invalid slate ledger environment")
        self.path = Path(root) / "phase42" / ("slate.sqlite3" if environment == "production" else "simulation-slate.sqlite3")
        self.environment = environment
        self.now = now

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def _write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.executescript(SCHEMA)
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("INSERT OR IGNORE INTO slate_meta VALUES (?)", (self.environment,))
            if [row[0] for row in connection.execute("SELECT environment FROM slate_meta")] != [self.environment]:
                raise ValueError("Slate ledger environment does not match its metadata")
            yield connection

    def _read(self, query, parameters=()):
        if not self.path.is_file():
            return []
        with closing(self._connect()) as connection:
            if connection.execute("SELECT 1 FROM sqlite_schema WHERE name='slate_meta'").fetchone() is None:
                return []
            if [row[0] for row in connection.execute("SELECT environment FROM slate_meta")] != [self.environment]:
                raise ValueError("Slate ledger environment does not match its metadata")
            return connection.execute(query, parameters).fetchall()

    @staticmethod
    def _track(connection, supplied, now):
        game = _game(supplied, now)
        identity = game["game_id"]
        known = game.get("retrieved_at") or _stamp(now)
        retained = connection.execute("SELECT known_at, status, game FROM slate_games WHERE game_id=?", (identity,)).fetchone()
        if retained:
            existing = json.loads(retained["game"])
            terminal = retained["status"] in {"final", "canceled"} and game["status"] in {"scheduled", "in_progress", "unknown"}
            same_postponement = retained["status"] == "postponed" and game["status"] == "scheduled" and (
                existing["tipoff_at"] == game["tipoff_at"])
            if known < retained["known_at"] or terminal or same_postponement:
                return existing
        connection.execute("""INSERT INTO slate_games VALUES (?,?,?,?)
                           ON CONFLICT(game_id) DO UPDATE SET known_at=excluded.known_at, status=excluded.status, game=excluded.game""",
                           (identity, known, game["status"], _json(game)))
        return game

    @staticmethod
    def _legs(connection, game_id):
        return connection.execute("""SELECT l.*, s.created_at FROM slate_legs l JOIN slate_selections s ON s.id=l.selection_id
                                  WHERE l.game_id=? ORDER BY l.selection_id,l.ordinal""", (game_id,)).fetchall()

    @staticmethod
    def _batch(connection, game_id, revision, source_at, now, kind, outcomes):
        if not outcomes:
            return 0
        cursor = connection.execute("INSERT OR IGNORE INTO slate_results(game_id,revision,source_at,observed_at,kind) VALUES (?,?,?,?,?)",
                                    (game_id, revision, source_at, _stamp(now), kind))
        if not cursor.rowcount:
            return 0
        connection.executemany("INSERT INTO slate_leg_results VALUES (?,?,?,?)", (
            (row["selection_id"], row["ordinal"], cursor.lastrowid, _json(outcome)) for row, outcome in outcomes))
        return len(outcomes)

    def sync(self, games):
        """Observe schedule updates and record voided original occurrences separately."""
        if not (schedule := _mapping(games)):
            return 0
        with self._write() as connection:
            now = timestamp(self.now())
            count = 0
            tracked_ids = {row[0] for row in connection.execute("SELECT DISTINCT game_id FROM slate_legs")}
            for game_id in schedule.keys() & tracked_ids:
                supplied = schedule[game_id]
                game = self._track(connection, supplied, now)
                actual_tipoff = game.get("actual_tipoff_at")
                changed = [(row, {"status": "void", "reason": reason}) for row in self._legs(connection, game["game_id"])
                           if (reason := _schedule_reason(row, game))]
                version = sha256(repr((game["status"], game["tipoff_at"], actual_tipoff)).encode()).hexdigest()[:24]
                count += self._batch(connection, game["game_id"], version, game.get("retrieved_at") or _stamp(now),
                                     now, "schedule", changed)
        return count

    def save(self, games, analysis, *, mode="shadow", cutoff_at=None, selection_deadline=None):
        return self.save_many(games, (analysis,), mode=mode, cutoff_at=cutoff_at,
                              selection_deadline=selection_deadline)[0]

    def save_many(self, games, analyses, *, mode="shadow", cutoff_at=None, selection_deadline=None):
        """Atomically freeze predictions before the earliest included game begins."""
        if mode not in MODES:
            raise ValueError("An individual, shadow, or paper prediction mode is required")
        if not (analyses := list(analyses)):
            return []
        provided = _mapping(games)
        results = []
        with self._write() as connection:
            now = timestamp(self.now())
            captured = _stamp(now)
            tracked = {}
            for analysis in analyses:
                if analysis.get("environment") == "simulation" and self.environment == "production":
                    raise ValueError("Synthetic forecasts cannot enter the production slate ledger")
                if mode == "paper" and analysis.get("validation_status") != "champion":
                    raise ValueError("Experimental combinations belong in shadow evaluation")
                legs = [SlateLeg.parse(row) for row in analysis["legs"]]
                if mode == "individual" and len(legs) != 1 or mode != "individual" and not 2 <= len(legs) <= 5:
                    raise ValueError("Save one individual condition or a two-to-five-condition combination")
                identity_set = {leg.game_id for leg in legs}
                if not identity_set <= provided.keys():
                    raise ValueError("Each leg must have an observed pregame schedule")
                for key in identity_set - tracked.keys():
                    tracked[key] = self._track(connection, provided[key], now)
                forecast = _normal(dict(analysis))
                cutoff = _stamp(cutoff_at or analysis.get("cutoff_at") or now)
                if cutoff > captured:
                    raise ValueError("A prediction cutoff cannot be in the future")
                if any(not tracked[key]["tipoff_at"] for key in identity_set):
                    raise ValueError("A stored prediction requires a scheduled tipoff for every leg")
                deadline = min(tracked[key]["tipoff_at"] for key in identity_set)
                if selection_deadline is not None:
                    deadline = min(deadline, _stamp(selection_deadline))
                scheduled = tuple(sorted((key, tracked[key]["tipoff_at"]) for key in identity_set))
                identity = sha256(_json((mode, analysis.get("model_version"), scheduled,
                                         sorted(leg.leg_id for leg in legs))).encode()).hexdigest()
                existing = connection.execute("SELECT forecast FROM slate_selections WHERE id=?", (identity,)).fetchone()
                if existing:
                    results.append(json.loads(existing["forecast"]))
                    continue
                if captured >= deadline or any(tracked[key]["status"] != "scheduled" or tracked[key].get("actual_tipoff_at")
                                               for key in identity_set):
                    raise ValueError("All predictions must be saved before the earliest included tipoff and configured deadline")
                if mode != "individual" and (issues := combination_issues(legs, tracked)):
                    raise ValueError(issues[0])
                rows = []
                for leg, extra in zip(legs, analysis["legs"], strict=True):
                    identity_check = tracked[leg.game_id]
                    if leg.team_id is not None and leg.team_id not in (identity_check["home_team_id"], identity_check["away_team_id"]):
                        raise ValueError("A saved condition must refer to a participating team")
                    extra = _normal(dict(extra)) if isinstance(extra, dict) else {}
                    data_cutoff = _stamp(extra.get("data_cutoff") or cutoff)
                    prediction_at = _stamp(extra.get("prediction_timestamp") or data_cutoff)
                    if data_cutoff > cutoff or prediction_at > captured:
                        raise ValueError("A prediction cannot use leg evidence from a later snapshot")
                    rows.append(extra | leg.to_dict() | {"data_cutoff": data_cutoff, "prediction_timestamp": prediction_at,
                                                        "tipoff_at": tracked[leg.game_id]["tipoff_at"],
                                                        "probability": _probability(extra.get("probability", analysis.get("probability"))),
                                                        "push_probability": _probability(extra.get("push_probability", 0))})
                probability = _probability(analysis.get("probability", analysis.get("joint_probability")))
                if probability > min(leg["probability"] for leg in rows) + 1e-12:
                    raise ValueError("A joint probability cannot exceed an included leg probability")
                scope, category = combination_groups(rows)
                forecast |= {"id": identity, "selection_id": identity, "created_at": captured, "cutoff_at": cutoff,
                             "lock_at": deadline, "mode": mode, "environment": self.environment,
                             "validation_status": analysis.get("validation_status", "shadow"),
                             "scope": scope, "market_group": category, "legs": rows, "probability": probability,
                             "joint_probability": probability, "game_ids": sorted(identity_set)}
                connection.execute("INSERT INTO slate_selections VALUES (?,?,?,?,?,?)",
                                   (identity, mode, captured, cutoff, deadline, _json(forecast)))
                connection.executemany("INSERT INTO slate_legs VALUES (?,?,?,?,?)", (
                    (identity, index, row["game_id"], row["tipoff_at"], _json(row)) for index, row in enumerate(rows)))
                results.append(forecast)
        return results

    def settle(self, game, revision, *, players=(), teams=(), observed_at=None):
        """Apply one verified revision of a final, independent of other games."""
        if not revision or not str(revision).strip():
            raise ValueError("Settlement requires a verified official box revision")
        if isinstance(players, pd.DataFrame):
            players = players.to_dict("records")
        if isinstance(teams, pd.DataFrame):
            teams = teams.to_dict("records")
        players, teams = list(players), list(teams)
        now = timestamp(self.now())
        source_at = _stamp(observed_at or now)
        with self._write() as connection:
            actual = self._track(connection, game, now)
            identity = actual["game_id"]
            tipoff = actual.get("actual_tipoff_at") or actual.get("tipoff_at")
            if actual["status"] != "final" or tipoff is None or not tipoff <= source_at <= _stamp(now):
                raise ValueError("Only an observed, completed official NBA game can settle a condition")
            rows = self._legs(connection, identity)
            if not rows:
                return 0
            latest = connection.execute("SELECT MAX(source_at) FROM slate_results WHERE game_id=? AND kind='official'",
                                        (identity,)).fetchone()[0]
            if latest and source_at < latest:
                return 0
            if any(row.get("game_id") is not None and str(row["game_id"]) != identity
                   or row.get("revision") is not None and str(row["revision"]) != str(revision)
                   for row in (*players, *teams)):
                raise ValueError("Official boxes must refer to the supplied game and revision")
            official = {_identity(row["player_id"]): _normal(row) for row in players}
            if len(official) != len(players):
                raise ValueError("Official player boxes cannot contain duplicate player IDs")
            for row in official.values():
                if row.get("team_id") is not None:
                    row["team_id"] = _identity(row["team_id"])
            score = _score([_normal(row) for row in teams], actual)
            voided = {(item["selection_id"], item["ordinal"]) for item in connection.execute("""
                SELECT lr.selection_id, lr.ordinal FROM slate_leg_results lr JOIN slate_results r ON r.id=lr.batch_id
                WHERE r.game_id=? AND r.kind='schedule' AND json_extract(lr.outcome,'$.status')='void'
            """, (identity,))}
            outcomes = []
            for row in rows:
                if (row["selection_id"], row["ordinal"]) in voided:
                    continue
                if reason := _schedule_reason(row, actual):
                    result = {"status": "void", "reason": reason}
                else:
                    result = _result(SlateLeg.parse(json.loads(row["leg"])), official, score, actual)
                outcomes.append((row, result))
            return self._batch(connection, identity, str(revision), source_at, now, "official", outcomes)

    def evaluated_revisions(self):
        rows = self._read("""SELECT game_id, revision FROM (SELECT game_id,revision,ROW_NUMBER() OVER (
                            PARTITION BY game_id ORDER BY source_at DESC,id DESC) AS n FROM slate_results WHERE kind='official') WHERE n=1""")
        return {row["game_id"]: row["revision"] for row in rows}

    def pending_games(self):
        rows = self._read("""SELECT DISTINCT l.game_id FROM slate_legs l
                            LEFT JOIN slate_leg_results lr ON lr.selection_id=l.selection_id AND lr.ordinal=l.ordinal
                               AND lr.batch_id=(SELECT MAX(lr2.batch_id) FROM slate_leg_results lr2
                                                WHERE lr2.selection_id=l.selection_id AND lr2.ordinal=l.ordinal)
                            WHERE lr.outcome IS NULL OR json_extract(lr.outcome,'$.status')='pending'""")
        return {row["game_id"] for row in rows}

    def records(self, game_id=None, mode=None, *, history=False, limit=None):
        if mode is not None and mode not in MODES:
            raise ValueError("Unknown slate prediction mode")
        filters, params = [], []
        if game_id is not None:
            filters.append("EXISTS(SELECT 1 FROM slate_legs g WHERE g.selection_id=s.id AND g.game_id=?)")
            params.append(str(game_id))
        if mode is not None:
            filters.append("s.mode=?")
            params.append(mode)
        where = f"WHERE {' AND '.join(filters)}" if filters else ""
        if limit is not None:
            if type(limit) is not int or limit < 1:
                raise ValueError("The record limit must be a positive integer")
            params.append(limit)
        cap = "LIMIT ?" if limit is not None else ""
        latest = "" if history else """AND lr.batch_id=(SELECT MAX(lr2.batch_id) FROM slate_leg_results lr2
                                                 WHERE lr2.selection_id=l.selection_id AND lr2.ordinal=l.ordinal)"""
        files = self._read(f"""SELECT s.id, s.forecast, l.ordinal, r.revision, r.kind, r.observed_at, lr.outcome
                              FROM (SELECT s.* FROM slate_selections s {where} ORDER BY created_at DESC,id {cap}) s
                              JOIN slate_legs l ON l.selection_id=s.id
                              LEFT JOIN slate_leg_results lr ON lr.selection_id=l.selection_id AND lr.ordinal=l.ordinal {latest}
                              LEFT JOIN slate_results r ON r.id=lr.batch_id
                              ORDER BY s.created_at DESC, s.id, l.ordinal, r.id""", params)
        selections = {}
        revisions = defaultdict(list)
        for item in files:
            identity = item["id"]
            if identity not in selections:
                selections[identity] = json.loads(item["forecast"])
            if item["outcome"]:
                revisions[(identity, item["ordinal"])].append(json.loads(item["outcome"]) | {
                    "revision": item["revision"], "source": item["kind"], "observed_at": item["observed_at"]})
        for identity, record in selections.items():
            for index, leg in enumerate(record["legs"]):
                entries = revisions[(identity, index)]
                leg.update(entries[-1] if entries else {"status": "pending"})
                if history:
                    leg["result_history"] = entries
            record.update(_combined_result(record))
        return list(selections.values())

    def summary(self, mode=None):
        records = self.records(mode=mode)
        groups = defaultdict(list)
        for row in records:
            for name, value in (("scope", row["scope"]), ("market_group", row["market_group"]), ("length", len(row["legs"]))):
                groups[f"{name}:{value}"].append(row)
            for stat in {leg["stat"] for leg in row["legs"]}:
                groups[f"stat:{stat}"].append(row)
            for dependence in {game.get("dependence") for game in row.get("per_game", ())} - {None}:
                groups[f"dependence:{dependence}"].append(row)
            market = row.get("market_assessment") or {}
            if band := odds_band(market):
                groups[f"verified_odds:{band}"].append(row)
        return _metrics(records) | {"environment": self.environment, "groups": {key: _metrics(group) for key, group in groups.items()}}


def _combined_result(record):
    states = {leg["status"] for leg in record["legs"]}
    if "pending" in states:
        state = "pending" if len(states) == 1 else "partial"
    elif "lost" in states:
        state = "lost"
    elif "void" in states:
        state = "void"
    elif "push" in states:
        state = "push"
    else:
        state = "won"
    outcome = int(state == "won") if state in TERMINAL and "void" not in states else None
    return_value = paper_unit_return(record, states)
    return {"status": state, "joint_hit": outcome, "completed_legs": sum(leg["status"] in TERMINAL for leg in record["legs"]),
            "market_settlement": "verified" if return_value is not None else "unverified" if state in TERMINAL else "pending",
            "paper_unit_return": return_value}


def _metrics(records):
    statuses = Counter(record["status"] for record in records)
    scored = [(row["probability"], row["joint_hit"]) for row in records if row["joint_hit"] is not None]
    n = len(scored)
    returns = [row["paper_unit_return"] for row in records if row.get("paper_unit_return") is not None]
    bins = []
    for lower in range(0, 100, 10):
        bucket = [(p, actual) for p, actual in scored if min(int(p * 100), 99) // 10 * 10 == lower]
        if bucket:
            bins.append({"range": f"{lower}–{lower+10}%", "n": len(bucket),
                         "mean_probability": sum(p for p, _ in bucket) / len(bucket),
                         "observed_rate": sum(y for _, y in bucket) / len(bucket)})
    return {"selections": len(records), "statuses": dict(statuses), "scored": n, "calibration": bins,
            "mean_probability": sum(p for p, _ in scored) / n if n else None,
            "observed_rate": sum(y for _, y in scored) / n if n else None,
            "expected_calibration_error": sum(bucket["n"] * abs(bucket["mean_probability"] - bucket["observed_rate"])
                                              for bucket in bins) / n if n else None,
            "verified_paper_returns": len(returns), "paper_return_per_unit": sum(returns) / len(returns) if returns else None,
            "brier": sum((p - y)**2 for p, y in scored) / n if n else None,
            "log_loss": -sum(log(max(1e-15, p if y else 1 - p)) for p, y in scored) / n if n else None}
