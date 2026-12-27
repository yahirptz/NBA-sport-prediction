"""Freeze research predictions alongside an existing official production snapshot."""
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import timedelta
import json
import logging
from math import isfinite
from numbers import Real
from pathlib import Path
import sqlite3

from src.phase1.storage import atomic_bytes, timestamp, utc_now
from src.phase2.ledger import _digest, _json
from src.phase44.audit import _paired_brier
from src.phase44.calibration import ProbabilityCalibrator, calibration_diagnostics, fit_calibrator
from src.phase5.settlement import _visible, _void_reason
from src.phase63.pregame import VARIANT as OPPORTUNITY_VARIANT
from src.phase64.pregame import RECIPE as PREGAME_PAYLOAD, VARIANT as PERIOD_SPECIALIST


RECIPE = "phase62-prospective-statistical-shadows-v1"
LOG = logging.getLogger(__name__)
SCHEMA = """
CREATE TABLE IF NOT EXISTS captures (
    id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL,
    snapshot_id INTEGER NOT NULL,
    captured_at TEXT NOT NULL,
    game_date TEXT NOT NULL,
    schedule TEXT NOT NULL,
    records TEXT NOT NULL,
    UNIQUE(game_id,snapshot_id)
);
CREATE TABLE IF NOT EXISTS grades (
    id INTEGER PRIMARY KEY,
    capture_id INTEGER NOT NULL REFERENCES captures(id),
    revision TEXT NOT NULL,
    evaluated_at TEXT NOT NULL,
    results TEXT NOT NULL,
    UNIQUE(capture_id,revision)
);
CREATE INDEX IF NOT EXISTS grades_capture ON grades(capture_id,evaluated_at,id);
CREATE TABLE IF NOT EXISTS challenger_captures (
    capture_id INTEGER NOT NULL REFERENCES captures(id),
    edition TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (capture_id, edition)
);
"""
MIN_NEW_CALIBRATION_ROWS = 80
MIN_CALIBRATION_ROWS = 300
MIN_CALIBRATION_DATES = 10
MAX_PLAYERS_PER_TEAM = 3
SCHEDULE = ("tipoff_at", "home_team_id", "away_team_id")


def _directory(root, environment):
    if environment not in {"production", "simulation"}:
        raise ValueError("Use a supported forecast environment")
    return Path(root) / "phase62" / environment


def _stamp(value):
    return timestamp(value).isoformat(timespec="microseconds")


def _is_probability(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and 0 <= value <= 1


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _write_json(path, value):
    atomic_bytes(path, (_json(value, canonical=True) + "\n").encode())


class _Archive:
    def __init__(self, root, environment):
        self.directory = _directory(root, environment)
        self.path = self.directory / "shadows.sqlite3"

    @contextmanager
    def write(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            yield db

    def read(self, sql, params=()):
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
            db.row_factory = sqlite3.Row
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='captures'").fetchone():
                return []
            return [dict(row) for row in db.execute(sql, params)]

    def captures(self, at):
        core = self.read("""SELECT c.*, g.results, g.revision, g.evaluated_at
            FROM captures c LEFT JOIN grades g ON g.id=(
                SELECT id FROM grades WHERE capture_id=c.id AND evaluated_at<=? ORDER BY id DESC LIMIT 1)
            WHERE c.captured_at<=? ORDER BY c.game_date,c.id""", (at, at))
        if not core or not self.read("SELECT 1 FROM sqlite_master WHERE name='challenger_captures'"):
            return core
        extras = self.read("SELECT capture_id, edition, payload FROM challenger_captures WHERE captured_at<=?", (at,))
        by_id = defaultdict(dict)
        additions = defaultdict(list)
        for row in extras:
            payload = json.loads(row["payload"])
            if row["edition"] == PERIOD_SPECIALIST and payload.get("schema") == PREGAME_PAYLOAD:
                additions[row["capture_id"]].extend(payload["records"])
                payload = payload["variants"]
            for key, estimate in payload.items():
                by_id[row["capture_id"]].setdefault(key, {})[row["edition"]] = estimate
        for capture in core:
            predictions = by_id.get(capture["id"], {})
            extra = additions.get(capture["id"], ())
            if not predictions and not extra:
                continue
            records = json.loads(capture["records"])
            for record in records:
                record["variants"].update(predictions.get(record["key"], {}))
            keys = {record["key"] for record in records}
            records.extend(row for row in extra if row["key"] not in keys)
            capture["records"] = _json(records)
        return core


def _calibration_key(row):
    return "|".join(map(str, (row["target"], float(row["threshold"]), row["operator"], row["model_version"])))


def _pregame_clocks(row):
    observed = timestamp(row["created_at"])
    cutoff = timestamp(row["cutoff_at"])
    scheduled = timestamp(row["scheduled_tipoff_at"])
    actual = timestamp(row["actual_tipoff_at"]) if row.get("actual_tipoff_at") else scheduled
    return cutoff <= observed < min(actual, scheduled)


def _information(row):
    freshness = row.get("freshness") or {}
    team = (freshness.get("teams") or {}).get(str(row["team_id"])) or {}
    if not team or team.get("injury_report_is_stale") or not team.get("injury_report_at"):
        injury = "missing_or_stale"
    elif row.get("availability") in {"missing", "uncertain", "unknown", None}:
        injury = "unconfirmed_player"
    else:
        injury = "known"
    lineup = "known" if team.get("lineup_at") and not team.get("lineup_is_stale") else "missing_or_stale"
    return {"availability": row.get("availability"), "pregame_injuries": injury, "pregame_lineups": lineup,
            "injury_report_at": team.get("injury_report_at"), "lineup_at": team.get("lineup_at"),
            "roster_at": team.get("roster_at"), "missing_inputs": row.get("missing_inputs") or [],
            "data_warnings": row.get("data_warnings") or []}


def _available(bank, row, day):
    return (bank.get("recipe") == RECIPE and bank.get("ready_at")
            and timestamp(bank["ready_at"]) <= timestamp(row["cutoff_at"])
            and bank.get("known_through", day) < day)


def _production_rows(rows, game, bank, now):
    forecasts = []
    for row in rows:
        if (row["kind"] != "model" or row["stage"] != "final" or not _pregame_clocks(row)
                or not _is_probability(row["probability"]) or timestamp(row["created_at"]) > now):
            continue
        game_date = str(game["game_date"])[:10]
        information = _information(row)
        original = {"probability": row["probability"], "version": row["model_version"], "label": row["model_name"],
                    "classification_cutoff": row["classification_cutoff"], "kind": "production"}
        variants = {}
        key = _calibration_key(row)
        calibrator = (bank.get("models") or {}).get(key)
        if calibrator and _available(calibrator, row, game_date):
            model = ProbabilityCalibrator(**calibrator["parameters"])
            estimate = float(model.apply([row["probability"]], model_version=row["model_version"],
                                         observation_dates=[game_date])[0])
            variants["platt"] = {"probability": estimate, "version": calibrator["version"]}
            is_uncertain = any(information[key] != "known" for key in ("pregame_injuries", "pregame_lineups"))
            if is_uncertain:
                adjusted = .75 * estimate + .25 * calibrator["prior"]
                variants["platt_missing_information_blend"] = {
                    "probability": adjusted, "version": f'{calibrator["version"]}:missing-blend-v1'}
        forecasts.append({"key": f'production:{row["prediction_id"]}', "period": "full_game", "market": row["target"],
                          "subject_id": row["player_id"], "team_id": row["team_id"], "operator": row["operator"],
                          "threshold": row["threshold"], "official_prediction_id": row["prediction_id"],
                          "feature_schema": row.get("feature_schema"), "production_cutoff": row["cutoff_at"],
                          "reference": original, "variants": variants, "information": information})
    return forecasts


def _recent_minutes(row):
    fields = row.get("features") or {}
    context = row.get("context_features") or {}
    for value in (context.get("projected_minutes"), fields.get("mean_minutes_10"), fields.get("mean_minutes_5")):
        if isinstance(value, Real) and isfinite(value):
            return float(value)
    return 0.


def _period_rows(rows, game, bank):
    from src.phase61.periods import MIN_SUBJECT

    if not rows or not _available(bank, rows[0], str(game["game_date"])[:10]):
        return []
    teams = [game["home_team_id"], game["away_team_id"]]
    ranked = {}
    for row in rows:
        if row["kind"] == "model" and row.get("eligibility") == "eligible":
            prior = ranked.get(row["player_id"])
            if prior is None or _recent_minutes(row) > _recent_minutes(prior):
                ranked[row["player_id"]] = row
    players = [row for team in teams for row in sorted((row for row in ranked.values() if row["team_id"] == team),
                                                       key=lambda row: (-_recent_minutes(row), row["player_id"])
                                                       )[:MAX_PLAYERS_PER_TEAM]]
    forecasts = []
    for key, fitted in bank["models"].items():
        period, market = key.split(":")
        population = fitted["population"]
        if market == "game_total":
            subjects = [(0, None, [fitted["subjects"].get(str(team), population) for team in teams])]
        elif market == "team_total":
            subjects = [(team, team, [fitted["subjects"].get(str(team), population)]) for team in teams]
        else:
            subjects = [(row["player_id"], row["team_id"], [fitted["subjects"].get(str(row["player_id"]), population)])
                        for row in players]
        for subject, team, estimates in subjects:
            if not any(estimate["subject_history"] >= MIN_SUBJECT for estimate in estimates):
                continue
            experimental = sum(estimate["probability"] for estimate in estimates) / len(estimates)
            expected = sum(estimate["expected"] for estimate in estimates) / len(estimates)
            candidate = {"probability": experimental, "expected": expected, "version": bank["version"]}
            reference = {"probability": population["probability"], "expected": population["expected"],
                         "version": bank["version"], "label": "Pooled same-period empirical comparator",
                         "kind": "research_baseline", "classification_cutoff": .5}
            forecasts.append({"key": f'{period}:{market}:{subject}', "period": period, "market": market,
                              "subject_id": subject, "team_id": team, "threshold": fitted["line"], "operator": ">=",
                              "production_cutoff": rows[0]["cutoff_at"], "reference": reference,
                              "variants": {"period_empirical": candidate},
                              "information": _information(ranked[subject]) if subject in ranked else {},
                              "subject_history": sum(estimate["subject_history"] for estimate in estimates)})
    return forecasts


class ShadowWorker:
    """Local shadow lane with precomputed banks and an append-only separate archive."""

    def __init__(self, settings, ledger, now=utc_now, *, opportunity=None, pregame=None):
        self.settings, self.ledger, self.now = settings, ledger, now
        self.archive = _Archive(settings.phase1.root, settings.environment)
        self._cached_banks = {}
        self._refresh_key = None
        self._period_day = None
        self.opportunity = opportunity
        self.pregame = pregame

    def _bank(self, name):
        path = self.archive.directory / f"{name}.json"
        try:
            modified = path.stat().st_mtime_ns
        except FileNotFoundError:
            return {}
        cached = self._cached_banks.get(name)
        if cached is None or cached[0] != modified:
            cached = modified, _read_json(path)
            self._cached_banks[name] = cached
        return cached[1]

    def capture(self, game, snapshot_id):
        """Read frozen odds and staged metadata only. No fitting or feed reads here."""
        now = timestamp(self.now())
        if not game or game.get("status") != "scheduled" or not game.get("tipoff_at"):
            return {"status": "ineligible_game", "rows": 0, "external_requests": 0}
        earliest = min(timestamp(game[key]) for key in ("tipoff_at", "actual_tipoff_at") if game.get(key))
        if now >= earliest:
            return {"status": "tipoff_elapsed", "rows": 0, "external_requests": 0}
        game_id = str(game["game_id"])
        if self.archive.read("SELECT id FROM captures WHERE game_id=? AND snapshot_id=?", (game_id, snapshot_id)):
            return {"status": "already_captured", "rows": 0, "external_requests": 0}
        rows = [row for row in self.ledger.predictions(game_id, official_only=True)
                if row["snapshot_id"] == snapshot_id and row["stage"] == "final" and row["kind"] == "model"
                and timestamp(row["scheduled_tipoff_at"]) == timestamp(game["tipoff_at"]) and _pregame_clocks(row)
                and timestamp(row["created_at"]) <= now]
        if not rows:
            return {"status": "no_official_final_rows", "rows": 0, "external_requests": 0}
        records = _production_rows(rows, game, self._bank("calibration"), now)
        if game_id.startswith("002"):
            records.extend(_period_rows(rows, game, self._bank("periods")))
        captured_at = timestamp(self.now())
        if captured_at >= earliest:
            return {"status": "tipoff_elapsed", "rows": 0, "external_requests": 0}
        with self.archive.write() as db:
            if timestamp(self.now()) >= earliest:
                return {"status": "tipoff_elapsed", "rows": 0, "external_requests": 0}
            inserted = db.execute("INSERT OR IGNORE INTO captures(game_id,snapshot_id,captured_at,game_date,schedule,records)"
                                  " VALUES(?,?,?,?,?,?)", (game_id, snapshot_id, _stamp(captured_at), str(game["game_date"])[:10],
                                                           _json({key: game[key] for key in SCHEDULE}), _json(records)))
            added, identity = inserted.rowcount, inserted.lastrowid
        if added and self.opportunity is not None and game_id.startswith("002"):
            self._capture_opportunity(game, snapshot_id, rows, records, identity, earliest)
        if added and self.pregame is not None and game_id.startswith("002"):
            self._capture_specialist(game, snapshot_id, rows, records, identity, earliest)
        return {"status": "captured" if added else "already_captured", "rows": len(records) if added else 0,
                "external_requests": 0}

    def _capture_opportunity(self, game, snapshot_id, rows, records, identity, deadline):
        if deadline - timestamp(self.now()) <= timedelta(seconds=20):
            return
        try:
            self.opportunity.attach(self.ledger, game, snapshot_id, rows, records)
            estimates = {row["key"]: row["variants"][OPPORTUNITY_VARIANT] for row in records
                         if OPPORTUNITY_VARIANT in row["variants"]}
            if estimates:
                self._save_challenger(identity, OPPORTUNITY_VARIANT, estimates, deadline)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error):
            LOG.exception("Could not archive the V6.3 opportunity challenger for %s", game["game_id"])

    def _capture_specialist(self, game, snapshot_id, rows, records, identity, deadline):
        if deadline - timestamp(self.now()) <= timedelta(seconds=20):
            return
        try:
            payload = self.pregame.capture(self.ledger, game, snapshot_id, rows, records)
            if payload.get("records") or payload.get("variants"):
                self._save_challenger(identity, PERIOD_SPECIALIST, payload, deadline)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error):
            LOG.exception("Could not archive the V6.4 period specialist for %s", game["game_id"])

    def _save_challenger(self, identity, edition, payload, deadline):
        if timestamp(self.now()) >= deadline:
            return
        with self.archive.write() as db:
            saved_at = timestamp(self.now())
            if saved_at < deadline:
                db.execute("INSERT OR IGNORE INTO challenger_captures(capture_id,edition,captured_at,payload) VALUES(?,?,?,?)",
                           (identity, edition, _stamp(saved_at), _json(payload)))

    def _calibrators(self, day, at, revisions):
        previous = self._bank("calibration")
        if previous.get("label_revision") == revisions and previous.get("evaluated_for_day") == day:
            return
        older = self.ledger.evaluations(official_only=True, model_only=True, since=(at - timedelta(days=365)).date())
        groups = defaultdict(list)
        for row in older:
            if (row["evaluation_status"] != "evaluated" or row["outcome"] not in (0, 1)
                    or not _is_probability(row["probability"]) or str(row["game_date"])[:10] >= day
                    or not row.get("evaluated_at") or timestamp(row["evaluated_at"]) > at or not _pregame_clocks(row)):
                continue
            groups[_calibration_key(row)].append(row)
        output = previous.get("models", {}).copy()
        diagnostics = {}
        for key, rows in groups.items():
            dates = [str(row["game_date"])[:10] for row in rows]
            diagnostics[key] = {"labeled_rows": len(rows), "dates": len(set(dates))}
            existing = output.get(key) or {}
            if existing and len(rows) - existing["parameters"]["rows"] < MIN_NEW_CALIBRATION_ROWS:
                continue
            if len(rows) < MIN_CALIBRATION_ROWS or len(set(dates)) < MIN_CALIBRATION_DATES:
                continue
            try:
                cal = fit_calibrator("platt", [row["probability"] for row in rows], [row["outcome"] for row in rows],
                                     dates, model_version=rows[0]["model_version"],
                                     min_rows=MIN_CALIBRATION_ROWS, min_dates=MIN_CALIBRATION_DATES)
            except ValueError:
                continue
            parameters = asdict(cal)
            output[key] = {"recipe": RECIPE, "ready_at": _stamp(max(at, timestamp(self.now()))),
                           "known_through": cal.trained_through, "parameters": parameters,
                           "version": _digest([RECIPE, key, parameters]),
                           "prior": sum(row["outcome"] for row in rows) / len(rows)}
        _write_json(self.archive.directory / "calibration.json",
                    {"recipe": RECIPE, "evaluated_for_day": day, "label_revision": revisions,
                     "models": output, "diagnostics": diagnostics})

    def _period_bank(self, view, day, at):
        from src.phase61.periods import LINES, PERIODS, fit_periods, verified_outcomes

        previous = self._bank("periods")
        if self._period_day == day or previous.get("evaluated_for_day") == day:
            return
        observed, coverage = (verified_outcomes(view, at=at, extended=True) if self.pregame is not None
                              else verified_outcomes(view, at=at))
        archived_markets = {market for lines in LINES.values() for market in lines}
        fit = observed.loc[observed.game_date.lt(day)] if not observed.empty else observed
        if self.pregame is not None and not fit.empty:
            fit = fit.loc[fit.market.isin(archived_markets)]
        source = _digest(fit[["game_id", "event_revision", "box_revision"]].drop_duplicates().to_dict("records")) if not fit.empty else None
        if source and previous.get("fit_source") == source:
            _write_json(self.archive.directory / "periods.json", previous | {"evaluated_for_day": day})
            self._period_day = day
            return observed
        models = {}
        for (period, market), estimator in fit_periods(fit).items():
            line = LINES[len(PERIODS[period])][market]
            models[f"{period}:{market}"] = {"line": line, "population": estimator.estimate(-1, line),
                                           "subjects": {str(key): estimator.estimate(key, line) for key in estimator.personal}}
        bank = {"recipe": RECIPE, "evaluated_for_day": day, "ready_at": _stamp(max(at, timestamp(self.now()))),
                "known_through": str(fit.game_date.max()) if not fit.empty else day, "coverage": coverage,
                "fit_source": source, "version": _digest([RECIPE, "periods", source]), "models": models}
        _write_json(self.archive.directory / "periods.json", bank)
        self._period_day = day
        return observed

    def refresh(self, view, now=None):
        """Advance grade receipts and stage future candidates on the report executor."""
        at = timestamp(now or self.now())
        day = at.tz_convert(self.settings.phase1.timezone).date().isoformat()
        revisions = self.ledger.official_evaluation_revisions()
        version = _digest(revisions)
        captures = self.archive.captures(_stamp(at))
        from src.phase42.advanced import TABLES

        tables = ("games", "box_versions", TABLES["events"])
        lineage = tuple(commit for commit in getattr(view, "commits", ())
                        if any((commit / f"{table}.parquet").is_file() for table in tables))
        key = (day, version, len(captures), lineage)
        if lineage and key == self._refresh_key:
            return {"recorded": 0, "external_requests": 0}
        recorded = self._grade(view, captures, revisions, at)
        self._calibrators(day, at, version)
        periods = self._period_bank(view, day, at)
        if self.opportunity is not None:
            try:
                self.opportunity.prepare(view, now=at, period_outcomes=periods)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error):
                LOG.exception("Could not stage the V6.3 opportunity bank")
        if self.pregame is not None:
            try:
                self.pregame.prepare(view, now=at, period_outcomes=periods)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error):
                LOG.exception("Could not stage the V6.4 pregame bank")
        self._refresh_key = key
        return {"recorded": recorded, "external_requests": 0}

    def _grade(self, view, captures, revisions, at):
        if not captures:
            return 0
        return _grade_captures(self.archive, self.ledger, view, captures, revisions, at)


def _grade_captures(archive, ledger, view, captures, revisions, at):
    from src.phase61.periods import verified_outcomes

    ids = {capture["game_id"] for capture in captures}
    schedules = {row["game_id"]: row for row in _visible(view, "games", ids, at)}
    revisions = {(row["game_id"], row["snapshot_id"]): row["box_revision"] for row in revisions}
    work = []
    period_games = set()
    extended = False
    for capture in captures:
        game = capture["game_id"]
        schedule = schedules.get(game)
        if not schedule:
            continue
        frozen_at = timestamp(capture["captured_at"])
        void = _void_reason(json.loads(capture["schedule"]), frozen_at, schedule)
        if not void and schedule["status"] != "final":
            continue
        records = json.loads(capture["records"])
        work.append((capture, void, records))
        if not void and any(row["period"] != "full_game" for row in records):
            period_games.add(game)
            extended |= any(row["period"] != "full_game" and row["market"] in {"fg3m", "pts_reb_ast"} for row in records)
    observed_periods = {}
    if period_games:
        frame, _ = (verified_outcomes(view, at=at, game_ids=period_games, extended=True) if extended
                    else verified_outcomes(view, at=at, game_ids=period_games))
        observed_periods = {(row.game_id, row.period, row.market, row.subject_id): row
                            for row in frame.itertuples(index=False)}
    writes = []
    finals = {}
    for capture, void, records in work:
        current = json.loads(capture["results"] or "{}")
        game = capture["game_id"]
        source_revision = revisions.get((game, capture["snapshot_id"]))
        if not void and source_revision and game not in finals:
            finals[game] = {row["prediction_id"]: row for row in ledger.evaluations(game, official_only=True, model_only=True)
                            if row.get("evaluated_at") and timestamp(row["evaluated_at"]) <= at
                            and row.get("box_revision") == source_revision}
        did_not_play = {row["player_id"]: row for row in finals.get(game, {}).values()
                        if row["evaluation_status"] == "void_nonparticipation"}
        new = current.copy()
        for forecast in records:
            key = forecast["key"]
            if void:
                new[key] = {"status": "void", "reason": void}
                continue
            if forecast["period"] == "full_game":
                row = finals.get(game, {}).get(forecast["official_prediction_id"])
                if (row and row["snapshot_id"] == capture["snapshot_id"]
                        and timestamp(row["evaluated_at"]) > timestamp(capture["captured_at"])):
                    if row["evaluation_status"] == "evaluated" and row["outcome"] in (0, 1):
                        new[key] = {"status": "settled", "actual": row["actual_value"], "outcome": row["outcome"],
                                    "box_revision": row["box_revision"], "observed_at": row["evaluated_at"]}
                    elif row["evaluation_status"] == "void_nonparticipation":
                        new[key] = {"status": "void", "reason": row.get("evaluation_reason") or "did_not_play",
                                    "box_revision": row["box_revision"], "observed_at": row["evaluated_at"]}
            else:
                row = observed_periods.get((game, forecast["period"], forecast["market"], forecast["subject_id"]))
                if row and timestamp(row.available_at) > timestamp(capture["captured_at"]):
                    new[key] = {"status": "settled", "actual": row.actual, "outcome": int(row.actual >= forecast["threshold"]),
                                "box_revision": row.box_revision, "event_revision": row.event_revision,
                                "observed_at": row.available_at}
                elif forecast["subject_id"] in did_not_play and forecast["market"] in {"pts", "reb", "ast", "fg3m", "pts_reb_ast"}:
                    row = did_not_play[forecast["subject_id"]]
                    new[key] = {"status": "void", "reason": row.get("evaluation_reason") or "did_not_play",
                                "box_revision": row["box_revision"], "observed_at": row["evaluated_at"]}
        if new != current:
            writes.append((capture["id"], _digest(new), _stamp(at), _json(new)))
    if not writes:
        return 0
    with archive.write() as db:
        recorded = 0
        for identity, revision, evaluated_at, results in writes:
            existing = db.execute("SELECT evaluated_at FROM grades WHERE capture_id=? ORDER BY id DESC LIMIT 1", (identity,)).fetchone()
            if not existing or existing[0] <= evaluated_at:
                recorded += db.execute("INSERT OR IGNORE INTO grades(capture_id,revision,evaluated_at,results) VALUES(?,?,?,?)",
                                       (identity, revision, evaluated_at, results)).rowcount
    return recorded


def _paired_scores(group):
    if not group:
        return {}
    actual = [row["outcome"] for row in group]
    reference = [row["reference"] for row in group]
    candidate = [row["candidate"] for row in group]
    comparable = (({"game_date": row["game_date"], "outcome": row["outcome"], "probability": row["reference"]},
                   {"probability": row["candidate"]}) for row in group)
    def diagnostics(probabilities):
        positives = sum(prob >= .5 for prob in probabilities)
        hits = sum(value == 1 and prob >= .5 for value, prob in zip(actual, probabilities, strict=True))
        return calibration_diagnostics(actual, probabilities) | {
            "precision": hits / positives if positives else None, "recall": hits / sum(actual) if sum(actual) else None}

    return {"reference": diagnostics(reference), "experimental": diagnostics(candidate),
            "paired_brier": _paired_brier(comparable, replicates=500, seed=62)}


def shadow_summary(root, environment="production", *, now=None):
    """Read known-as-of grades and compare both arms on identical verified outcomes."""
    archive = _Archive(root, environment)
    at = timestamp(now or utc_now())
    captures = archive.captures(_stamp(at))
    statuses, counts = Counter(), Counter()
    groups = defaultdict(list)
    group_counts = Counter()
    studies = {OPPORTUNITY_VARIANT: "v63", PERIOD_SPECIALIST: "v64"}
    study_games, study_status = defaultdict(set), defaultdict(Counter)
    matched = defaultdict(list)
    for capture in captures:
        results = json.loads(capture["results"] or "{}")
        for forecast in json.loads(capture["records"]):
            full = forecast["period"] == "full_game"
            counts["production_rows"] += full
            counts["period_rows"] += not full
            variants = forecast["variants"]
            if variants:
                counts["full_pairs" if full else "period_pairs"] += 1
            result = results.get(forecast["key"], {})
            status = result.get("status", "pending")
            statuses[status] += 1
            for challenger, estimate in variants.items():
                key = (forecast["period"], forecast["market"], forecast["operator"], float(forecast["threshold"]),
                       challenger, forecast["reference"]["kind"])
                group_counts[key] += 1
                if challenger in studies:
                    edition = studies[challenger]
                    study_games[edition].add(capture["game_id"])
                    study_status[edition][status] += 1
                    comparators = {"v62": variants.get("platt" if full else "period_empirical")}
                    if challenger == PERIOD_SPECIALIST:
                        comparators["v63"] = variants.get(OPPORTUNITY_VARIANT)
                    for name, prior in comparators.items():
                        if prior and status == "settled" and result.get("outcome") in (0, 1):
                            matched[key, name].append({"game_date": capture["game_date"], "outcome": result["outcome"],
                                                       "reference": prior["probability"], "candidate": estimate["probability"]})
                if status == "settled" and result.get("outcome") in (0, 1):
                    groups[key].append({"game_date": capture["game_date"], "game_id": capture["game_id"],
                                        "outcome": result["outcome"], "reference": forecast["reference"]["probability"],
                                        "candidate": estimate["probability"], "reference_version": forecast["reference"]["version"],
                                        "experimental_version": estimate["version"]})
    markets = []
    for key, eligible in sorted(group_counts.items()):
        period, market, operator, threshold, challenger, kind = key
        rows = groups[key]
        markets.append({"period": period, "market": market, "operator": operator, "threshold": threshold,
                        "challenger": challenger, "reference_kind": kind, "captured": eligible,
                        "n": len(rows), "dates": len({row["game_date"] for row in rows}),
                        "games": len({row["game_id"] for row in rows}),
                        "reference_versions": sorted({row["reference_version"] for row in rows}),
                        "experimental_versions": sorted({row["experimental_version"] for row in rows}), **_paired_scores(rows),
                        **({"matched_v62": _paired_scores(matched[key, "v62"])} if challenger in studies else {}),
                        **({"matched_v63": _paired_scores(matched[key, "v63"])} if challenger == PERIOD_SPECIALIST else {})})
    calibration = _read_json(archive.directory / "calibration.json")
    periods = _read_json(archive.directory / "periods.json")
    ready = {key: {"version": value["version"], "ready_at": value["ready_at"], "fit_rows": value["parameters"]["rows"],
                   "known_through": value["known_through"]} for key, value in calibration.get("models", {}).items()
             if timestamp(value["ready_at"]) <= at}
    period_available = periods.get("ready_at") and timestamp(periods["ready_at"]) <= at
    return {"as_of": _stamp(at), "status": "research_only", "captures": len(captures),
            "games": len({item["game_id"] for item in captures}), "external_requests": 0,
            "production_rows": counts["production_rows"], "full_pairs": counts["full_pairs"],
            "period_rows": counts["period_rows"], "period_pairs": counts["period_pairs"],
            "settled": statuses["settled"], "pending": statuses["pending"], "void": statuses["void"], "markets": markets,
            **{name: {"games": len(study_games[name]), "captured": sum(study_status[name].values()),
                      **{status: study_status[name][status] for status in ("settled", "pending", "void")}}
               for name in studies.values()},
            "bank": {"calibrators": ready, "calibration_diagnostics": calibration.get("diagnostics", {}),
                     "periods": {"ready_at": periods["ready_at"], "known_through": periods["known_through"],
                                 "model_count": len(periods["models"]), "version": periods["version"]}
                     if period_available else None}}
