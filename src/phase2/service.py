"""Coordinate the shared data collector, autonomous forecasts, and evaluation."""
from contextlib import nullcontext
from datetime import timedelta
import json
import logging
from sqlite3 import Error as SQLiteError

import pandas as pd

from src.phase1.pipeline import rows
from src.phase1.storage import atomic_bytes, job_lock, latest, timestamp
from src.phase2.prediction import ForecastBatch
from src.phase2.scheduler import (
    Journal, PREGAME_COLLECTION, daily_job, final_deadline, select_jobs, tipoff,
)

LOG = logging.getLogger(__name__)
STATUS_FILE = "automation.json"


class Service:
    def __init__(self, settings, pipeline, ledger, predictor, *, report_writer=None, learning=None, props=None):
        self.settings, self.pipeline, self.ledger, self.predictor = settings, pipeline, ledger, predictor
        self.root = settings.phase1.root
        self.journal = Journal(self.root)
        self.now = pipeline.now
        self.report_writer = report_writer
        self.learning = learning
        self.props = props
        self._cache = {}
        self._synced = {}
        self._evaluated = None
        self._report_key = None
        self._feature_boxes = None
        self._status_key = None
        self._last_collection = {}
        self.last_prop_evaluated = 0

    def _data(self, view, table, keys=()):
        commits = getattr(view, "commits", ())
        marks = tuple(path for part in commits if (path := part / f"{table}.parquet").exists())
        entry = self._cache.get(table)
        if not commits or entry is None or entry[0] != marks:
            frame = view.read(table)
            if keys:
                frame = latest(frame, list(keys))
            self._cache[table] = marks, frame
        return self._cache[table][1]

    def _games(self, view, first_day, now):
        games = self._data(view, "games", ("game_id",))
        if games.empty:
            return {}
        earliest = max(first_day, now - timedelta(days=self.settings.recovery_days))
        dates = pd.to_datetime(games.tipoff_at, utc=True, format="mixed", errors="coerce")
        active = dates.between(earliest, now + timedelta(hours=self.settings.schedule_future_hours))
        terminal = games.status.isin(["postponed", "canceled"])
        if terminal.any():
            recorded = self.ledger.forecast_game_ids() | self._synced.keys()
            active |= terminal & games.game_id.isin(recorded)
        if self.props is not None:
            outstanding = self._prop_call(self.props.pending_games) or ()
            active |= games.game_id.isin(outstanding)
        return {row["game_id"]: row for row in rows(games.loc[active])}

    def _versions(self, view):
        versions = self._data(view, "box_versions", ("game_id",))
        return versions.set_index("game_id").revision.to_dict() if not versions.empty else {}

    def _sync(self, games, now):
        changed = []
        for game in games.values():
            # Status/tipoff updates and the tipoff boundary each require a ledger transition.
            key = (game["status"], game.get("tipoff_at"), game.get("actual_tipoff_at"),
                   not game.get("tipoff_at") or now >= tipoff(game))
            if self._synced.get(game["game_id"]) != key:
                changed.append((game, key))
        if changed:
            changed_games = [game for game, _ in changed]
            self.ledger.sync_games(changed_games)
            if self.props is None or self._prop_call(self.props.sync, changed_games) is not None:
                self._synced.update((game["game_id"], key) for game, key in changed)

    @staticmethod
    def _prop_call(action, *args, **kwargs):
        try:
            return action(*args, **kwargs)
        except (OSError, ValueError, KeyError, RuntimeError, SQLiteError) as error:
            LOG.warning("Phase 4 %s failed: %s", action.__name__, error, exc_info=True)
            return None

    def _missed(self, game, reason):
        self.ledger.mark_missed(game, reason)
        if self.props is not None:
            self._prop_call(self.props.miss, game, reason)

    def _predict(self, job, game, view):
        now = timestamp(self.now())
        if (not game or game["status"] != "scheduled" or timestamp(game["tipoff_at"]).isoformat() != job.schedule_key
                or now >= tipoff(game)):
            return
        final = job.stage == "final"
        deadline = final_deadline(job, self.settings) if final else None
        if final and now >= deadline:
            self._missed(game, "Final pregame window elapsed")
            self.journal.checkpoint(job, now, "missed")
            return
        try:
            prior = None
            if final and self.props is not None:
                prior = next((snapshot for snapshot in self.ledger.snapshots(job.game_id)
                              if snapshot["official"] and snapshot["scheduled_tipoff_at"] == job.schedule_key), None)
            if prior is not None:
                snapshot_id = prior["id"]
                players = [player for player in self.ledger.snapshot_players(job.game_id, latest_only=False)
                           if player["snapshot_id"] == snapshot_id]
                batch = ForecastBatch(players, prior["input_hash"], prior["freshness"])
            else:
                window_predict = getattr(self.predictor, "build_for_window", None)
                batch = (window_predict(view, game, now, deadline=deadline)
                         if window_predict is not None else self.predictor.build(view, game, now))
                snapshot_id = self.ledger.save_snapshot(
                    game, "final" if final else "initial" if job.stage == "initial" else "updated",
                    batch.players, freshness=batch.context, input_hash=batch.input_hash,
                    window=job.stage, final_deadline=deadline)
        except (ValueError, RuntimeError, OSError, KeyError) as error:
            LOG.warning("Prediction window %s %s failed: %s", job.game_id, job.stage, error)
            if final:
                self._missed(game, str(error))
            self.journal.checkpoint(job, self.now(), "failed", message=str(error))
            return
        if self.props is not None:
            outcome = self._prop_call(self.props.analyze, view, game, batch, snapshot_id,
                                      stage=job.stage, captured_at=now, deadline=deadline)
            if outcome is None and final:
                if timestamp(self.now()) < deadline:
                    return True  # Retry the original saved input while a final commit is still legal.
                self._prop_call(self.props.miss, game, "The final prop analysis did not finish")
        self.journal.checkpoint(job, self.now(), "done")
        return True

    def _collect(self, jobs, game_ids, result_ids, correction_ids, pregame_jobs=(), market_stop_before=None):
        if not jobs:
            return {}
        source = getattr(self.pipeline.nba, "http", None)
        priority = "important" if result_ids or "lineups" in jobs else "normal"
        manager = source.batch(game_count=len(game_ids), priority=priority) if hasattr(source, "batch") else nullcontext()
        with manager:
            result = self.pipeline.run(jobs, already_locked=True, collection_scope=result_ids,
                                       correction_scope=correction_ids,
                                       injury_window=(self.settings.injury_lookback_hours, self.settings.injury_max_reports),
                                       publish_quality=True)
            if self.props is not None and pregame_jobs:
                market = self._prop_call(self.props.refresh, self.pipeline.store.view(), pregame_jobs,
                                         final_minutes=self.settings.windows["final"], stop_before=market_stop_before)
                if market is not None:
                    result["markets"] = market["status"]
            return result

    def _evaluate(self, view, games, versions):
        """Revisit older outstanding games when reconciliation supplies a new revision."""
        if self._evaluated is None:
            self._evaluated = set(self.ledger.evaluation_revisions().items())
        ids = self.ledger.forecast_game_ids()
        relevant = {key: versions[key] for key in ids & versions.keys() if (key, versions[key]) not in self._evaluated}
        if not relevant:
            return 0
        full = self._data(view, "games", ("game_id",))
        if not full.empty:
            games = games | {row["game_id"]: row for row in rows(full.loc[full.game_id.isin(relevant)])}
        players = self._data(view, "players")
        total = 0
        for game_id, revision in relevant.items():
            game = games.get(game_id)
            if not game or game["status"] != "final" or players.empty:
                continue
            boxes = players.loc[players.game_id.eq(game_id) & players.revision.eq(revision)]
            if boxes.empty:
                continue
            result = self.ledger.evaluate_game(game, rows(boxes), revision)
            total += int(result or 0)
            self._evaluated.add((game_id, revision))
        return total

    def _recent_checkpoints(self, now):
        return self.journal.records(timestamp(now) - timedelta(days=self.settings.recovery_days + 2))

    def _summary(self, now, pending, results, evaluated, next_daily=None):
        checkpoints = self._recent_checkpoints(now)
        report = {
            "at": timestamp(now).isoformat(), "environment": self.settings.environment,
            "evaluated_in_cycle": evaluated, "collection": results,
            "pending_jobs": [job.__dict__ for job in pending[:40]],
            "failed_jobs": sorted((row for row in checkpoints.values() if row["result"] in {"failed", "missed", "waiting"}),
                                  key=lambda row: row["attempted_at"], reverse=True)[:20],
            "next_morning": next_daily,
        }
        atomic_bytes(self.root / STATUS_FILE, json.dumps(report, ensure_ascii=False).encode())

    def tick(self, *, network=True):
        """Handle due game jobs before allowing non-blocking local retraining."""
        result = self._tick(network=network)
        if network and self.learning is not None:
            from src.phase3.jobs import read_json

            state = read_json(self.root / STATUS_FILE)
            self.learning.poll(state.get("pending_jobs", ()))
        return result

    def _tick(self, *, network):
        """Advance due game windows under a single writer lock."""
        with job_lock(self.root):
            now = timestamp(self.now())
            zone = self.settings.phase1.timezone
            first_day = self.journal.anchor(now, zone)
            view = self.pipeline.store.view()
            games = self._games(view, first_day, now)
            self._sync(games, now)
            versions = self._versions(view)
            checkpoints = self._recent_checkpoints(now)
            pregames, expired, postgames, pending = select_jobs(games.values(), checkpoints, versions, now, self.settings)
            for job in expired:
                self._missed(games[job.game_id], "Service missed the configured final window")
                self.journal.checkpoint(job, now, "missed")
            final_jobs = tuple(job for job in pregames if job.stage == "final")
            saved = sum(bool(self._predict(job, games[job.game_id], view)) for job in final_jobs)
            pregame_refresh = tuple(job for job in pregames if job.stage != "final")
            daily = daily_job(now, zone, self.settings.phase1.morning_hour, "morning_schedule",
                              initialize=self._data(view, "games").empty)
            failed_daily = checkpoints.get(daily.key) if daily else None
            if failed_daily and (failed_daily["result"] == "done" or failed_daily["attempts"] >= self.settings.morning_max_attempts
                                 or timestamp(failed_daily["next_at"] or now) > now):
                daily = None
            results, recovery_ids, correction_ids = {}, set(), set()
            guard = timedelta(seconds=self.settings.network_guard_seconds)
            network_allowed = network and not any(
                job.stage == "final" and timestamp(job.due_at) - timestamp(self.now()) <= guard for job in pending)
            if self.props is not None and any(timestamp(self.now()) < final_deadline(job, self.settings)
                                              for job in final_jobs):
                network_allowed = False  # Keep time available to retry an interrupted paper commit.
            if network_allowed:
                jobs = {name for job in pregame_refresh for name in PREGAME_COLLECTION[job.stage]}
                post_ids = {job.game_id for job in postgames}
                if daily:
                    jobs.add("schedule")
                    older_than = now - timedelta(minutes=self.settings.final_check_minutes)
                    recovery_ids = {key for key, game in games.items() if key not in versions and game.get("tipoff_at")
                                    and game["status"] in {"scheduled", "in_progress", "final"}
                                    and tipoff(game) <= older_than}
                    if self.settings.phase1.intervals.get("reconcile", 0) and self.settings.phase1.correction_days:
                        earliest = now - timedelta(days=self.settings.phase1.correction_days)
                        correction_ids = {key for key, game in games.items() if key in versions and game.get("tipoff_at")
                                          and game["status"] == "final" and earliest <= tipoff(game) < now}
                if post_ids or recovery_ids or correction_ids:
                    jobs.update(("schedule", "completed"))
                affected = post_ids | recovery_ids | correction_ids | {job.game_id for job in pregame_refresh}
                market_stop_before = min((timestamp(job.due_at) - guard for job in pending if job.stage == "final"),
                                         default=None)
                results = self._collect(jobs, affected, post_ids | recovery_ids, correction_ids, pregame_refresh,
                                        market_stop_before)
                if daily:
                    result = "failed" if results.get("schedule") == "failed" else "done"
                    self.journal.checkpoint(daily, self.now(), result,
                                            next_at=timestamp(self.now()) + timedelta(minutes=self.settings.morning_retry_minutes)
                                            if result == "failed" else None)
                if jobs:
                    view = self.pipeline.store.view()
                    # Preserve the writer's clock for strict commit-time cutoffs.
                    now = timestamp(self.now())
                    games = self._games(view, first_day, now)
                    self._sync(games, now)
                    versions = self._versions(view)
                for job in postgames:
                    ready = job.game_id in versions
                    attempt = (checkpoints.get(job.key) or {}).get("attempts", 0) + 1
                    outcome = "done" if ready else "failed" if attempt >= self.settings.final_max_attempts else "waiting"
                    self.journal.checkpoint(job, now, outcome,
                                            next_at=None if outcome != "waiting" else now + timedelta(minutes=self.settings.final_retry_minutes),
                                            message=None if ready else "No validated final box score yet")
                # If a new schedule was discovered, coalesce its currently due slots into the next tick.
                for job in pregame_refresh:
                    game = games.get(job.game_id)
                    if game and now < tipoff(game) - timedelta(minutes=self.settings.windows["final"]):
                        saved += bool(self._predict(job, game, view))
            elif not network:
                for job in pregame_refresh:
                    saved += bool(self._predict(job, games[job.game_id], view))
            evaluated = self._evaluate(view, games, versions)
            if self.props is not None:
                self.last_prop_evaluated = self._prop_call(self.props.settle, view, versions) or 0
            boxes_changed = (self._feature_boxes is not None and self._feature_boxes != versions)
            if (evaluated or boxes_changed) and self.settings.phase1.intervals.get("features", 0):
                self.pipeline.run(("features",), already_locked=True, publish_quality=True)
                view = self.pipeline.store.view()
            self._feature_boxes = versions
            report_day = timestamp(self.now()).tz_convert(zone).date().isoformat()
            report_key = report_day, len(versions)
            report = daily_job(self.now(), zone, 0, "daily_report")
            report_done = report.key in self._recent_checkpoints(now)
            if self.report_writer and (evaluated or boxes_changed or not report_done or self._report_key != report_key):
                self.report_writer(self.ledger, view, self.now())
                self._report_key = report_key
                if not report_done:
                    self.journal.checkpoint(report, self.now(), "done")
            now = timestamp(self.now())
            checkpoints = self._recent_checkpoints(now)
            due, _, final_checks, pending = select_jobs(games.values(), checkpoints, versions, now, self.settings)
            local = now.tz_convert(zone)
            next_morning = local.normalize().tz_localize(None) + timedelta(hours=self.settings.phase1.morning_hour)
            if local.tz_localize(None) >= next_morning:
                next_morning += timedelta(days=1)
            scheduled = (*due, *final_checks, *pending)
            scheduled_morning = next_morning.tz_localize(zone, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC")
            state_key = scheduled, scheduled_morning.isoformat()
            if results:
                self._last_collection = results
            if results or saved or evaluated or expired or self._status_key != state_key:
                self._summary(now, scheduled, self._last_collection, evaluated, state_key[1])
                self._status_key = state_key
            result = {"collection": results, "evaluated": evaluated, "saved": saved, "games": len(games), "pending": len(pending)}
            return result | {"prop_evaluated": self.last_prop_evaluated} if self.props is not None else result

    def evaluate(self):
        """Evaluate validated local outcomes without sending network requests."""
        with job_lock(self.root):
            view = self.pipeline.store.view()
            result = self._evaluate(view, {}, self._versions(view))
            if self.props is not None:
                self.last_prop_evaluated = self._prop_call(self.props.settle, view, self._versions(view)) or 0
            if self.report_writer:
                self.report_writer(self.ledger, view, self.now())
            return result
