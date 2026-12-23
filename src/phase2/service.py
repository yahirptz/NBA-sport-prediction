"""Coordinate the shared data collector, autonomous forecasts, and evaluation."""
from collections import defaultdict
from contextlib import nullcontext
from datetime import timedelta
import json
import logging
from sqlite3 import Error as SQLiteError

import pandas as pd

from src.phase1.http import Collector
from src.phase1.pipeline import rows
from src.phase1.storage import atomic_bytes, job_lock, latest, timestamp
from src.phase2.config import current_api_mode
from src.phase2.prediction import ForecastBatch
from src.phase2.scheduler import (
    Job, Journal, collection_jobs, daily_job, final_deadline, select_jobs, tipoff,
)

LOG = logging.getLogger(__name__)
STATUS_FILE = "automation.json"


class Service:
    def __init__(self, settings, pipeline, ledger, predictor, *, report_writer=None, learning=None, props=None,
                 intelligence=None, research=None, shadows=None):
        self.settings, self.pipeline, self.ledger, self.predictor = settings, pipeline, ledger, predictor
        self.default_settings = settings
        self.root = settings.phase1.root
        self.journal = Journal(self.root)
        self.now = pipeline.now
        self.report_writer = report_writer
        self.learning = learning
        self.props = props
        self.intelligence = intelligence
        self.research = research
        self.shadows = shadows
        self._cache = {}
        self._synced = {}
        self._evaluated = None
        self._report_key = None
        self._feature_boxes = None
        self._status_key = None
        self._last_collection = {}
        self._startup_schedule_at = None
        self._startup_boxes_at = None
        self._startup_deferred_reconcile = None
        self.last_prop_evaluated = 0
        self.last_slate_evaluated = 0

    def start_recovery(self):
        """Refresh current-season coverage once a foreground worker owns the service lock."""
        if self.settings.phase1.intervals.get("completed", 0):
            self._startup_schedule_at = self._startup_boxes_at = timestamp(self.now())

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
        if self.intelligence is not None:
            outstanding = self._prop_call(self.intelligence.pending_games) or ()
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
            props_synced = self.props is None or self._prop_call(self.props.sync, changed_games) is not None
            slate_synced = self.intelligence is None or self._prop_call(self.intelligence.sync, changed_games) is not None
            if props_synced and slate_synced:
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
                predictions = defaultdict(list)
                for row in self.ledger.predictions(job.game_id, official_only=True):
                    if row["snapshot_id"] == snapshot_id and row["kind"] in {"model", "shadow"}:
                        predictions[row["player_id"]].append(row)
                players = [player for player in self.ledger.snapshot_players(job.game_id, latest_only=False)
                           if player["snapshot_id"] == snapshot_id]
                for player in players:
                    player["predictions"] = predictions[player["player_id"]]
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
        if final and self.shadows is not None:
            try:
                self.shadows.capture(game, snapshot_id)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, SQLiteError):
                LOG.exception("Could not archive the experimental forecast for %s", job.game_id)
        if self.props is not None:
            outcome = self._prop_call(self.props.analyze, view, game, batch, snapshot_id,
                                      stage=job.stage, captured_at=now, deadline=deadline)
            if outcome is not None and self.intelligence is not None:
                self._prop_call(self.intelligence.capture, view, game, outcome, stage=job.stage, deadline=deadline)
            if outcome is None and final:
                if timestamp(self.now()) < deadline:
                    return True  # Retry the original saved input while a final commit is still legal.
                self._prop_call(self.props.miss, game, "The final prop analysis did not finish")
        self.journal.checkpoint(job, self.now(), "done")
        return True

    def _collect(self, jobs, game_ids, result_ids, correction_ids, pregame_jobs=(), market_stop_before=None,
                 *, startup_schedule=False, startup_recovery=False, daily_advanced=False,
                 research_scope=(), research_only=False):
        if not jobs:
            return {}
        source = getattr(self.pipeline.nba, "http", None)
        priority = ("important" if result_ids or "lineups" in jobs or startup_recovery
                    else "optional" if research_only else "normal")
        budget = ({"deadline": market_stop_before} if (startup_schedule or startup_recovery or research_only) and
                  market_stop_before is not None and isinstance(source, Collector) else {})
        manager = (source.batch(game_count=max(1, len(game_ids)), priority=priority, **budget)
                   if hasattr(source, "batch") else nullcontext())
        economy = self.settings.api_mode == "economy"
        with manager:
            result = self.pipeline.run(jobs, already_locked=True, collection_scope=result_ids,
                                       correction_scope=correction_ids,
                                       injury_window=(self.settings.injury_lookback_hours,
                                                      min(2, self.settings.injury_max_reports) if research_only else self.settings.injury_max_reports),
                                       publish_quality=True, prefer_scoreboard=startup_recovery or self.settings.api_mode != "detailed",
                                       enrich_archived_finals=not economy,
                                       pregame_scope={job.game_id for job in pregame_jobs}.union(research_scope),
                                       startup_recovery=startup_recovery,
                                       startup_deadline=market_stop_before if startup_recovery else None)
            market_jobs = tuple(job for job in pregame_jobs if job.stage in self.settings.market_windows)
            if self.props is not None and market_jobs:
                market = self._prop_call(self.props.refresh, self.pipeline.store.view(), market_jobs,
                                         final_minutes=self.settings.windows["final"], stop_before=market_stop_before)
                if market is not None:
                    result["markets"] = market["status"]
            advance_season = startup_recovery or daily_advanced or "reconcile" in jobs
            if self.intelligence is not None and (result_ids or correction_ids or advance_season):
                advanced = self._prop_call(self.intelligence.collect, self.pipeline.store.view(), result_ids | correction_ids,
                                           deadline=market_stop_before, recover=advance_season,
                                           local_day=timestamp(self.now()).tz_convert(self.settings.phase1.timezone).date())
                if advanced is not None:
                    result["advanced"] = "partial" if advanced.get("issues") else "done"
            return result

    def _record_startup_progress(self, results, *, schedule, completed, deadline):
        now = timestamp(self.now())
        if schedule:
            if results.get("schedule") in {"ok", "partial"}:
                self._startup_schedule_at = None
                self._startup_boxes_at = now
            else:
                self._startup_schedule_at = now + timedelta(minutes=self.settings.morning_retry_minutes)
        if completed:
            recovered = len(self.pipeline.startup_recovered_games)
            remaining = len(self.pipeline.startup_missing_games)
            status = results.get("completed")
            if status in {"ok", "partial"} and not remaining:
                self._startup_boxes_at = None
            elif self.pipeline.startup_recovery_interrupted and deadline is not None:
                self._startup_boxes_at = max(now, deadline)
            elif status == "failed" or not recovered:
                self._startup_boxes_at = now + timedelta(minutes=self.settings.final_retry_minutes)
            LOG.info("Startup recovery: %s current-season finals recovered, %s still missing", recovered, remaining)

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
        history = max(self.settings.recovery_days, self.settings.reconcile_every_days) + 2
        return self.journal.records(timestamp(now) - timedelta(days=history))

    def _roster_job(self, view, games, now, checkpoints):
        """Reuse a valid recent league roster and try at most once per local date."""
        if self.settings.api_mode == "detailed" or not games:
            return None
        zone = self.settings.phase1.timezone
        job = daily_job(now, zone, self.settings.phase1.morning_hour, "roster_refresh", initialize=True)
        if job.key in checkpoints or not self.settings.phase1.intervals.get("rosters", 0):
            return None
        checks = self._data(view, "roster_checks")
        last_checked = (pd.to_datetime(checks.checked_at, utc=True, format="mixed", errors="coerce").max()
                        if not checks.empty else pd.NaT)
        if pd.notna(last_checked) and last_checked <= now and last_checked.tz_convert(zone).date() == now.tz_convert(zone).date():
            return None
        rosters = self._data(view, "rosters")
        if not rosters.empty and "season" in rosters:
            rosters = rosters.loc[rosters.season.eq(self.pipeline.season) | rosters.season.isna()]
        required = {game[f"{side}_team_id"] for game in games for side in ("home", "away")}
        freshness = timedelta(minutes=self.settings.phase1.intervals["rosters"])
        if (not rosters.empty and required <= set(rosters.team_id) and pd.notna(last_checked)
                and last_checked <= now < last_checked + freshness):
            return None
        return job

    def _reconcile_job(self, daily, now, checkpoints):
        if daily is None or not self.settings.phase1.intervals.get("reconcile", 0):
            return None
        job = daily_job(now, self.settings.phase1.timezone, self.settings.phase1.morning_hour,
                        "historical_reconcile", every_days=self.settings.reconcile_every_days, initialize=True)
        return job if job.key not in checkpoints else None

    def _result_recovery(self, view, now, versions, reconcile):
        if reconcile is None:
            return set(), set()
        frame = self._data(view, "games", ("game_id",))
        if frame.empty:
            return set(), set()
        dates = pd.to_datetime(frame.tipoff_at, utc=True, format="mixed", errors="coerce")
        finish = now - timedelta(minutes=self.settings.final_check_minutes)
        horizon = max(self.settings.recovery_days, self.settings.reconcile_every_days * 2)
        recent = dates.between(now - timedelta(days=horizon), finish)
        missing = ~frame.game_id.isin(versions)
        recover = frame.loc[recent & missing & frame.status.isin({"scheduled", "in_progress", "final"}), "game_id"]
        correction_days = self.settings.phase1.correction_days
        if not correction_days:
            return set(recover), set()
        lookback = max(correction_days, self.settings.reconcile_every_days)
        corrected = frame.loc[~missing & frame.status.eq("final") &
                              dates.between(now - timedelta(days=lookback), finish), "game_id"]
        return set(recover), set(corrected)

    def _summary(self, now, pending, results, evaluated, external, next_daily, next_reconcile):
        checkpoints = self._recent_checkpoints(now)
        report = {
            "at": timestamp(now).isoformat(), "environment": self.settings.environment,
            "evaluated_in_cycle": evaluated, "collection": results,
            "prop_evaluated_in_cycle": self.last_prop_evaluated,
            "slate_evaluated_in_cycle": self.last_slate_evaluated,
            "pending_jobs": [job.__dict__ for job in pending[:40]],
            "failed_jobs": sorted((row for row in checkpoints.values() if row["result"] in {"failed", "missed", "waiting"}),
                                  key=lambda row: row["attempted_at"], reverse=True)[:20],
            "next_morning": next_daily,
            "next_reconciliation": next_reconcile,
            "api_usage_mode": self.settings.api_mode,
            "next_external_refresh_at": external.due_at,
            "next_external_refresh_stage": external.stage,
        }
        atomic_bytes(self.root / STATUS_FILE, json.dumps(report, ensure_ascii=False).encode())

    def tick(self, *, network=True):
        """Handle due game jobs before allowing non-blocking local retraining."""
        result = self._tick(network=network)
        if self.research is not None or network and self.learning is not None:
            from src.phase3.jobs import read_json

            now = timestamp(self.now())
            pending = read_json(self.root / STATUS_FILE).get("pending_jobs", ())
            if self.research is not None:
                guard = timedelta(seconds=max(self.settings.network_guard_seconds, 90))
                if not any(row["stage"] == "final" and timestamp(row["due_at"]) <= now + guard for row in pending):
                    self._prop_call(self.research.poll, now, evaluated=bool(result["evaluated"]), network=network)
                else:
                    self.research.errors_due |= bool(result["evaluated"])
            if network and self.learning is not None and not self._startup_due(now):
                self.learning.poll(pending)
        return result

    def _startup_due(self, now):
        return any(due is not None and now >= due for due in (self._startup_schedule_at, self._startup_boxes_at))

    def _tick(self, *, network):
        """Advance due game windows under a single writer lock."""
        with job_lock(self.root):
            mode = current_api_mode(self.default_settings)
            if mode != self.settings.api_mode:
                original = self.default_settings
                self.settings = original if mode == original.api_mode else original.with_mode(mode)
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
            if self.intelligence is not None and final_jobs:
                self._prop_call(self.intelligence.run_slate, view, games, self.settings, final_jobs=final_jobs)
            pregame_refresh = tuple(job for job in pregames if job.stage != "final")
            daily = daily_job(now, zone, self.settings.phase1.morning_hour, "morning_schedule",
                              initialize=self._data(view, "games").empty)
            failed_daily = checkpoints.get(daily.key) if daily else None
            if failed_daily and (failed_daily["result"] == "done" or failed_daily["attempts"] >= self.settings.morning_max_attempts
                                 or timestamp(failed_daily["next_at"] or now) > now):
                daily = None
            results, recovery_ids, correction_ids = {}, set(), set()
            startup_completed = False
            initial_versions = versions
            guard = timedelta(seconds=self.settings.network_guard_seconds)
            network_allowed = network and not any(
                job.stage == "final" and timestamp(job.due_at) - timestamp(self.now()) <= guard for job in pending)
            if self.props is not None and any(timestamp(self.now()) < final_deadline(job, self.settings)
                                              for job in final_jobs):
                network_allowed = False  # Keep time available to retry an interrupted paper commit.
            if network_allowed:
                jobs = {name for job in pregame_refresh for name in collection_jobs(job.stage, mode)}
                post_ids = {job.game_id for job in postgames}
                startup_due = self._startup_due(now)
                startup_schedule = self._startup_schedule_at is not None and now >= self._startup_schedule_at
                startup_boxes_due = self._startup_boxes_at is not None and now >= self._startup_boxes_at
                startup_completed = startup_boxes_due and not startup_schedule and not pregame_refresh
                if startup_schedule:
                    jobs.add("schedule")
                if startup_completed:
                    jobs.add("completed")
                if daily:
                    jobs.add("schedule")
                roster_games = ([game for game in games.values() if game["status"] == "scheduled" and game.get("tipoff_at")
                                 and now < tipoff(game) <= now + timedelta(hours=24)] if daily else
                                [games[job.game_id] for job in pregame_refresh])
                roster = self._roster_job(view, roster_games, now, checkpoints)
                if roster:
                    jobs.add("rosters")
                reconcile = self._reconcile_job(daily, now, checkpoints) or self._startup_deferred_reconcile
                if startup_due and reconcile is not None:
                    self._startup_deferred_reconcile = reconcile
                    reconcile = None
                recovery_ids, correction_ids = self._result_recovery(view, now, versions, reconcile)
                if reconcile and mode != "detailed":
                    jobs.add("reconcile")
                if post_ids or recovery_ids or correction_ids:
                    jobs.add("completed")
                    if mode == "detailed" and not startup_completed:
                        jobs.add("schedule")
                affected = post_ids | recovery_ids | correction_ids | {job.game_id for job in pregame_refresh}
                if roster:
                    affected |= {game["game_id"] for game in roster_games}
                market_stop_before = min((timestamp(job.due_at) - guard for job in pending if job.stage == "final"),
                                         default=None)
                from src.phase5.refresh import claim_refresh, finish_refresh, transport_count

                research_request = (self._prop_call(claim_refresh, self.root, self.settings.environment, games, self.now(),
                                                    next_final=market_stop_before) if not startup_due and self.research else None)
                research_only = bool(research_request and not jobs)
                research_scope = research_request["game_ids"] if research_request else ()
                before = None
                if research_request:
                    jobs.update(research_request["kinds"])
                    affected.update(research_scope)
                    before = self._prop_call(transport_count, self.root)
                    if research_only:
                        short_deadline = timestamp(self.now()) + timedelta(seconds=18)
                        market_stop_before = min(market_stop_before, short_deadline) if market_stop_before else short_deadline
                results = self._collect(jobs, affected, post_ids | recovery_ids, correction_ids, pregame_refresh,
                                        market_stop_before, startup_schedule=startup_schedule,
                                        startup_recovery=startup_completed, daily_advanced=bool(daily),
                                        research_scope=research_scope, research_only=research_only)
                if research_request:
                    after = self._prop_call(transport_count, self.root)
                    transports = after - before if before is not None and after is not None else None
                    self._prop_call(finish_refresh, self.root, self.settings.environment, research_request, results,
                                    transports=transports, now=self.now())
                if startup_due:
                    self._record_startup_progress(results, schedule=startup_schedule, completed=startup_completed,
                                                  deadline=market_stop_before)
                if daily:
                    result = "failed" if results.get("schedule") == "failed" else "done"
                    self.journal.checkpoint(daily, self.now(), result,
                                            next_at=timestamp(self.now()) + timedelta(minutes=self.settings.morning_retry_minutes)
                                            if result == "failed" else None)
                if roster:
                    self.journal.checkpoint(roster, self.now(), "failed" if results.get("rosters") == "failed" else "done")
                if reconcile:
                    state = "failed" if {results.get("completed"), results.get("reconcile")} & {"failed", "partial"} else "done"
                    self.journal.checkpoint(reconcile, self.now(), state)
                    self._startup_deferred_reconcile = None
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
            if self.intelligence is not None:
                self.last_slate_evaluated = self._prop_call(self.intelligence.settle, view, versions) or 0
                if not final_jobs:
                    self._prop_call(self.intelligence.run_slate, view, games, self.settings)
            boxes_changed = ((self._feature_boxes is not None and self._feature_boxes != versions) or
                             (startup_completed and initial_versions != versions))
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
            scheduled = (*due, *final_checks, *pending)
            morning = daily_job(now, zone, self.settings.phase1.morning_hour, "morning_schedule", upcoming=True)
            reconcile = daily_job(now, zone, self.settings.phase1.morning_hour, "historical_reconcile", upcoming=True,
                                  every_days=self.settings.reconcile_every_days)
            daily = daily_job(now, zone, self.settings.phase1.morning_hour, "morning_schedule")
            daily_record = checkpoints.get(daily.key, {}) if daily else {}
            if daily_record.get("next_at") and daily_record["attempts"] < self.settings.morning_max_attempts:
                morning = Job(morning.game_id, morning.schedule_key, morning.stage, daily_record["next_at"])
            external = min([morning, *(job for job in scheduled if job.stage != "final")], key=lambda job: job.due_at)
            state_key = scheduled, morning.due_at, reconcile.due_at, mode
            if results:
                self._last_collection = results
            if results or saved or evaluated or self.last_slate_evaluated or expired or self._status_key != state_key:
                self._summary(now, scheduled, self._last_collection, evaluated, external, morning.due_at, reconcile.due_at)
                self._status_key = state_key
            result = {"collection": results, "evaluated": evaluated, "saved": saved, "games": len(games), "pending": len(pending)}
            if self.props is not None:
                result["prop_evaluated"] = self.last_prop_evaluated
            if self.intelligence is not None:
                result["slate_evaluated"] = self.last_slate_evaluated
            return result

    def evaluate(self):
        """Evaluate validated local outcomes without sending network requests."""
        with job_lock(self.root):
            view = self.pipeline.store.view()
            result = self._evaluate(view, {}, self._versions(view))
            if self.props is not None:
                self.last_prop_evaluated = self._prop_call(self.props.settle, view, self._versions(view)) or 0
            if self.intelligence is not None:
                self.last_slate_evaluated = self._prop_call(self.intelligence.settle, view, self._versions(view)) or 0
            if self.report_writer:
                self.report_writer(self.ledger, view, self.now())
            return result
