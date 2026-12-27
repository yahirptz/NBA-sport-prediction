"""Coordinate independent Phase 1 updates and durable checkpoints."""
from collections import defaultdict
from contextlib import nullcontext
from datetime import timedelta
from hashlib import sha256
import json
import logging
from numbers import Real

import pandas as pd
import requests

from src.phase1.bootstrap import EASTERN, seed
from src.phase1.config import season_for
from src.phase1.http import CollectionDeadline
from src.phase1.sources import NbaSource
from src.phase1.storage import JobBusy, ParquetStore, job_lock, latest, latest_box, timestamp, utc_now
from src.phase1.validation import GAME_TYPES_BY_PREFIX, derived_stats, player_id, team_id, validate_box, validate_game, validate_times

LOG = logging.getLogger(__name__)
SOURCE_ERRORS = (requests.RequestException, OSError, ValueError, KeyError, TypeError, RuntimeError)
PROVENANCE = {"source", "event_time", "published_at", "retrieved_at", "observed_at",
              "starter_source", "starter_retrieved_at", "revision", "source_updated_at",
              "advanced_source_url", "advanced_retrieved_at"}


def rows(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def fingerprint(records, ignore=()):
    def canonical(value):
        if isinstance(value, Real) and not isinstance(value, bool) and value == int(value):
            return int(value)
        return value

    contents = [{key: canonical(value) for key, value in row.items() if value is not None and key not in ignore}
                for row in records]
    return sha256(json.dumps(contents, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()


def _keys(frame, key):
    return set(frame[key].dropna()) if not frame.empty else set()


def regular_history(frame):
    """Exclude nonregular NBA games from existing regular-season model evidence."""
    if frame.empty:
        return frame
    nonregular = frame.game_id.astype("string").str.zfill(10).str.fullmatch(r"00[13456][0-9]{7}", na=False)
    if "regular_season" in frame:
        nonregular |= frame.regular_season.eq(False).fillna(False)
    if "game_type" in frame:
        nonregular |= frame.game_type.notna() & frame.game_type.ne("regular_season")
    return frame.loc[~nonregular]


def _game_phase(game_id):
    game_type = GAME_TYPES_BY_PREFIX[game_id[:3]]
    return {"game_type": game_type, "regular_season": game_type == "regular_season"}


def current_rosters(frame):
    """Select the latest complete source snapshot for each team."""
    if frame.empty:
        return frame
    snapshots = latest(frame[["team_id", "snapshot_id"]], ["team_id"])
    return frame.merge(snapshots, on=["team_id", "snapshot_id"], how="inner")


def _lineup_rows(players, game, revision, observed):
    return [dict(game_id=game["game_id"], team_id=row["team_id"], player_id=row["player_id"],
                 player_name=row["player_name"], status="actual", revision=revision,
                 event_time=game.get("tipoff_at"), published_at=None, observed_at=observed,
                 source=row.get("starter_source") or row["source"],
                 retrieved_at=row.get("starter_retrieved_at") or row["retrieved_at"])
            for row in players if row.get("started") is True]


class Pipeline:
    def __init__(self, settings, nba, injury, *, store=None, now=utc_now, bootstrap=seed, stop=None):
        self.settings, self.nba, self.injury = settings, nba, injury
        self.store = ParquetStore(settings.root) if store is None else store
        self.now, self.bootstrap = now, bootstrap
        self.stop = (lambda: False) if stop is None else stop
        self.issues = []
        self.current_schedule_checked = False
        self.collection_scope = None
        self.correction_scope = set()
        self.injury_window = None
        self.pregame_scope = None
        self.prefer_scoreboard = False
        self.enrich_archived_finals = True
        self.startup_recovery = False
        self.startup_deadline = None
        self.startup_recovery_interrupted = False
        self.startup_missing_games = set()
        self.startup_recovered_games = set()

    @property
    def season(self):
        return season_for(timestamp(self.now()).tz_convert(EASTERN).date())

    def _append(self, **tables):
        return self.store.append({key: value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
                                  for key, value in tables.items()})

    def _issue(self, source, error, *, kind="source", game_id=None):
        row = dict(source=source, message=str(error), kind=kind, game_id=game_id,
                   retrieved_at=self.now().isoformat())
        LOG.warning("%s%s: %s", source, f" ({game_id})" if game_id else "", error)
        self.issues.append(row)

    def _schedule(self, season):
        view = self.store.view()
        existing = {row["game_id"]: row for row in rows(latest(view.read("games"), ["game_id"]))}
        incoming = self.nba.schedule(season)
        if not incoming or len({row["game_id"] for row in incoming}) != len(incoming):
            raise ValueError("Schedule is empty or contains duplicate IDs")
        changed = []
        invalid = 0
        regular_count = 0
        for row in incoming:
            try:
                validate_game(row)
                if row["season"] != season:
                    raise ValueError("Schedule season does not match the request")
            except (ValueError, TypeError, KeyError) as error:
                self._issue(row.get("source", "schedule"), error, kind="validation", game_id=row.get("game_id"))
                invalid += 1
                continue
            row = row | _game_phase(row["game_id"])
            regular_count += row["regular_season"]
            previous = existing.get(row["game_id"])
            if previous and previous["status"] == "final" and row["status"] != "final":
                self._issue(row["source"], "Ignored a schedule downgrade from verified final",
                            kind="validation", game_id=row["game_id"])
                continue
            if previous is None or fingerprint([previous], PROVENANCE) != fingerprint([row], PROVENANCE):
                changed.append(row)
        if invalid == len(incoming):
            raise ValueError("No valid schedule records")
        self._append(games=changed, schedule_checks=[dict(
            season=season, count=len(incoming) - invalid, regular_count=regular_count, invalid=invalid,
            retrieved_at=max(row["retrieved_at"] for row in incoming), checked_at=self.now().isoformat(),
            source=incoming[0]["source"])])
        LOG.info("%s schedule: %s records, %s changes", season, len(incoming), len(changed))

    def schedule(self):
        if not self.current_schedule_checked:
            self.current_schedule_checked = True
            self._schedule(self.season)

    def _ingest(self, games):
        if not games:
            return set()
        view = self.store.view()
        versions = {row["game_id"]: row for row in rows(latest(view.read("box_versions"), ["game_id"]))}
        wanted = {game["game_id"] for game in games}
        player_frame = view.read("players")
        previous_players = defaultdict(list)
        if not player_frame.empty:
            for row in rows(player_frame.loc[player_frame.game_id.isin(wanted)]):
                version = versions.get(row["game_id"])
                if version and row["revision"] == version["revision"]:
                    previous_players[row["game_id"]].append(row)
        tables = defaultdict(list)
        for game in games:
            if self.stop():
                break
            if self.startup_deadline is not None and timestamp(self.now()) >= self.startup_deadline:
                self.startup_recovery_interrupted = True
                break
            gid = game["game_id"]
            observed = self.now().isoformat()
            try:
                if isinstance(self.nba, NbaSource):
                    enrich = self.enrich_archived_finals or (gid in versions and gid not in self.startup_missing_games)
                    players, teams = self.nba.box_score(game, enrich_archived=enrich)
                else:
                    players, teams = self.nba.box_score(game)
                observed = self.now().isoformat()
                players = [derived_stats(row) for row in players]
                teams = [derived_stats(row) for row in teams]
                validate_box(game, players, teams)
            except CollectionDeadline:
                self.startup_recovery_interrupted = True
                break
            except SOURCE_ERRORS as error:
                kind = "validation" if isinstance(error, (ValueError, TypeError, KeyError)) else "source"
                self._issue("final box score", error, kind=kind, game_id=gid)
                tables["box_checks"].append(dict(game_id=gid, success=False, attempted_at=observed,
                                                 message=str(error)))
                continue
            players.sort(key=lambda row: row["player_id"])
            teams.sort(key=lambda row: row["team_id"])
            digest = fingerprint([*players, *teams], PROVENANCE)
            previous = versions.get(gid)
            tables["box_checks"].append(dict(game_id=gid, success=True, attempted_at=observed, message=None))
            if previous and digest == previous.get("digest") and gid not in self.startup_missing_games:
                continue
            revision = fingerprint([dict(game_id=gid, observed_at=observed, digest=digest,
                                         parent=previous["revision"] if previous else None)])
            match_context = {key: game.get(key) for key in (
                "game_date", "season", "tipoff_at", "completed_at", "venue_name", "venue_latitude",
                "venue_longitude", "venue_timezone", "game_minutes", "overtime_periods", "neutral_site",
            ) if game.get(key) is not None} | _game_phase(gid)
            for name, group in (("players", players), ("teams", teams)):
                tables[name].extend(match_context | row | {"revision": revision, "observed_at": observed}
                                    for row in group)
            tables["box_versions"].append(dict(
                game_id=gid, digest=digest, revision=revision, retrieved_at=observed,
                previous_revision=previous["revision"] if previous else None,
                reason="correction" if previous else "new", player_count=len(players),
                source=teams[0]["source"]))
            tables["lineups"].extend(_lineup_rows(players, game, revision, observed))
            active_ids = {row["player_id"] for row in players}
            tables["player_removals"].extend(
                row | {"revision": revision, "observed_at": observed, "deleted": True}
                for row in previous_players[gid] if row["player_id"] not in active_ids)
        self._append(**tables)
        if tables["box_versions"]:
            LOG.info("Stored %s new or revised final box scores", len(tables["box_versions"]))
        return {row["game_id"] for row in tables["box_versions"]}

    def _candidates(self, *, historical):
        view = self.store.view()
        games = latest(view.read("games"), ["game_id"])
        if games.empty:
            return []
        candidates = games.loc[games.status.eq("final") & (games.season.ne(self.season) if historical else
                                                          games.season.eq(self.season))]
        startup = self.startup_recovery and not historical
        if self.collection_scope is not None and not historical and not startup:
            candidates = candidates.loc[candidates.game_id.isin(self.collection_scope | self.correction_scope)]
        if candidates.empty:
            return []
        stored_teams = latest_box(view, "teams")
        stored_players = latest_box(view, "players")
        team_groups = (set(stored_teams.groupby("game_id").team_id.nunique().loc[lambda counts: counts.eq(2)].index)
                       if not stored_teams.empty else set())
        player_groups = (set(stored_players.loc[stored_players.played.eq(True)].groupby("game_id")
                             .team_id.nunique().loc[lambda counts: counts.eq(2)].index)
                         if not stored_players.empty else set())
        previous = team_groups & player_groups
        if startup and previous:
            versions = latest(view.read("box_versions"), ["game_id"])
            previous &= set(candidates.game_id) & _keys(versions, "game_id")
            if "player_count" in versions:
                recorded_counts = versions.loc[versions.game_id.isin(previous)].set_index("game_id").player_count.dropna()
                player_counts = stored_players.loc[stored_players.game_id.isin(previous)].groupby("game_id").player_id.nunique()
                previous -= set(recorded_counts.loc[recorded_counts.ne(player_counts.reindex(recorded_counts.index))].index)
        checks = {row["game_id"]: row for row in rows(latest(view.read("box_checks"), ["game_id"]))}
        now = timestamp(self.now())
        day = now.tz_convert(EASTERN).date()
        selected = []
        for game in rows(candidates):
            game_date = pd.Timestamp(game["game_date"]).date()
            if game.get("tipoff_at") and timestamp(game["tipoff_at"]) >= now:
                continue
            if game_date > day:
                continue
            gid, recent = game["game_id"], game_date >= day - timedelta(days=self.settings.correction_days)
            missing = gid not in previous
            if startup and missing:
                self.startup_missing_games.add(gid)
            if self.collection_scope is not None and not historical:
                allowed = self.collection_scope if missing else self.correction_scope
                if gid not in allowed and not (startup and missing):
                    continue
            if not missing and (historical or (self.collection_scope is None and not recent)):
                continue
            check = checks.get(gid)
            cooldown = timedelta(hours=self.settings.correction_hours) if check and check["success"] else timedelta(minutes=30)
            startup_retry = startup and check and not check["success"] and gid not in (self.collection_scope or ())
            if check and (historical or self.collection_scope is None or not missing or startup_retry):
                if now - timestamp(check["attempted_at"]) < cooldown:
                    continue
            selected.append((not missing, -game_date.toordinal(), gid, game))
        return [entry[-1] for entry in sorted(selected)[:self.settings.max_games_per_run]]

    def completed(self):
        try:
            if self.prefer_scoreboard and self.collection_scope is not None:
                self._refresh_completed_statuses()
            else:
                self.schedule()
        except SOURCE_ERRORS as error:
            self._issue("current schedule", error)
        recovered = self._ingest(self._candidates(historical=False))
        self.startup_recovered_games = self.startup_missing_games & recovered
        self.startup_missing_games -= self.startup_recovered_games

    def _refresh_completed_statuses(self):
        if self.current_schedule_checked or not self.collection_scope:
            return
        games = latest(self.store.view().read("games"), ["game_id"])
        if games.empty:
            self.schedule()
            return
        open_games = rows(games.loc[games.game_id.isin(self.collection_scope)
                                    & games.status.isin({"scheduled", "in_progress", "unknown"})])
        if not open_games:
            return
        if not hasattr(self.nba, "game_statuses"):
            self.schedule()
            return
        observed = []
        for game in self.nba.game_statuses(open_games):
            try:
                validate_game(game)
            except (ValueError, TypeError, KeyError) as error:
                self._issue("NBA daily scoreboard", error, kind="validation", game_id=game.get("game_id"))
                continue
            observed.append(game | _game_phase(game["game_id"]))
        self._append(games=observed)
        if len(observed) < len(open_games):
            self.schedule()  # A delayed or previous-day game may be absent from today's scoreboard.

    def reconcile(self):
        view = self.store.view()
        checks = {row["season"]: row for row in rows(latest(view.read("schedule_checks"), ["season"]))}
        current_start = int(self.season[:4])
        now = timestamp(self.now())
        for year in range(self.settings.historical_start, current_start):
            if self.stop():
                return
            season = f"{year}-{(year + 1) % 100:02d}"
            row = checks.get(season)
            if row and not row["invalid"] and now - timestamp(row["retrieved_at"]) < timedelta(days=30):
                regular_count = row.get("regular_count")
                if (row["count"] if regular_count is None else regular_count) == 1230:
                    continue
            try:
                self._schedule(season)
            except SOURCE_ERRORS as error:
                self._issue(f"{season} schedule", error)
        self._ingest(self._candidates(historical=True))
        if hasattr(self.nba, "historical_teams"):
            self._enrich_teams(current_start)

    def _enrich_teams(self, current_start):
        view = self.store.view()
        games = latest(view.read("games"), ["game_id"])
        versions = latest(view.read("box_versions"), ["game_id"])
        covered = _keys(view.read("team_enrichment_checks"), "season")
        if games.empty or versions.empty:
            return
        seeded = set(versions.loc[versions.revision.eq("seed"), "game_id"])
        for year in range(self.settings.historical_start, current_start):
            season = f"{year}-{(year + 1) % 100:02d}"
            if season in covered or self.stop():
                continue
            subset = games.loc[games.season.eq(season) & games.game_id.isin(seeded)]
            if subset.empty:
                continue
            try:
                incoming = self.nba.historical_teams(season, rows(subset))
                collected = self.now().isoformat()
                accepted = [derived_stats(row) | {"observed_at": collected, "revision": f"historical:{season}",
                                                    "team_stats_source": "reported_archive"} for row in incoming]
                built = {row["game_id"] for row in accepted}
                if len(built) != len(subset):
                    self._issue(f"{season} historical team statistics",
                                f"Archive covers {len(built)} of {len(subset)} seeded games")
                original = view.read("team_enrichment")
                known = set(original.game_id) if not original.empty else set()
                self._append(team_enrichment=[row for row in accepted if row["game_id"] not in known],
                             team_enrichment_checks=[dict(season=season, rows=len(accepted), retrieved_at=collected)]
                             if len(built) == len(subset) else [])
            except SOURCE_ERRORS as error:
                self._issue(f"{season} historical team statistics", error)

    def rosters(self):
        previous = current_rosters(self.store.view().read("rosters"))
        incoming = self.nba.rosters(self.season)
        if not incoming:
            raise ValueError("The source returned no roster rows")
        grouped = defaultdict(list)
        for row in incoming:
            grouped[row["team_id"]].append(row)
        accepted, changes = [], []
        valid_teams = 0
        adds, drops = defaultdict(list), defaultdict(list)
        for team, group in grouped.items():
            try:
                team_id(team)
                if len({player_id(row["player_id"]) for row in group}) != len(group):
                    raise ValueError("Duplicate player IDs in one team roster")
                if len(group) < 5:
                    raise ValueError("Roster snapshot is incomplete")
                for row in group:
                    validate_times(row)
                    if not row["player_name"]:
                        raise ValueError("Player name is empty")
            except (ValueError, KeyError, TypeError) as error:
                self._issue("roster", error, kind="validation")
                continue
            valid_teams += 1
            old = previous.loc[previous.team_id.eq(team)] if not previous.empty else previous
            old_stamp = old.retrieved_at.max() if not old.empty else ""
            new_stamp = max(row["retrieved_at"] for row in group)
            old_event = old.get("event_time", pd.Series(dtype=str)).dropna().max()
            new_event = max((row["event_time"] for row in group if row.get("event_time")), default=None)
            if old_stamp and timestamp(new_stamp) < timestamp(old_stamp):
                continue
            if pd.notna(old_event) and new_event is not None and timestamp(new_event) < timestamp(old_event):
                continue
            identifier = fingerprint(sorted(group, key=lambda row: row["player_id"]), PROVENANCE)
            old_members = rows(old.drop(columns=["snapshot_id"])) if not old.empty else []
            old_identifier = fingerprint(sorted(old_members, key=lambda row: row["player_id"]), PROVENANCE)
            if not old.empty and identifier == old_identifier:
                continue
            accepted.extend(row | {"snapshot_id": identifier} for row in group)
            old_ids, new_ids = _keys(old, "player_id"), {row["player_id"] for row in group}
            if not old.empty:
                for change, difference, mapping in (("added", new_ids - old_ids, adds),
                                                     ("removed", old_ids - new_ids, drops)):
                    for pid in difference:
                        mapping[pid].append(team)
                        changes.append(dict(player_id=pid, team_id=team, change=change, retrieved_at=new_stamp))
        for pid in adds.keys() & drops.keys():
            if len(adds[pid]) == len(drops[pid]) == 1 and adds[pid] != drops[pid]:
                changes.append(dict(player_id=pid, team_id=adds[pid][0], previous_team_id=drops[pid][0],
                                    change="observed_team_change", retrieved_at=self.now().isoformat()))
        if not valid_teams:
            raise ValueError("No valid team roster snapshots")
        self._append(rosters=accepted, roster_changes=changes, roster_checks=[
            dict(source=incoming[0]["source"], retrieved_at=max(row["retrieved_at"] for row in incoming),
                 checked_at=self.now().isoformat(), team_count=valid_teams)])

    def injuries(self):
        view = self.store.view()
        games = latest(view.read("games"), ["game_id"])
        if games.empty:
            return
        history = latest_box(view, "players")
        cutoff = timestamp(self.now()).tz_convert(EASTERN).date() - timedelta(days=60)
        if not history.empty:
            history = history.loc[history.game_date.ge(cutoff.isoformat())]
        known = _keys(view.read("injury_reports"), "report_id")
        lookback, limit = self.injury_window or (self.settings.injury_lookback_hours, self.settings.injury_max_reports)
        incoming = self.injury.reports(
            rows(games.loc[games.season.eq(self.season)]), rows(view.read("rosters")),
            player_history=rows(history), known_report_ids=known,
            lookback_hours=lookback, max_reports=limit,
        )
        for failure in self.injury.failures:
            self._issue("NBA injury reports", failure)
        accepted, failed_reports = [], set()
        for row in incoming:
            try:
                validate_times(row)
                timestamp(row["published_at"])
                if row.get("player_id") is not None:
                    player_id(row["player_id"])
                if row.get("team_id") is not None:
                    team_id(row["team_id"])
            except (ValueError, TypeError, KeyError) as error:
                self._issue("NBA injury reports", error, kind="validation", game_id=row.get("game_id"))
                failed_reports.add(row.get("report_id"))
                continue
            accepted.append(row)
        self._append(injuries=[row for row in accepted if row["report_id"] not in failed_reports],
                     injury_reports=[dict(report_id=report_id, retrieved_at=self.now().isoformat())
                                     for report_id in self.injury.successful_reports if report_id not in failed_reports])

    def lineups(self):
        from src.phase1.pregame import project_lineups, read_bulletin
        from src.phase1.sources import SOURCE_ERRORS, validate_lineups

        view = self.store.view()
        games, now = latest(view.read("games"), ["game_id"]), timestamp(self.now())
        if games.empty:
            return
        upcoming = [row for row in rows(games.loc[games.status.eq("scheduled")]) if row["tipoff_at"]
                    and now < timestamp(row["tipoff_at"]) <= now + timedelta(hours=self.settings.feature_horizon_hours)
                    and (self.pregame_scope is None or row["game_id"] in self.pregame_scope)]
        if not upcoming:
            return
        stored = view.read("lineups")
        rosters = view.read("rosters")
        game_map = {game["game_id"]: game for game in upcoming}
        known = _keys(stored, "row_id") if "row_id" in stored else set()
        try:
            authorized = self.nba.lineups(upcoming, rows(current_rosters(rosters)))
        except SOURCE_ERRORS as error:
            self._issue("authorized pregame lineup", error)
            authorized = []
        try:
            bulletins, workload = read_bulletin(getattr(self.settings, "pregame_bulletin", None), upcoming, now)
        except (OSError, ValueError, TypeError, KeyError) as error:
            self._issue("local pregame bulletin", error, kind="validation")
            bulletins, workload = [], []
        projected = project_lineups(view, upcoming, rosters, now, stored_lineups=stored)
        local = validate_lineups([*projected, *bulletins], game_map, now)
        accepted = []
        for row in [*authorized, *local]:
            try:
                validate_times(row)
                player_id(row["player_id"])
                team_id(row["team_id"])
                game = game_map.get(row["game_id"])
                if (game is None or row["team_id"] not in {game["home_team_id"], game["away_team_id"]}
                        or row["status"] not in {"projected", "confirmed", "unknown"}):
                    raise ValueError("Invalid pregame lineup game, team or status")
                tipoff = timestamp(game["tipoff_at"])
                if timestamp(row["retrieved_at"]) >= tipoff or (row.get("published_at") and
                                                                timestamp(row["published_at"]) >= tipoff):
                    raise ValueError("Lineup was not known before tipoff")
            except (ValueError, TypeError, KeyError) as error:
                self._issue("pregame lineup", error, kind="validation", game_id=row.get("game_id"))
                continue
            row_id = fingerprint([row], {"retrieved_at", "observed_at"})
            if row_id not in known:
                accepted.append(row | {"row_id": row_id})
                known.add(row_id)
        workload_known = _keys(view.read("pregame_workload"), "row_id") if workload else set()
        workload_rows = []
        for row in workload:
            row_id = fingerprint([row], {"retrieved_at", "available_at"})
            if row_id not in workload_known:
                workload_rows.append(row | {"row_id": row_id})
                workload_known.add(row_id)
        self._append(lineups=accepted, pregame_workload=workload_rows)

    def features(self):
        from src.phase1.features import FEATURE_VERSION, LEGACY_FINAL_HOUR, FeatureBuilder

        view, now = self.store.view(), timestamp(self.now())
        games = latest(view.read("games"), ["game_id"])
        rosters = current_rosters(view.read("rosters"))
        if games.empty or rosters.empty:
            return
        rosters_by_team = {team: rows(group) for team, group in rosters.groupby("team_id")}
        upcoming = [row for row in rows(games.loc[games.status.eq("scheduled")]) if row["tipoff_at"]
                    and now < timestamp(row["tipoff_at"]) <= now + timedelta(hours=self.settings.feature_horizon_hours)]
        if not upcoming:
            return
        previous = {row["game_id"]: row["inputs"] for row in rows(latest(view.read("feature_runs"), ["game_id"]))}
        injuries, lineups = view.read("injuries"), view.read("lineups")
        players = regular_history(pd.concat([view.read("players"), view.read("player_removals")], ignore_index=True))
        teams = regular_history(pd.concat([view.read("teams"), view.read("team_enrichment")], ignore_index=True))
        team_versions = _version_keys(teams, "team_id")
        player_versions = _version_keys(players, "player_id")
        queries, builds = [], []
        local = now.tz_convert(EASTERN).tz_localize(None)
        fallback_day = (local - timedelta(hours=LEGACY_FINAL_HOUR)).date().isoformat()
        for game in upcoming:
            gid = game["game_id"]
            sides = game["home_team_id"], game["away_team_id"]
            roster = [row for team in sides for row in rosters_by_team.get(team, [])]
            game_injuries = injuries.loc[injuries.game_id.eq(gid)] if not injuries.empty else injuries
            game_lineups = lineups.loc[lineups.game_id.eq(gid)] if not lineups.empty else lineups
            # Hash the inputs of this matchup only. New games on other teams do not
            # rebuild it unless they alter history for one of its rostered players.
            inputs = fingerprint([{
                "game": fingerprint([game], PROVENANCE), "version": FEATURE_VERSION,
                "date": local.date().isoformat(), "legacy_boundary": fallback_day,
                "thresholds": self.settings.thresholds,
                "roster": [(row["team_id"], row["player_id"], row.get("position"), row["snapshot_id"]) for row in roster],
                "injuries": fingerprint(rows(game_injuries)), "lineups": fingerprint(rows(game_lineups)),
                "player_revisions": [player_versions.get(row["player_id"]) for row in roster],
                "team_revisions": [team_versions.get(team) for team in sides],
            }])
            if previous.get(gid) == inputs:
                continue
            builds.append(dict(game_id=gid, inputs=inputs, cutoff_at=now.isoformat()))
            for row in roster:
                home = row["team_id"] == sides[0]
                queries.append(game | {"cutoff_at": now.isoformat(), "player_id": row["player_id"],
                                       "player_name": row["player_name"], "team_id": row["team_id"], "opponent_id": sides[int(home)], "home": home})
        if queries:
            builder = FeatureBuilder(_history_context(players, games), _history_context(teams, games),
                                     view.read("rosters"), injuries, lineups, thresholds=self.settings.thresholds)
            frame = builder.build(queries)
            coverage = {}
            for gid, group in frame.groupby("game_id"):
                numeric = group.select_dtypes("number")
                coverage[gid] = dict(snapshot_count=len(group), populated_values=int(numeric.notna().to_numpy().sum()),
                                     possible_values=numeric.size)
            self._append(features=frame, feature_runs=[
                entry | coverage.get(entry["game_id"], {"snapshot_count": 0}) for entry in builds])
            LOG.info("Prepared %s player feature snapshots for %s matchups", len(frame), len(builds))

    def enrich_history(self, seasons):
        """Upgrade seeded box scores in explicitly selected seasons using public archives."""
        for season in seasons:
            if self.stop():
                break
            view = self.store.view()
            games = latest(view.read("games"), ["game_id"])
            versions = latest(view.read("box_versions"), ["game_id"])
            legacy = _keys(versions.loc[versions.revision.eq("seed")], "game_id") if not versions.empty else set()
            batch = games.loc[games.season.eq(season) & games.status.eq("final") & games.game_id.isin(legacy)]
            for offset in range(0, len(batch), 400):
                if self.stop():
                    break
                self._ingest(rows(batch.iloc[offset: offset + 400]))

    def run(self, jobs, *, enrich_seasons=(), already_locked=False, collection_scope=None,
            correction_scope=(), injury_window=None, publish_quality=True, pregame_scope=None,
            prefer_scoreboard=False, enrich_archived_finals=True, startup_recovery=False, startup_deadline=None):
        from src.phase1.quality import write_report

        with (nullcontext() if already_locked else job_lock(self.settings.root)):
            self.collection_scope = None if collection_scope is None else set(collection_scope)
            self.correction_scope = set(correction_scope)
            self.injury_window = injury_window
            self.pregame_scope = None if pregame_scope is None else set(pregame_scope)
            self.prefer_scoreboard = prefer_scoreboard
            self.enrich_archived_finals = enrich_archived_finals
            self.startup_recovery = startup_recovery
            self.startup_deadline = startup_deadline
            self.startup_recovery_interrupted = False
            self.startup_missing_games = set()
            self.startup_recovered_games = set()
            if isinstance(self.store, ParquetStore):
                self.store.recover()
            if self.store.view().read("games").empty:
                self.store.append(self.bootstrap(self.now()))
            self.issues.clear()
            self.current_schedule_checked = False
            if hasattr(self.nba, "begin_update"):
                self.nba.begin_update()
            # Reconciliation can supply histories used by the features in this run.
            order = ("schedule", "completed", "reconcile", "rosters", "injuries", "lineups", "features", "quality")
            results = {}
            for name in order:
                if name not in jobs or self.stop():
                    continue
                start = self.now().isoformat()
                offset = len(self.issues)
                collector = getattr(self.nba, "http", None)
                start_failures = len(collector.failures) if hasattr(collector, "failures") else 0
                failure = None
                try:
                    if name != "quality":
                        getattr(self, name)()
                    if name == "reconcile" and enrich_seasons:
                        self.enrich_history(enrich_seasons)
                except SOURCE_ERRORS as error:
                    failure = str(error)
                    self._issue(name, error)
                    LOG.debug("Job failed", exc_info=True)
                if hasattr(collector, "failures"):
                    for issue in collector.failures[start_failures:]:
                        self._issue(issue["source"], issue["message"])
                status = "failed" if failure else "partial" if len(self.issues) != offset else "ok"
                results[name] = status
                self._append(runs=[dict(job=name, started_at=start, finished_at=self.now().isoformat(),
                                        status=status, successful=failure is None, message=failure)],
                             issues=self.issues[offset:])
                if name == "quality":
                    write_report(self.store, self.season, self.now(), self.settings.feature_horizon_hours)
            # Keep dashboard freshness on every writer run even when a daily quality job is not due.
            if publish_quality and results and "quality" not in results:
                write_report(self.store, self.season, self.now(), self.settings.feature_horizon_hours)
            return results


def _version_keys(frame, key):
    if frame.empty:
        return {}
    return frame.groupby(key, sort=False).revision.agg(lambda values: sha256("|".join(values.unique()).encode()).hexdigest()).to_dict()


def _history_context(history, games):
    if history.empty:
        return history
    context = games.reindex(columns=["game_id", "tipoff_at", "venue_latitude", "venue_longitude", "venue_timezone",
                                     "game_minutes", "overtime_periods", "neutral_site", "venue_name"])
    result = history.merge(context, on="game_id", how="left", suffixes=("", "__schedule"))
    for field in context.columns:
        inherited = f"{field}__schedule"
        if inherited in result:
            result[field] = result[field].combine_first(result.pop(inherited))
    return result
