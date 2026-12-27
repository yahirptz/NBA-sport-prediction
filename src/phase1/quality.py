"""Data quality metrics, freshness and coverage for the independent pipeline."""
from datetime import timedelta
import json

import pandas as pd

from src.phase1.storage import atomic_bytes, latest, latest_box, timestamp

QUALITY_REPORT = "quality.json"
ADVANCED = ("usage_pct", "off_rating", "def_rating", "net_rating", "ast_pct", "reb_pct",
            "tov_pct", "pace", "possessions")


def report(view, current_season, now, horizon_hours=30):
    from src.phase1.pipeline import current_rosters, regular_history, rows

    games = latest(view.read("games"), ["game_id"])
    players, teams = latest_box(view, "players"), latest_box(view, "teams")
    status_counts = games.status.value_counts().to_dict() if not games.empty else {}
    played = players.loc[players.played.eq(True)] if not players.empty else players
    team_enrichment = view.read("team_enrichment")
    if not team_enrichment.empty:
        # The current-data view reflects historical official replacements.
        seed_games = set(teams.loc[teams.revision.eq("seed"), "game_id"]) if not teams.empty else set()
        teams = latest(pd.concat([teams, team_enrichment.loc[team_enrichment.game_id.isin(seed_games)]], ignore_index=True), ["game_id", "team_id"])
    now = timestamp(now)
    present = set(played.game_id) if not played.empty else set()
    player_counts = played.groupby("game_id").team_id.nunique() if not played.empty else pd.Series(dtype=int)
    team_counts = teams.groupby("game_id").team_id.nunique() if not teams.empty else pd.Series(dtype=int)
    finals = games.loc[games.status.eq("final")] if not games.empty else games
    missing = finals.loc[~finals.game_id.isin(present)] if not finals.empty else finals
    incomplete = sorted({key for key in present if player_counts.get(key, 0) != 2 or team_counts.get(key, 0) != 2})
    stored = finals.loc[finals.game_id.isin(present)].sort_values(["game_date", "game_id"]) if not finals.empty else finals
    if not stored.empty:
        complete = pd.to_datetime(stored.get("completed_at", pd.Series(index=stored.index, dtype=object)), utc=True, errors="coerce", format="mixed")
        tipoff = pd.to_datetime(stored.tipoff_at, utc=True, errors="coerce", format="mixed")
        stored = (stored.assign(sort_time=complete.fillna(tipoff))
                  .sort_values(["game_date", "sort_time", "game_id"], na_position="first").drop(columns="sort_time"))
    latest_stored = rows(stored.tail(1))
    future = games.loc[games.status.eq("scheduled")] if not games.empty else games
    if not future.empty:
        tips = pd.to_datetime(future.tipoff_at, utc=True, errors="coerce", format="mixed")
        future = future.loc[tips.gt(now)]
    soon = (future.loc[pd.to_datetime(future.tipoff_at, utc=True, errors="coerce", format="mixed")
                       .le(now + timedelta(hours=horizon_hours))] if not future.empty else future)
    issues, runs = view.read("issues"), view.read("runs")
    successful_retrievals = [
        view.read("schedule_checks").get("retrieved_at"), view.read("rosters").get("retrieved_at"),
        view.read("injury_reports").get("retrieved_at"), view.read("box_versions").get("retrieved_at"),
        view.read("roster_checks").get("retrieved_at"),
    ]
    successful_stamps = [timestamp(stamps.max()) for stamps in successful_retrievals
                         if stamps is not None and stamps.notna().any()]
    last_success = max(successful_stamps, default=None)
    roster = current_rosters(view.read("rosters"))
    injuries = view.read("injuries")
    lineups = view.read("lineups")
    upcoming_ids = set(soon.game_id) if not soon.empty else set()
    feature_runs = latest(view.read("feature_runs"), ["game_id"])
    feature_runs = feature_runs.loc[feature_runs.game_id.isin(upcoming_ids)] if not feature_runs.empty else feature_runs
    snapshots, populated, possible = 0, 0, 0
    if not feature_runs.empty and "snapshot_count" in feature_runs:
        snapshots = int(feature_runs.snapshot_count.sum())
        populated = int(feature_runs.populated_values.sum())
        possible = int(feature_runs.possible_values.sum())
    if not feature_runs.empty and ("snapshot_count" not in feature_runs or feature_runs.snapshot_count.isna().any()):
        # Migration for reports produced before feature_runs carried narrow coverage counts.
        old_ids = set(feature_runs.game_id) if "snapshot_count" not in feature_runs else set(
            feature_runs.loc[feature_runs.snapshot_count.isna(), "game_id"])
        features = view.read("features")
        if not features.empty:
            active = latest(features.loc[features.game_id.isin(old_ids)], ["game_id", "player_id"])
            numeric = active.select_dtypes("number")
            snapshots += len(active)
            populated += int(numeric.notna().to_numpy().sum())
            possible += numeric.size
    # Cover only records clearly classified as game-level observations.
    actual = lineups.loc[lineups.status.eq("actual")] if not lineups.empty else lineups
    if not actual.empty:
        revisions = latest(view.read("box_versions"), ["game_id"])
        actual = actual.merge(revisions[["game_id", "revision"]], on=["game_id", "revision"], how="inner")
    pregame = lineups.loc[lineups.status.isin(["projected", "confirmed"])] if not lineups.empty else lineups
    lineup_status = {kind: int(pregame.loc[pregame.status.eq(kind), "game_id"].nunique()) if not pregame.empty else 0
                     for kind in ("confirmed", "projected")}
    upcoming_lineups = pregame.loc[pregame.game_id.isin(upcoming_ids)] if not pregame.empty else pregame
    if not upcoming_lineups.empty:
        publication = pd.to_datetime(upcoming_lineups.published_at, utc=True, errors="coerce", format="mixed")
        receipt = pd.to_datetime(upcoming_lineups.retrieved_at, utc=True, errors="coerce", format="mixed")
        fresh = publication.fillna(receipt).between(now - timedelta(hours=3), now) & receipt.le(now)
        fresh_games = int(upcoming_lineups.loc[fresh, "game_id"].nunique())
    else:
        fresh_games = 0
    work = view.read("pregame_workload")
    identified = injuries.loc[injuries.player_id.notna() & injuries.game_id.notna()] if not injuries.empty else injuries
    relevant = injuries.loc[injuries.game_id.notna()] if not injuries.empty else injuries
    if not relevant.empty:
        cutoff = relevant.game_id.map(games.set_index("game_id").tipoff_at)
        publication = pd.to_datetime(relevant.published_at, utc=True, errors="coerce", format="mixed")
        relevant = relevant.loc[publication.lt(pd.to_datetime(cutoff, utc=True, errors="coerce", format="mixed"))]
        if "submission_status" in relevant:
            relevant = relevant.loc[~relevant.submission_status.eq("not_yet_submitted").fillna(False)]
    season_rows = {}
    checks = latest(view.read("schedule_checks"), ["season"])
    checked = set(checks.season) if not checks.empty else set()
    if not games.empty:
        regular = regular_history(games)
        regular_players = regular_history(played)
        player_counts_by_season = regular_players.season.value_counts() if not regular_players.empty else {}
        for season, subset in regular.groupby("season"):
            finals_for_season = subset.loc[subset.status.eq("final")]
            count = int(finals_for_season.game_id.isin(present).sum())
            season_rows[season] = dict(
                schedule_records=len(subset), reconciled=season in checked,
                final_games=len(finals_for_season), stored_games=count, missing_games=len(finals_for_season) - count,
                player_records=int(player_counts_by_season.get(season, 0)),
                expected_regular_season_games=1230,
            )
    warnings = []
    if missing.shape[0] or incomplete:
        warnings.append("Some scheduled final games lack complete verified box scores.")
    if any(season not in checked for season in season_rows):
        warnings.append("Some seasons have only the seed schedule. Missing coverage may be understated.")
    elif any(season_rows[name]["schedule_records"] != 1230 for name in season_rows if name != current_season):
        warnings.append("A finished season has fewer or more than 1,230 scheduled records.")
    if len(future) and len(pregame) == 0:
        warnings.append("Pregame lineup data is currently missing.")
    roster_day = (roster.as_of_date.dropna().min() if "as_of_date" in roster else None)
    stale_roster_feed = pd.notna(roster_day) and pd.Timestamp(roster_day).date() < (
        now.tz_convert("America/New_York").date() - timedelta(days=1))
    if stale_roster_feed or (not roster.empty and timestamp(roster.retrieved_at.min()) < now - timedelta(days=1)):
        warnings.append("Some roster snapshots were collected over 24 hours ago.")
    if not teams.empty and "team_stats_source" in teams and teams.team_stats_source.eq("player_sum_estimate").any():
        warnings.append("Some historical team totals use sums of recorded player appearances.")
    if last_success is not None and last_success < now - timedelta(hours=24):
        warnings.append("The last collection job with usable output finished over 24 hours ago.")
    tasks = rows(latest(runs, ["job"])) if not runs.empty else []
    return dict(
        generated_at=now.isoformat(), current_season=current_season, last_successful_update=last_success.isoformat() if last_success else None, latest_completed_game=latest_stored[0] if latest_stored else None,
        upcoming_games=len(future), upcoming_within_feature_horizon=len(soon),
        games_stored=len(present), player_game_records=len(played), all_player_rows=len(players),
        team_game_records=len(teams), unique_players=int(played.player_id.nunique()) if not played.empty else 0,
        missing_games=rows(missing.reindex(columns=["game_id", "season", "game_date", "home_team", "away_team", "game_type"])),
        incomplete_games=incomplete, status_counts=status_counts, seasons=season_rows,
        duplicate_records=dict(
            player_games=int(players.duplicated(["game_id", "player_id"]).sum()) if not players.empty else 0,
            team_games=int(teams.duplicated(["game_id", "team_id"]).sum()) if not teams.empty else 0),
        invalid_records=int(issues.kind.eq("validation").sum()) if not issues.empty else 0,
        source_failures=int(issues.kind.eq("source").sum()) if not issues.empty else 0,
        recent_issues=rows(issues.tail(20).iloc[::-1]), jobs=tasks, warnings=warnings, roster_teams=int(roster.team_id.nunique()) if not roster.empty else 0,
        roster_oldest_retrieval=roster.retrieved_at.min() if not roster.empty else None,
        roster_oldest_source_date=roster_day if pd.notna(roster_day) else None,
        injuries=dict(reports=int(injuries.report_id.nunique()) if not injuries.empty else 0,
                      games_with_pregame_publication=int(relevant.game_id.nunique()) if not relevant.empty else 0,
                      identified_rows=len(identified), latest_publication=injuries.published_at.max() if not injuries.empty else None),
        lineups=dict(actual_games=int(actual.game_id.nunique()) if not actual.empty else 0,
                     tracked_pregame_games=int(pregame.game_id.nunique()) if not pregame.empty else 0,
                     latest_pregame_retrieval=pregame.retrieved_at.max() if not pregame.empty else None,
                     confirmed_games=lineup_status["confirmed"], projected_games=lineup_status["projected"],
                     upcoming_games_with_fresh_evidence=fresh_games,
                     upcoming_games_without_fresh_evidence=len(upcoming_ids) - fresh_games,
                     workload_report_rows=len(work)),
        advanced=dict(with_any=int(played.reindex(columns=ADVANCED).notna().any(axis=1).sum()), total=len(played),
                      by_stat={key: int(value) for key, value in played.reindex(columns=ADVANCED).notna().sum().items()}),
        features=dict(upcoming_snapshots=snapshots, populated_numeric_fraction=populated / possible if possible else None),
    )


def write_report(store, current_season, now, horizon_hours):
    payload = report(store.view(), current_season, now, horizon_hours)
    atomic_bytes(store.root / QUALITY_REPORT, json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode())
    return payload
