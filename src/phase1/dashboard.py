"""Streamlit views for the local Phase 1 store and pipeline status."""
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from src.phase1.config import Settings
from src.phase1.quality import QUALITY_REPORT
from src.phase1.storage import JobBusy, ParquetStore, job_lock, latest, latest_box, timestamp
from src.phase1.validation import TEAM_IDS


CENTRAL = ZoneInfo("America/Chicago")
TEAM_CODES = {value: key for key, value in TEAM_IDS.items()}
AVAILABILITY = {"confirmed_available": "Confirmed available", "confirmed_unavailable": "Confirmed unavailable",
                "uncertain": "Uncertain availability", "missing": "Availability missing"}
STAT_FIELDS = {"game_date": "Game date", "team": "Team", "opponent": "Opponent", "started": "Actual role",
               "minutes": "Minutes", "pts": "PTS", "reb": "REB", "oreb": "OREB", "dreb": "DREB",
               "ast": "AST", "fg3m": "3PM", "stl": "STL", "blk": "BLK", "tov": "TOV", "pf": "Fouls",
               "fgm": "FGM", "fga": "FGA", "fg_pct": "FG%", "fg3a": "3PA", "fg3_pct": "3P%", "ftm": "FTM",
               "fta": "FTA", "ft_pct": "FT%", "efg_pct": "eFG%", "ts_pct": "TS%", "plus_minus": "+/−",
               "usage_pct": "Usage", "off_rating": "Offensive rating", "def_rating": "Defensive rating",
               "net_rating": "Net rating", "ast_pct": "Assist %", "reb_pct": "Rebound %", "tov_pct": "Turnover %",
               "pace": "Pace", "possessions": "Possessions",
               "advanced_source": "Advanced stats provenance"}


def _central(value):
    if pd.isna(value):
        return "Missing"
    try:
        return timestamp(value).tz_convert(CENTRAL).strftime("%b %d, %Y · %I:%M %p %Z")
    except (TypeError, ValueError):
        return "Missing"


def _pipeline_state(root):
    if not (root / "pipeline.lock").is_file():
        return "Idle"
    try:
        with job_lock(root):
            return "Idle"
    except JobBusy:
        return "Running"
    except OSError:
        return "Unknown"


def _request_update(root):
    command = [sys.executable, "-m", "src.phase1", "--root", str(root), "update", "--jobs",
               "completed", "rosters", "injuries", "lineups", "features", "quality"]
    return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _format_count(value):
    return f"{value:,}" if value is not None else "Missing"


def _show_coverage(report):
    injury, lineups = report.get("injuries", {}), report.get("lineups", {})
    advanced, features = report.get("advanced", {}), report.get("features", {})
    columns = st.columns(4)
    columns[0].metric("Games with a pregame injury report",
                      _format_count(injury.get("games_with_pregame_publication")))
    columns[0].caption(f"Latest publication · {_central(injury.get('latest_publication'))}")
    columns[1].metric("Games with actual starters", _format_count(lineups.get("actual_games")))
    columns[1].caption(f"Pregame lineups tracked for {_format_count(lineups.get('tracked_pregame_games'))} games")
    with_stats, total = advanced.get("with_any"), advanced.get("total")
    columns[2].metric("Player-games with advanced stats", f"{with_stats / total:.1%}" if total else "Missing")
    if total:
        columns[2].caption(f"{_format_count(with_stats)} of {_format_count(total)} appearances")
    columns[3].metric("Upcoming feature snapshots", _format_count(features.get("upcoming_snapshots")))
    completeness = features.get("populated_numeric_fraction")
    if completeness is not None:
        columns[3].caption(f"{completeness:.1%} of numeric feature values populated")


def _show_source_health(report):
    st.subheader("Data-source health")
    if jobs := report.get("jobs"):
        columns = {"job": "Job", "status": "Result", "finished_at": "Finished (Central)", "message": "Details"}
        data = pd.DataFrame(jobs).reindex(columns=columns)
        data["finished_at"] = data["finished_at"].map(_central)
        data["job"] = data["job"].str.capitalize()
        data["status"] = data["status"].map({"ok": "Succeeded", "partial": "Partial", "failed": "Failed"})
        st.dataframe(data.rename(columns=columns), hide_index=True)
    if issues := report.get("recent_issues"):
        columns = {"retrieved_at": "Recorded (Central)", "kind": "Category", "source": "Source",
                   "game_id": "Game ID", "message": "Issue"}
        data = pd.DataFrame(issues).reindex(columns=columns)
        data["retrieved_at"] = data["retrieved_at"].map(_central)
        with st.expander("Recent update failures and validation issues"):
            st.dataframe(data.rename(columns=columns), hide_index=True)
    for warning in report.get("warnings", []):
        st.warning(warning)
    if report.get("missing_games") or report.get("incomplete_games"):
        with st.expander("Missing and incomplete box scores"):
            if missing := report.get("missing_games"):
                columns = {"game_id": "Game ID", "season": "Season", "game_date": "Game date",
                           "away_team": "Away", "home_team": "Home"}
                st.dataframe(pd.DataFrame(missing).reindex(columns=columns).rename(columns=columns), hide_index=True)
            if incomplete := report.get("incomplete_games"):
                st.write("Incomplete game IDs", ", ".join(incomplete))


@st.fragment(run_every=15)
def _pipeline_summary(root):
    st.subheader("Data pipeline")
    status = _pipeline_state(root)
    process = st.session_state.get("phase1_update_process")
    if process is not None:
        exit_code = process.poll()
        if exit_code is None:
            status = "Running"
        elif exit_code == 2:
            st.info("An existing update is handling the pipeline. The second request was skipped.")
        elif exit_code != 0:
            st.warning("The manual update ended with an error. See the job results or pipeline log.")
    label, button = st.columns([3, 1])
    label.write(f"Pipeline status · **{status}**")
    if button.button("Run data update", disabled=status == "Running", key="phase1_update"):
        try:
            st.session_state["phase1_update_process"] = _request_update(root)
            st.rerun()
        except OSError as error:
            st.error(f"Could not start the update. {error}")
    try:
        report = json.loads((root / QUALITY_REPORT).read_text(encoding="utf-8"))
    except FileNotFoundError:
        st.info("Run a data update to generate the first Phase 1 report.")
        return
    except (OSError, ValueError) as error:
        st.warning(f"The local data report could not be read. {error}")
        return
    final = report.get("latest_completed_game") or {}
    matchup = f"{final['away_team']} at {final['home_team']}" if final.get("away_team") and final.get("home_team") else "Missing"
    season = report.get("current_season")
    counts = report.get("seasons", {}).get(season, {})
    st.caption(f"Quality report generated {_central(report.get('generated_at'))}. Upcoming counts reflect that snapshot.")
    first = st.columns(4)
    first[0].metric("Last successful update", _central(report.get("last_successful_update")))
    first[1].metric("Latest completed game stored", matchup)
    if final:
        first[1].caption(final.get("game_date", "Date missing"))
    first[2].metric("Upcoming games in snapshot", _format_count(report.get("upcoming_games")))
    first[3].metric("Missing final games", _format_count(len(report.get("missing_games", []))))
    second = st.columns(4)
    second[0].metric("Historical games stored", _format_count(report.get("games_stored")))
    second[1].metric("Player-game records", _format_count(report.get("player_game_records")))
    second[2].metric(f"{season or 'Current season'} player-games", _format_count(counts.get("player_records")))
    second[3].metric("Team-game records", _format_count(report.get("team_game_records")))
    _show_coverage(report)
    _show_source_health(report)


def _player_lines(view, player_id):
    records = view.read("lineups")
    if records.empty:
        return
    selected = records.loc[records.player_id.eq(player_id)].tail(10).iloc[::-1].copy()
    if "revision" in selected:
        revisions = latest(view.read("box_versions"), ["game_id"])
        if not revisions.empty:
            current = selected.game_id.map(revisions.set_index("game_id").revision)
            selected = selected.loc[selected.status.ne("actual") | selected.revision.eq(current)]
    if selected.empty:
        return
    selected["status"] = selected.status.map({"actual": "Actual starter", "confirmed": "Confirmed pregame starter",
                                              "projected": "Projected starter", "unknown": "Unknown"})
    for field in ("event_time", "published_at"):
        selected[field] = selected[field].map(_central)
    selected["team_id"] = selected.team_id.map(TEAM_CODES)
    columns = {"event_time": "Game tipoff (Central)", "team_id": "Team", "status": "Lineup status",
               "published_at": "Publication (Central)"}
    with st.expander("Lineup records"):
        st.dataframe(selected.reindex(columns=columns).rename(columns=columns), hide_index=True)


def _player_availability(view, player_id):
    injuries = view.read("injuries")
    st.markdown("**Recent availability reports**")
    st.caption("Statuses are tied to the listed game and publication. Availability stays unknown when information is missing.")
    selected = injuries.loc[injuries.player_id.eq(player_id)] if not injuries.empty else injuries
    if selected.empty:
        st.info("No availability report has been matched to this player.")
        return
    selected = selected.sort_values("published_at", ascending=False).head(12).copy()
    selected["availability"] = selected.availability.map(AVAILABILITY).fillna("Availability missing")
    published = pd.to_datetime(selected.published_at, utc=True, format="mixed", errors="coerce")
    tipoff = pd.to_datetime(selected.event_time, utc=True, format="mixed", errors="coerce")
    selected["timing"] = "Unknown timing"
    selected.loc[published.lt(tipoff), "timing"] = "Pregame publication"
    selected.loc[published.ge(tipoff), "timing"] = "At or after tipoff"
    for field in ("event_time", "published_at", "retrieved_at"):
        selected[field] = selected[field].map(_central)
    selected["team_id"] = selected.team_id.map(TEAM_CODES)
    columns = {"event_time": "Game tipoff (Central)", "team_id": "Team", "status": "NBA report status",
               "availability": "Availability", "description": "Reason", "published_at": "Published (Central)",
               "retrieved_at": "Retrieved (Central)", "timing": "Timing"}
    st.dataframe(selected.reindex(columns=columns).rename(columns=columns), hide_index=True)


def _player_overview(view):
    players = latest_box(view, "players")
    rosters = view.read("rosters")
    fields = ["player_id", "player_name"]
    identities = pd.concat([frame.reindex(columns=fields) for frame in (players, rosters)], ignore_index=True)
    identities = latest(identities.dropna(subset=fields), ["player_id"]).sort_values("player_name")
    if identities.empty:
        return
    st.subheader("Player data overview")
    identities["player_id"] = identities["player_id"].astype("int64")
    names = identities.set_index("player_id").player_name.to_dict()
    selected = st.selectbox("Player", names, format_func=lambda player: f"{names[player]} ({player})",
                            key="phase1_player")
    games = players.loc[players.player_id.eq(selected) & players.played.eq(True)] if not players.empty else players
    st.markdown("**Recent box scores**")
    if games.empty:
        st.info("No recorded appearances for this player.")
    else:
        st.caption(f"{len(games):,} recorded appearances. The table shows the most recent 15. Blank values are missing.")
        games = games.sort_values(["game_date", "game_id"], ascending=False).head(15).copy()
        games["started"] = games["started"].map({True: "Starter", False: "Bench"}).fillna("Missing")
        fields = {key: label for key, label in STAT_FIELDS.items() if key in games and
                  (label in {"Game date", "Team", "Opponent", "Actual role"} or games[key].notna().any())}
        percentages = ["FG%", "3P%", "FT%", "eFG%", "TS%", "Usage", "Assist %", "Rebound %", "Turnover %"]
        st.dataframe(games[list(fields)].rename(columns=fields), hide_index=True,
                     column_config={column: st.column_config.NumberColumn(format="percent")
                                    for column in percentages})
    _player_availability(view, selected)
    _player_lines(view, selected)


def render_data_status(root=None):
    """Render the Phase 1 status and player views on demand."""
    root = Settings.load().root if root is None else Path(root)
    _pipeline_summary(root)
    if (root / "commits").is_dir():
        _player_overview(ParquetStore(root).view())
        st.caption("The existing prediction models use their original feature set. Phase 1 features are stored separately.")
