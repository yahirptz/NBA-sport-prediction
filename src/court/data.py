"""Point-in-time, local read paths shared by the CourtPredict pages."""
from dataclasses import dataclass
from datetime import timedelta
import json
from pathlib import Path
import tomllib

import pandas as pd
import streamlit as st

from src.phase1.config import season_for
from src.phase1.pipeline import rows
from src.phase1.sources import cached_cup_finals
from src.phase1.storage import ParquetView, ParquetStore, latest, latest_box, timestamp, utc_now
from src.phase1.validation import TEAM_IDS
from src.phase2.ledger import Ledger
from src.phase2.config import current_api_mode
from src.phase2.prediction import _roster
from src.phase3.distribution import COMBINATIONS
from src.phase2.targets import DOUBLE_FIELDS, OPERATORS
from src.phase4.analysis import AnalysisStore, replay_player
from src.phase4.config import PropSettings
from src.phase4.paper import PaperLedger

TEAMS = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons", "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans", "NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAN": "San Antonio Spurs", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}
STATS = {
    "pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3m": "Three-pointers", "pts_reb_ast": "PRA",
    "stl": "Steals", "blk": "Blocks", "tov": "Turnovers", "minutes": "Minutes", "pts_reb": "Points + rebounds",
    "pts_ast": "Points + assists", "reb_ast": "Rebounds + assists", "stl_blk": "Steals + blocks",
    "double_double": "Double-double", "triple_double": "Triple-double", "usage_pct": "Usage",
    "fgm": "Field goals made", "fga": "Field goal attempts", "fg3a": "Three-point attempts", "ftm": "Free throws made",
    "fta": "Free throw attempts", "oreb": "Offensive rebounds", "dreb": "Defensive rebounds",
    "fg2m": "Two-pointers made", "fg2a": "Two-point attempts",
}
SHORT_STATS = {"pts": "PTS", "reb": "REB", "ast": "AST", "fg3m": "3PM", "pts_reb_ast": "PRA", "minutes": "MIN",
               "stl": "STL", "blk": "BLK", "tov": "TOV", "usage_pct": "USG%"}
PRODUCTION_ROLES = {"champion", "frozen_reference"}


@dataclass(frozen=True)
class DashboardSettings:
    recommendations_per_page: int = 9
    overview_recommendations: int = 3
    overview_combinations: int = 3
    history_rows_per_page: int = 30
    upcoming_hours: int = 36
    teammate_min_games: int = 8
    media_cache: str = "data/phase1/media-cache"
    media_recheck_days: int = 30
    media_failure_hours: int = 24
    headshot_size: int = 256
    logo_size: int = 192

    def __post_init__(self):
        counts = (self.recommendations_per_page, self.overview_recommendations, self.overview_combinations,
                  self.history_rows_per_page, self.upcoming_hours, self.teammate_min_games,
                  self.media_recheck_days, self.media_failure_hours, self.headshot_size, self.logo_size)
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("Dashboard limits, cache intervals and image sizes must be positive integers")

    @classmethod
    def load(cls, path="court.toml"):
        path = Path(path)
        return cls(**tomllib.loads(path.read_text(encoding="utf-8")).get("dashboard", {})) if path.is_file() else cls()


@st.cache_resource(max_entries=32, show_spinner=False)
def _local_tables(marks, tables, box):
    view = ParquetView(marks)
    return tuple(latest_box(view, name) if box else view.read(name) for name in tables)


@st.cache_data(max_entries=128, show_spinner=False)
def _json_at(path, modified):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def read_json(path):
    path = Path(path)
    return _json_at(str(path), path.stat().st_mtime_ns) if path.is_file() else {}


@st.cache_resource(max_entries=48, show_spinner=False)
def shared_simulation(path, snapshot_id, player_id, samples, _record):
    """Reuse the original player-game draws across threshold and leg changes."""
    return replay_player(_record, player_id, simulations=samples)


@st.cache_data(max_entries=80, show_spinner=False)
def _analysis_at(path, environment, snapshot_id, modified):
    return AnalysisStore(path, environment).get(snapshot_id)


def stat_history(frame):
    if frame.empty:
        return frame
    data = frame.copy()
    for key, fields in COMBINATIONS.items():
        if set(fields) <= set(data):
            data[key] = data[list(fields)].sum(axis=1, min_count=len(fields))
    if set(DOUBLE_FIELDS) <= set(data):
        known = data[list(DOUBLE_FIELDS)].notna().all(axis=1)
        count = data[list(DOUBLE_FIELDS)].ge(10).sum(axis=1)
        data["double_double"] = count.ge(2).where(known).astype("Float64")
        data["triple_double"] = count.ge(3).where(known).astype("Float64")
    return data


def hits(frame, stat, operator, threshold):
    if frame.empty or stat not in frame:
        return 0, 0
    values = frame[stat].dropna()
    return int(OPERATORS[operator](values, threshold).sum()), len(values)


def hit_splits(played, stat, operator, threshold, *, season=None, opponent=None):
    subsets = {f"Last {n}": played.tail(n) for n in (5, 10, 15, 20)}
    if not played.empty:
        if season and "season" in played:
            subsets["Current season"] = played.loc[played.season.eq(season)]
        if "home" in played:
            subsets.update({"Home": played.loc[played.home.eq(True)], "Away": played.loc[played.home.eq(False)]})
        if opponent and "opponent" in played:
            subsets[f"vs {opponent}"] = played.loc[played.opponent.eq(opponent)]
    result = []
    for label, subset in subsets.items():
        count, n = hits(subset, stat, operator, threshold)
        result.append({"Period": label, "Hits": f"{count}/{n}" if n else "—", "Appearances": n,
                       "Historical rate": count / n if n else None})
    return result


def teammate_splits(played, boxes, teammate_id, *, minimum=8):
    """Compare verified teammate appearances and DNPs within matching team boxes."""
    if played.empty or boxes.empty or "played" not in boxes or "team_id" not in played:
        return None
    other = boxes.loc[boxes.player_id.eq(teammate_id), ["game_id", "team_id", "played"]].rename(
        columns={"played": "teammate_played"})
    paired = played.merge(other, on=["game_id", "team_id"], validate="one_to_one")
    included = (paired.loc[paired.teammate_played.eq(True)], paired.loc[paired.teammate_played.eq(False)])
    if any(len(group) < minimum for group in included):
        return None
    columns = [field for field in ("minutes", "usage_pct", "fga", "fg3a", "fta", "pts", "reb", "ast", "tov") if field in paired]
    return [{"Teammate": label, "Appearances": len(group)} | {
        field: float(group[field].mean()) if group[field].notna().sum() >= minimum else None for field in columns}
            for label, group in zip(("Played", "Did not play"), included, strict=True)]


class DashboardData:
    """Read the current store without invoking a collector or prediction worker."""

    def __init__(self, service, settings=None, *, now=None):
        self.service = service.with_mode(current_api_mode(service))
        self.settings = settings or DashboardSettings.load()
        self.root = service.phase1.root
        self.zone = service.phase1.timezone
        self.now = timestamp(utc_now() if now is None else now)
        self.date = self.now.tz_convert(self.zone).date()
        self.view = ParquetStore(self.root).view()
        self.ledger = Ledger(self.root, environment=service.environment)
        self.analyses = AnalysisStore(self.root, service.environment)
        self.paper = PaperLedger(self.root, environment=service.environment)
        self.props = PropSettings.load(service.prop_config)

    def tables(self, *names, box=False):
        needed = (*names, "box_versions") if box else names
        marks = tuple(commit for commit in self.view.commits if any((commit / f"{name}.parquet").is_file() for name in needed))
        return _local_tables(marks, names, box)

    def status(self, name):
        return read_json(self.root / f"{name}.json")

    def games(self):
        (frame,) = self.tables("games")
        season = season_for(self.date)
        has_cup = ({"game_type", "season"} <= set(frame.columns) and
                   (frame.game_type.eq("cup_final") & frame.season.eq(season)).any())
        if not has_cup:
            stored = set(frame.game_id) if not frame.empty else set()
            missing = [game for game in cached_cup_finals(self.root, season) if game["game_id"] not in stored]
            if missing:
                frame = pd.concat([frame, pd.DataFrame(missing)], ignore_index=True)
        if frame.empty:
            return frame
        return latest(frame, ["game_id"]).sort_values("tipoff_at", kind="stable")

    def slate(self, *, today=False):
        frame = self.games()
        if frame.empty:
            return []
        at = pd.to_datetime(frame.tipoff_at, utc=True, format="mixed", errors="coerce")
        during = at.dt.tz_convert(self.zone).dt.date.eq(self.date)
        if not today:
            during |= at.between(self.now, self.now + timedelta(hours=self.settings.upcoming_hours)) & frame.status.eq("scheduled")
        return rows(frame.loc[during])

    def records(self, games):
        records = {}
        if not self.analyses.path.is_file():
            return records
        modified = self.analyses.path.stat().st_mtime_ns
        for game in games:
            gid = game["game_id"]
            for item in self.analyses.listing(game_id=gid, limit=10):
                if timestamp(item["tipoff_at"]) != timestamp(game["tipoff_at"]):
                    continue
                records[gid] = _analysis_at(str(self.root), self.service.environment, item["snapshot_id"], modified)
                break
        return {key: value for key, value in records.items() if value}

    def roster(self, team, season):
        (frame,) = self.tables("rosters")
        if frame.empty:
            return frame
        return _roster(self.view, TEAM_IDS[team], season, self.now) if team in TEAM_IDS else frame.iloc[:0]

    def injuries(self, game_id=None, team_id=None):
        (frame,) = self.tables("injuries")
        if frame.empty:
            return frame
        if game_id is not None:
            frame = frame.loc[frame.game_id.eq(game_id)]
        if team_id is not None:
            frame = frame.loc[frame.team_id.eq(team_id)]
        frame = frame.copy()
        frame["published"] = pd.to_datetime(frame.published_at, utc=True, format="mixed", errors="coerce")
        retrieved = pd.to_datetime(frame.retrieved_at, utc=True, format="mixed", errors="coerce")
        frame = frame.loc[frame.published.le(self.now) & retrieved.le(self.now)]
        freshest = frame.sort_values(["published", "retrieved_at"], kind="stable").drop_duplicates(
            ["game_id", "team_id"], keep="last")
        return frame.merge(freshest[["game_id", "team_id", "report_id"]], on=["game_id", "team_id", "report_id"], how="inner")

    def history(self, player_id):
        (frame,) = self.tables("players", box=True)
        if frame.empty:
            return frame
        data = frame.loc[frame.player_id.eq(player_id) & frame.played.eq(True)]
        return stat_history(data.sort_values(["game_date", "game_id"], kind="stable"))

    def player_directory(self, records):
        names = {}
        (frame,) = self.tables("rosters")
        if not frame.empty:
            players = frame.sort_values("retrieved_at", kind="stable").drop_duplicates("player_id", keep="last")
            names.update(zip(players.player_id, players.player_name))
        for record in records.values():
            names.update((row["player_id"], row["player_name"]) for row in record["players"] if row.get("player_name"))
        return {int(key): value for key, value in names.items() if pd.notna(key) and pd.notna(value)}

    def team_history(self, team):
        (frame,) = self.tables("teams", box=True)
        if frame.empty:
            return frame
        home = frame.loc[frame.team.eq(team)].copy()
        allowed = [key for key in ("pts", "reb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "tov", "oreb", "dreb")
                   if key in frame]
        opponent = frame[["game_id", "team_id", *allowed]].rename(
            columns={"team_id": "opponent_id", **{key: f"{key}_allowed" for key in allowed}})
        return home.merge(opponent, on=["game_id", "opponent_id"], how="left", validate="one_to_one").sort_values("game_date")

    def simulation(self, record, player_id, samples=None):
        return shared_simulation(str(self.analyses.path), record["snapshot_id"], player_id,
                                 record["simulations"] if samples is None else samples, record)

    def next_prediction(self, game):
        from src.phase2.scheduler import pregame_jobs

        if not game.get("tipoff_at") or game.get("status") != "scheduled":
            return None
        pending = [timestamp(job.due_at) for job in pregame_jobs(game, self.service) if timestamp(job.due_at) > self.now]
        return min(pending, default=None)


def combine_cards(records, slate, *, allowed=(2, 3, 4)):
    game_index = {game["game_id"]: game for game in slate}
    result = []
    for gid, record in records.items():
        if gid not in game_index:
            continue
        official = {(row["player_id"], tuple((leg["stat"], leg["operator"], leg["threshold"]) for leg in row["legs"])): row["mode"]
                    for row in reversed(record.get("final_selections", [])) if row.get("status") != "reference"}
        for player in record["players"]:
            for item in player.get("combinations", []):
                if len(item["legs"]) not in allowed or item.get("support_reasons"):
                    continue
                valid = record.get("champion") == item.get("model_version") and record.get("champion") is not None
                identity = player["player_id"], tuple((leg["stat"], leg["operator"], leg["threshold"]) for leg in item["legs"])
                status = official.get(identity)
                result.append(item | {key: player.get(key) for key in ("player_name", "player_id", "team", "opponent",
                               "availability", "availability_evidence")} | {"game_id": gid, "tipoff_at": game_index[gid]["tipoff_at"],
                               "game_status": game_index[gid]["status"], "validation_status": "champion" if valid else "shadow",
                               "paper_mode": status, "selection_label": "Paper selection" if status == "paper" else
                               "Saved shadow" if status == "shadow" else "Research preview"})
    return sorted(result, key=lambda row: (row["validation_status"] == "champion", not row.get("paper_reasons"),
                                          row.get("effective_n", 0), row.get("donor_interval", [0, 1])[0]), reverse=True)
