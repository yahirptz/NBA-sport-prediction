"""NBA CDN and NBA Stats archive adapters for NBA franchise games."""

from collections import defaultdict
from datetime import datetime, timezone
from io import BytesIO
import logging
import re
from typing import Protocol

import pandas as pd
from requests import RequestException

from src.nba_data import TEAM_SLUGS
from src.phase1.http import Collector
from src.phase1.validation import NBA_GAME_TYPES, game_type_for_id
from src.phase1.venues import arena_coordinates
from src.preprocess import STATS

SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
SCOREBOARD_URL = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
BOXSCORE_URL = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
ARCHIVE_URL = "https://basketball-data.billmill.org/nba/stats/{dataset}/season={end_year}/data.parquet"
EASTERN = "America/New_York"
LOG = logging.getLogger(__name__)

TEAM_CODES = dict(zip(TEAM_SLUGS, (
    "ATL BOS CLE NOP CHI DAL DEN GSW HOU LAC LAL MIA MIL MIN BKN NYK ORL IND PHI PHX "
    "POR SAC SAN OKC TOR UTA MEM WAS DET CHA"
).split(), strict=True))
ARCHIVE_TRADITIONAL = {
    "minutes": "min", "fg_pct": "fg_pct", "fg3_pct": "fg3_pct", "ft_pct": "ft_pct",
    **{stat: stat for stat in STATS if stat != "minutes"},
}
ARCHIVE_ADVANCED = {
    "usage_pct": "usg_pct", "off_rating": "off_rating", "def_rating": "def_rating",
    "net_rating": "net_rating", "ast_pct": "ast_pct", "reb_pct": "reb_pct",
    "tov_pct": "tm_tov_pct", "pace": "pace", "possessions": "poss",
    "efg_pct": "efg_pct", "ts_pct": "ts_pct",
}
LIVE_TRADITIONAL = {
    "pts": "points", "reb": "reboundsTotal", "oreb": "reboundsOffensive",
    "dreb": "reboundsDefensive", "ast": "assists", "stl": "steals", "blk": "blocks",
    "tov": "turnovers", "pf": "foulsPersonal", "plus_minus": "plusMinusPoints",
    "fgm": "fieldGoalsMade", "fga": "fieldGoalsAttempted", "fg_pct": "fieldGoalsPercentage",
    "fg3m": "threePointersMade", "fg3a": "threePointersAttempted",
    "fg3_pct": "threePointersPercentage", "ftm": "freeThrowsMade",
    "fta": "freeThrowsAttempted", "ft_pct": "freeThrowsPercentage",
}
SOURCE_ERRORS = (RequestException, OSError, ValueError, KeyError, TypeError)
REGULAR_SEASON = frozenset({"regular_season"})
CUP_FINAL = frozenset({"cup_final"})


class LineupProvider(Protocol):
    """An authorized feed must provide NBA IDs, timestamps and a source for every row."""

    def lineups(self, games: list[dict], rosters: list[dict]) -> list[dict]: ...


def season_for(now: datetime) -> str:
    date = pd.Timestamp(now).tz_convert(EASTERN)
    year = date.year - int(date.month < 7)
    return f"{year}-{(year + 1) % 100:02d}"


def utc_timestamp(value) -> str | None:
    """Require an original timezone for source timestamps."""
    if value is None or pd.isna(value) or str(value).startswith("1900"):
        return None
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"Missing timezone for {value!r}")
    return timestamp.tz_convert("UTC").isoformat()


def source_metadata(response, retrieved_at: datetime) -> dict:
    modified = response.headers.get("Last-Modified")
    return {
        "source": response.url,
        "retrieved_at": utc_timestamp(retrieved_at),
        "published_at": None,
        "source_updated_at": utc_timestamp(modified),
    }


def _nullable(value):
    return None if pd.isna(value) else value


def _official_status(status, text, postponed=False):
    description = (text or "").casefold()
    if "cancel" in description:
        return "canceled"
    if postponed or "postpon" in description or "suspend" in description:
        return "postponed"
    return {
        1: "scheduled", 2: "in_progress", 3: "final",
        "scheduled": "scheduled", "in_progress": "in_progress", "live": "in_progress",
        "final": "final", "postponed": "postponed", "canceled": "canceled", "cancelled": "canceled",
    }.get(status, "unknown")


def _schedule_row(season, game_id, home_id, away_id, tipoff, game_date, status, status_text,
                  venue, city, neutral, meta, *, game_type):
    ids = (int(home_id), int(away_id))
    if ids[0] == ids[1] or any(team_id not in TEAM_CODES for team_id in ids):
        raise ValueError(f"Invalid participants in {game_id}: {ids}")
    latitude, longitude, zone = arena_coordinates(venue, city)
    overtime = re.search(r"\b(\d+)?OT(\d+)?\b", status_text or "", re.I)
    overtime_periods = int(overtime[1] or overtime[2] or 1) if overtime else (0 if status == "final" else None)
    return {
        **meta, "game_id": game_id, "season": season, "game_date": game_date,
        "game_type": game_type, "regular_season": game_type == "regular_season",
        "status": status, "status_text": status_text, "tipoff_at": tipoff, "event_time": tipoff,
        "completed_at": None, "home_team_id": ids[0], "away_team_id": ids[1],
        "home_team": TEAM_CODES[ids[0]], "away_team": TEAM_CODES[ids[1]],
        "venue_name": venue, "venue_city": city, "neutral_site": neutral,
        "venue_latitude": latitude, "venue_longitude": longitude, "venue_timezone": zone,
        "overtime_periods": overtime_periods,
        "game_minutes": 48 + 5 * overtime_periods if overtime_periods is not None else None,
    }


def _external_preseason(game_type, home, away):
    return game_type == "preseason" and any(int(team) not in TEAM_CODES for team in (home, away))


def parse_official_schedule(payload, season: str, meta: dict, *, game_types=REGULAR_SEASON) -> list[dict]:
    league = payload["leagueSchedule"]
    if league["seasonYear"] != season or str(league["leagueId"]) not in {"00", "0"}:
        raise ValueError("NBA CDN schedule is for a different season or league")
    games = []
    for day in league["gameDates"]:
        for record in day["games"]:
            game_id = record["gameId"]
            game_type = game_type_for_id(game_id, season)
            if game_type not in game_types:
                continue
            home = record["homeTeam"]
            away = record["awayTeam"]
            if (not home.get("teamId") or not away.get("teamId")
                    or _external_preseason(game_type, home["teamId"], away["teamId"])):
                continue
            status_text = record.get("gameStatusText")
            postponed = str(record.get("postponedStatus") or "N").upper() in {"Y", "YES", "P", "POSTPONED"}
            tipoff = utc_timestamp(record.get("gameDateTimeUTC"))
            if game_types == CUP_FINAL and tipoff is None:
                continue
            game_date = (pd.Timestamp(tipoff).tz_convert(EASTERN).date().isoformat() if tipoff
                         else pd.Timestamp(day["gameDate"]).date().isoformat())
            game = _schedule_row(
                season, game_id, home["teamId"], away["teamId"], tipoff, game_date,
                _official_status(record["gameStatus"], status_text, postponed), status_text,
                record.get("arenaName"), record.get("arenaCity"), record.get("isNeutral") in {True, "Y", "1"},
                meta, game_type=game_type,
            )
            for side, team in (("home", home), ("away", away)):
                game[f"{side}_score"] = team.get("score") if game["status"] == "final" else None
            games.append(game)
    return _check_schedule(games, allow_empty="regular_season" not in game_types)


def parse_official_scoreboard(payload, games, meta):
    """Update only known matchups while retaining their schedule and venue context."""
    scoreboard = payload["scoreboard"]
    if str(scoreboard.get("leagueId")) not in {"00", "0"} or not isinstance(scoreboard["games"], list):
        raise ValueError("NBA scoreboard is for a different league or malformed")
    indexed = {game["game_id"]: game for game in games}
    matched = {}
    for record in scoreboard["games"]:
        game = indexed.get(record.get("gameId"))
        if game is None:
            continue
        home, away = record["homeTeam"], record["awayTeam"]
        if int(home["teamId"]) != game["home_team_id"] or int(away["teamId"]) != game["away_team_id"]:
            raise ValueError(f"Scoreboard participants disagree with game {game['game_id']}")
        if game["game_id"] in matched:
            raise ValueError(f"Duplicate game in NBA scoreboard: {game['game_id']}")
        if utc_timestamp(record.get("gameTimeUTC")) != utc_timestamp(game["tipoff_at"]):
            continue  # A changed start needs a new authoritative schedule row.
        status_text = record.get("gameStatusText")
        status = _official_status(record["gameStatus"], status_text)
        if status not in {"in_progress", "final", "canceled", "postponed"}:
            continue
        updated = game | meta | {"status": status, "status_text": status_text}
        if status == "final":
            periods = record.get("period")
            if type(periods) is not int or periods < 4 or any(type(team.get("score")) is not int for team in (home, away)):
                raise ValueError(f"NBA scoreboard final is missing scores or periods for game {game['game_id']}")
            updated |= {"home_score": home["score"], "away_score": away["score"],
                        "overtime_periods": periods - 4, "game_minutes": 48 + 5 * (periods - 4)}
        matched[game["game_id"]] = updated
    return list(matched.values())


def parse_archive_schedule(frame: pd.DataFrame, season: str, meta: dict, *, game_types=REGULAR_SEASON) -> list[dict]:
    games = []
    for record in frame.loc[frame["game_type"].isin(game_types)].to_dict("records"):
        game_id = record["game_id"]
        game_type = record["game_type"]
        if game_type_for_id(game_id, season) != game_type:
            raise ValueError(f"Unexpected {game_type.replace('_', '-')} game ID {game_id}")
        if pd.isna(record["home_team_id"]) or pd.isna(record["away_team_id"]):
            if record["status"] == "final":
                raise ValueError(f"Final game without two team IDs: {game_id}")
            continue  # Raw archive retains unassigned NBA Cup placeholders.
        if _external_preseason(game_type, record["home_team_id"], record["away_team_id"]):
            continue
        game_date = pd.Timestamp(record["game_date"]).date().isoformat()
        tipoff = utc_timestamp(record["start_time"])
        if game_types == CUP_FINAL and tipoff is None:
            continue
        status_text = _nullable(record["status_text"])
        games.append(_schedule_row(
            season, game_id, record["home_team_id"], record["away_team_id"], tipoff, game_date,
            _official_status(record["status"], status_text), status_text, _nullable(record["arena_name"]),
            _nullable(record["arena_city"]), bool(record["neutral_site"]), meta, game_type=game_type,
        ))
    return _check_schedule(games, allow_empty="regular_season" not in game_types)


def cached_cup_finals(root, season: str) -> list[dict]:
    """Read scheduled NBA Cup championship matchups for display from the local cache."""
    if not re.fullmatch(r"20\d{2}-\d{2}", season):
        return []
    end_year = int(season[:4]) + 1
    if season[-2:] != f"{end_year % 100:02d}":
        return []
    archive_url = ARCHIVE_URL.format(dataset="schedule", end_year=end_year)
    games = {}
    for url in (SCHEDULE_URL, archive_url):
        response = Collector.read_cached(root, url)
        if response is None:
            continue
        try:
            meta = source_metadata(response, response.collected_at)
            if meta["retrieved_at"] is None:
                continue
            if url == SCHEDULE_URL:
                records = parse_official_schedule(response.json(), season, meta, game_types=CUP_FINAL)
            else:
                archive = pd.read_parquet(BytesIO(response.content))
                if set(archive["season"]) != {end_year}:
                    continue
                records = parse_archive_schedule(archive, season, meta, game_types=CUP_FINAL)
        except (*SOURCE_ERRORS, AttributeError, OverflowError):
            continue
        for game in records:
            stored = games.get(game["game_id"])
            rank = game["status"] == "final", game["retrieved_at"]
            if stored is None or rank > (stored["status"] == "final", stored["retrieved_at"]):
                games[game["game_id"]] = game
    return sorted(games.values(), key=lambda row: (row["tipoff_at"], row["game_id"]))


def _check_schedule(games, *, allow_empty=False):
    if (not games and not allow_empty) or len({game["game_id"] for game in games}) != len(games):
        raise ValueError("Schedule has no matching NBA games or contains duplicate game IDs")
    return sorted(games, key=lambda game: (game["game_date"], game["game_id"]))


def _box_context(game, team_id, meta, *, home=None):
    if team_id not in {game["home_team_id"], game["away_team_id"]}:
        raise ValueError(f"Box score has a team outside the scheduled matchup: {team_id}")
    is_home = team_id == game["home_team_id"]
    if home is not None and is_home != home and not game.get("neutral_site"):
        raise ValueError(f"Box score home/away disagrees with schedule for team {team_id}")
    opponent = game["away_team_id"] if is_home else game["home_team_id"]
    game_type = game_type_for_id(game["game_id"], game.get("season"))
    competition = {"game_type": game_type, "regular_season": game_type == "regular_season"} if game_type else {}
    return {
        **meta, **competition, **{key: game.get(key) for key in (
            "game_id", "season", "game_date", "tipoff_at", "completed_at", "venue_name",
            "venue_latitude", "venue_longitude", "venue_timezone", "game_minutes", "overtime_periods",
            "neutral_site",
        )}, "event_time": game.get("tipoff_at"), "team_id": team_id, "team": TEAM_CODES[team_id],
        "opponent_id": opponent, "opp_team_id": opponent, "opponent": TEAM_CODES[opponent], "home": is_home,
    }


def _duration(value):
    if not value:
        return None
    parts = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", value)
    if parts is None or not any(parts.groups()):
        raise ValueError(f"Invalid NBA minutes duration {value!r}")
    hours, minutes, seconds = (float(part or 0) for part in parts.groups())
    return hours * 60 + minutes + seconds / 60


def _ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def _live_stats(raw):
    stats = {stat: raw.get(key) for stat, key in LIVE_TRADITIONAL.items()}
    stats["minutes"] = _duration(raw.get("minutes"))
    fga, fta, fgm, fg3m, pts = (stats[col] for col in ("fga", "fta", "fgm", "fg3m", "pts"))
    stats["efg_pct"] = _ratio(fgm + .5 * fg3m, fga) if fgm is not None and fg3m is not None else None
    stats["ts_pct"] = _ratio(pts, 2 * (fga + .44 * fta)) if fga is not None and fta is not None else None
    stats["shooting_rate_source"] = "estimated"
    return stats


def _live_bool(value):
    if str(value).casefold() in {"true", "1"}:
        return True
    if str(value).casefold() in {"false", "0"}:
        return False
    return None


def parse_official_boxscore(payload, game: dict, meta: dict) -> tuple[list[dict], list[dict]]:
    box = payload["game"]
    if box["gameId"] != game["game_id"] or _official_status(box["gameStatus"], box["gameStatusText"]) != "final":
        raise ValueError("NBA CDN box score does not identify the requested final game")
    period = box.get("period")
    if period is not None and int(period) >= 4:
        overtime = int(period) - 4
        game = game | {"game_minutes": 48 + 5 * overtime, "overtime_periods": overtime}
    teams, players = [], []
    for side in ("home", "away"):
        team = box[side + "Team"]
        context = _box_context(game, int(team["teamId"]), meta, home=side == "home")
        stats = _live_stats(team["statistics"])
        # Team total minutes sum five positions. Use individual rebounds and team
        # turnover counts with separately sourced dead-ball counts as extras.
        if stats["minutes"] is not None:
            stats["minutes"] /= 5
        extra = team["statistics"]
        stats["reb"] = extra.get("reboundsPersonal", stats["reb"])
        stats["tov"] = extra.get("turnoversTotal", stats["tov"])
        if stats["pts"] != team["score"]:
            raise ValueError(f"NBA CDN team score does not match reported points for {game['game_id']}")
        teams.append(context | stats | {"team_rebounds": extra.get("reboundsTeam")})
        for row in team["players"]:
            player_id = int(row["personId"])
            played = _live_bool(row.get("played"))
            if played is None:
                raise ValueError(f"Missing participation flag for player {player_id} in {game['game_id']}")
            stats = _live_stats(row["statistics"]) if played else {}
            players.append(context | stats | {
                "player_id": player_id, "player_name": row["name"], "played": played,
                "started": _live_bool(row.get("starter")),
                "starter_source": meta["source"], "starter_retrieved_at": meta["retrieved_at"],
                "participation_reason": row.get("notPlayingDescription"),
            })
    return players, teams


def _archive_stats(row, *, player):
    stats = {stat: _nullable(row.get(key)) for stat, key in ARCHIVE_TRADITIONAL.items()}
    advanced = {stat: _nullable(row.get(key)) for stat, key in ARCHIVE_ADVANCED.items()}
    if player and advanced["tov_pct"] is not None:
        advanced["tov_pct"] /= 100  # NBA Stats player responses use percentage points.
    return stats | advanced | {
        "advanced_source": "official" if any(value is not None for value in advanced.values()) else None,
        "shooting_rate_source": "official",
    }


class NbaSource:
    """Use the live NBA CDN when available and the public NBA Stats archive otherwise."""

    def __init__(self, http, *, now=lambda: datetime.now(timezone.utc),
                 lineup_provider: LineupProvider | None = None, prefer_official: bool = True):
        self.http = http
        self.now = now
        self.lineup_provider = lineup_provider
        self.prefer_official = prefer_official
        self.begin_update()

    def begin_update(self):
        """Discard per-job tables so each update can see new finals and corrections."""
        self._archives = {}
        self._archive_errors = {}
        self._identity_maps = {}
        self._fallback_messages = set()
        self._cdn_denied = False

    def _get(self, url):
        response = self.http.get(url)
        response.raise_for_status()
        return response, source_metadata(response, getattr(response, "collected_at", None) or self.now())

    def _nba(self, url):
        try:
            response, meta = self._get(url)
            return response.json(), meta
        except RequestException as error:
            if error.response is not None and error.response.status_code in {401, 403, 429}:
                self._cdn_denied = True
            raise

    def _archive(self, dataset, season):
        cache_key = (season, dataset)
        if cache_key in self._archive_errors:
            raise self._archive_errors[cache_key].with_traceback(None)
        if cache_key not in self._archives:
            url = ARCHIVE_URL.format(dataset=dataset, end_year=int(season[:4]) + 1)
            try:
                response, meta = self._get(url)
                frame = pd.read_parquet(BytesIO(response.content))
                if frame.empty or set(frame["season"]) != {int(season[:4]) + 1}:
                    raise ValueError(f"Archive returned empty or incorrect season data for {dataset}, {season}")
                if "game_id" in frame:
                    frame = frame.set_index("game_id", drop=False).sort_index(kind="stable")
                self._archives[cache_key] = frame, meta
            except SOURCE_ERRORS as error:
                # Share the failure as well as the response across games in the
                # batch. A later update starts a fresh request and retry budget.
                self._archive_errors[cache_key] = error
                raise
        return self._archives[cache_key]

    def schedule(self, season: str) -> list[dict]:
        if season == season_for(self.now()) and self.prefer_official and not self._cdn_denied:
            try:
                payload, meta = self._nba(SCHEDULE_URL)
                return parse_official_schedule(payload, season, meta, game_types=NBA_GAME_TYPES)
            except SOURCE_ERRORS as error:
                self._fallback(SCHEDULE_URL, error)
        frame, meta = self._archive("schedule", season)
        return parse_archive_schedule(frame, season, meta, game_types=NBA_GAME_TYPES)

    def game_statuses(self, games):
        """Query one league scoreboard for the batch of games due for settlement."""
        if not self.prefer_official or self._cdn_denied:
            return []
        try:
            payload, meta = self._nba(SCOREBOARD_URL)
            return parse_official_scoreboard(payload, games, meta)
        except SOURCE_ERRORS as error:
            self._fallback(SCOREBOARD_URL, error)
            return []

    def _names(self, season):
        if season not in self._identity_maps:
            frame, meta = self._archive("player_seasons", season)
            if frame.duplicated("player_id").any():
                raise ValueError(f"Archive returned conflicting player identities for {season}")
            identities = {int(row.player_id): row.name for row in frame.itertuples(index=False)
                          if pd.notna(row.name)}
            self._identity_maps[season] = identities, meta
        return self._identity_maps[season]

    def _game_archive(self, dataset, season, game_id, *, optional=False):
        frame, meta = self._archive(dataset, season)
        if game_id not in frame.index:
            if optional:
                return [], meta
            raise ValueError(f"Final game {game_id} is not in the {dataset} archive yet")
        return frame.loc[[game_id]].to_dict("records"), meta

    def _archive_boxscore(self, game):
        season, game_id = game["season"], game["game_id"]
        logs, stats_meta = self._game_archive("player_game_logs", season, game_id)
        totals, teams_meta = self._game_archive("team_game_logs", season, game_id)
        names, names_meta = self._names(season)
        try:
            statuses, status_meta = self._game_archive("player_game_status", season, game_id, optional=True)
        except SOURCE_ERRORS as error:
            self._fallback("archived player game status", error)
            statuses, status_meta = [], {}
        flags = {int(row["player_id"]): row for row in statuses}
        if len(flags) != len(statuses):
            raise ValueError(f"Duplicate archived player status for {game_id}")

        teams = _archive_team_rows(totals, game, teams_meta)
        players = []
        seen = set()
        for row in logs:
            player_id = int(row["player_id"])
            context = _box_context(game, int(row["team_id"]), stats_meta, home=row["home"])
            status = flags.get(player_id)
            if int(row["opp_team_id"]) != context["opponent_id"] or (
                status and (int(status["team_id"]) != context["team_id"] or not status["played"])
            ):
                raise ValueError(f"Archived player team/participation does not match the game for {player_id}")
            players.append(context | _archive_stats(row, player=True) | {
                "player_id": player_id, "player_name": names.get(player_id), "played": True,
                "identity_source": names_meta["source"], "started": status["starter"] if status else None,
                "starter_source": status_meta.get("source") if status else None,
                "starter_retrieved_at": status_meta.get("retrieved_at") if status else None,
            })
            seen.add(player_id)
        for player_id, status in flags.items():
            if player_id in seen:
                continue
            if status["played"]:
                raise ValueError(f"Archived final statistics are missing for player {player_id} in {game_id}")
            players.append(_box_context(game, int(status["team_id"]), status_meta) | {
                "player_id": player_id, "player_name": names.get(player_id), "played": False,
                "identity_source": names_meta["source"], "started": False,
                "starter_source": status_meta["source"], "starter_retrieved_at": status_meta["retrieved_at"],
                "participation_reason": _nullable(status["reason"]),
                "participation_status": _nullable(status["status"]),
            })
        return players, teams

    def box_score(self, game: dict, *, enrich_archived=True) -> tuple[list[dict], list[dict]]:
        if game["status"] != "final" or game_type_for_id(game["game_id"], game["season"]) is None:
            raise ValueError("Box score requested for a game without a valid NBA franchise final")
        # The official feed is the fastest path for today's final. Archived
        # seasons already have both NBA Stats traditional and advanced columns.
        if game["season"] == season_for(self.now()) and self.prefer_official and not self._cdn_denied:
            url = BOXSCORE_URL.format(game_id=game["game_id"])
            try:
                payload, meta = self._nba(url)
                live_players, live_teams = parse_official_boxscore(payload, game, meta)
            except SOURCE_ERRORS as error:
                self._fallback(url, error)
                return self._archive_boxscore(game)
            if not enrich_archived:
                return live_players, live_teams
            try:
                archive_players, archive_teams = self._archive_boxscore(game)
                _add_advanced(live_players, archive_players, "player_id")
                _add_advanced(live_teams, archive_teams, "team_id")
            except SOURCE_ERRORS as error:
                self._fallback("archived advanced box score", error)
            return live_players, live_teams
        return self._archive_boxscore(game)

    def historical_teams(self, season: str, games: list[dict]) -> list[dict]:
        """Return archived team histories for the supplied NBA franchise finals."""
        frame, meta = self._archive("team_game_logs", season)
        grouped = {game_id: group.to_dict("records") for game_id, group in frame.groupby(level=0)}
        return [
            row
            for game in games
            if game["season"] == season and game["status"] == "final" and game["game_id"] in grouped
            for row in _archive_team_rows(grouped[game["game_id"]], game, meta)
        ]

    def rosters(self, season: str) -> list[dict]:
        """Return the latest complete NBA roster snapshot."""
        return self._rosters(season, latest_only=True)

    def roster_history(self, season: str) -> list[dict]:
        """Return all available complete NBA roster snapshots for a season."""
        return self._rosters(season, latest_only=False)

    def _rosters(self, season: str, *, latest_only: bool) -> list[dict]:
        frame, meta = self._archive("rosters_daily", season)
        names, names_meta = self._names(season)
        rows = []
        groups = frame.sort_values("as_of_date", ascending=False, kind="stable").groupby("as_of_date", sort=False)
        for date, group in groups:
            # Retain reliable full snapshots and avoid interpreting a partial feed
            # as a league-wide series of waivers or trades.
            count = group.groupby("team_id").size()
            if {int(team_id) for team_id in count.index} != set(TEAM_CODES) or not count.between(13, 21).all():
                continue
            if group.duplicated(["team_id", "player_id"]).any():
                raise ValueError(f"Duplicate player/team in league roster snapshot {date}")
            day = pd.Timestamp(date).tz_localize(EASTERN)
            observed_by = min(day + pd.DateOffset(days=1), pd.Timestamp(meta["retrieved_at"]))
            if observed_by < day:
                raise ValueError(f"Roster snapshot {date} is ahead of retrieval")
            for row in group.itertuples(index=False):
                team_id, player_id = int(row.team_id), int(row.player_id)
                rows.append(meta | {
                    "season": season, "as_of_date": day.date().isoformat(), "available_at": utc_timestamp(observed_by),
                    "event_time": utc_timestamp(day), "event_time_precision": "day",
                    "team_id": team_id, "team": TEAM_CODES[team_id],
                    "player_id": player_id, "player_name": names.get(player_id),
                    "identity_source": names_meta["source"],
                    "position": _nullable(row.position), "position_source": "nba_roster",
                    "two_way": row.two_way, "jersey_number": _nullable(row.num),
                    "how_acquired": _nullable(row.how_acquired),
                })
            if latest_only:
                break
        if not rows:
            raise ValueError(f"No complete 30-team roster snapshot is available for {season}")
        return rows

    def _fallback(self, source, error):
        message = (source, str(error))
        if message in self._fallback_messages:
            return
        self._fallback_messages.add(message)
        LOG.warning("Using fallback for %s: %s", *message)
        if not isinstance(error, RequestException) and hasattr(self.http, "failures"):
            self.http.failures.append({"source": source, "message": str(error)})

    def lineups(self, games: list[dict], rosters: list[dict]) -> list[dict]:
        """Collect authorized, timestamped pregame rows when a provider is configured."""
        if self.lineup_provider is None:
            return []
        matchups = {game["game_id"]: game for game in games if game["status"] == "scheduled"}
        return validate_lineups(self.lineup_provider.lineups(games, rosters), matchups, self.now())


def _add_advanced(live_rows, archive_rows, key):
    archive = {row[key]: row for row in archive_rows}
    advanced_fields = set(ARCHIVE_ADVANCED) - {"efg_pct", "ts_pct"}
    for row in live_rows:
        supplemental = archive.get(row[key])
        comparable = ("pts", "reb", "ast", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta")
        if (supplemental and supplemental.get("advanced_source")
                and all(row.get(stat) == supplemental.get(stat) for stat in comparable)):
            row.update({stat: supplemental[stat] for stat in advanced_fields})
            row.update(advanced_source="official", advanced_source_url=supplemental["source"],
                       advanced_retrieved_at=supplemental["retrieved_at"])


def _archive_team_rows(totals, game, meta):
    teams = []
    for row in totals:
        context = _box_context(game, int(row["team_id"]), meta, home=row["home"])
        if int(row["opp_team_id"]) != context["opponent_id"]:
            raise ValueError(f"Archived team opponent does not match the schedule for {game['game_id']}")
        teams.append(context | _archive_stats(row, player=False))
    if len(teams) != 2 or len({row["team_id"] for row in teams}) != 2:
        raise ValueError(f"Archived team records are incomplete or duplicated for {game['game_id']}")
    return teams


def validate_lineups(rows: list[dict], games: dict, now: datetime) -> list[dict]:
    """Keep only source-identified five-player snapshots observed before tipoff."""
    grouped = defaultdict(list)
    for row in rows:
        game = games.get(row["game_id"])
        if game is None or row["status"] not in {"confirmed", "projected"}:
            continue
        if row["team_id"] not in {game["home_team_id"], game["away_team_id"]} or int(row["player_id"]) <= 0:
            raise ValueError("Pregame lineup contains an invalid player or team identity")
        published_at = utc_timestamp(row.get("published_at"))
        retrieved_at = utc_timestamp(row["retrieved_at"])
        tipoff_at = utc_timestamp(game.get("tipoff_at"))
        actual_tipoff = utc_timestamp(game.get("actual_tipoff_at"))
        if not row.get("source") or not retrieved_at:
            raise ValueError("Pregame lineup requires source and retrieval timestamp")
        available_at = max(published_at or retrieved_at, retrieved_at)
        if row["status"] == "confirmed" and published_at is None:
            continue
        stop = min(anchor for anchor in (tipoff_at, actual_tipoff) if anchor) if tipoff_at is not None else None
        if stop is None or available_at >= stop or available_at > utc_timestamp(now) or published_at and published_at > retrieved_at:
            continue
        snapshot = row | {
            "published_at": published_at, "retrieved_at": retrieved_at, "available_at": available_at,
            "event_time": tipoff_at, "observed_at": retrieved_at, "started": True,
        }
        key = (row["game_id"], row["team_id"], row["source"], row["status"], published_at, retrieved_at)
        grouped[key].append(snapshot)
    return [
        row for group in grouped.values()
        if len(group) == len({row["player_id"] for row in group}) == 5
        for row in group
    ]
