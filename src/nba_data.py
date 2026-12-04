"""Read official NBA schedule and roster snapshots and merge completed box scores."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from src.download_data import SOURCE
from src.preprocess import IDENTITY, KEY, STATS, clean

CENTRAL = ZoneInfo("America/Chicago")
SEASON = "2026-27"
PREFIX = "00226"
CACHE = Path("data/operational")
TEAM_URL = "https://www.nba.com/team/{team_id}/{slug}"
HF_URL = f"{SOURCE}/resolve/main/game_logs/game_logs_{SEASON}.parquet"
ARCHIVE_URL = "https://basketball-data.billmill.org/nba/stats/player_game_logs/season=2027/data.parquet"
# NBA team IDs in ascending order. These identify team profile URLs, not games.
TEAM_SLUGS = dict(enumerate(
    "hawks celtics cavaliers pelicans bulls mavericks nuggets warriors rockets clippers lakers heat bucks "
    "timberwolves nets knicks magic pacers sixers suns blazers kings spurs thunder raptors jazz grizzlies "
    "wizards pistons hornets".split(), 1610612737))
ALIASES = {"SAS": "SAN", "BRK": "BKN", "PHO": "PHX", "WSH": "WAS"}


def utc_now():
    return datetime.now(timezone.utc)


def request(url):
    """Download explicitly requested legacy data through the shared provider budget."""
    from src.phase1.storage import job_lock
    from src.phase2.runtime import collector_for

    collector = collector_for()
    try:
        with job_lock(collector.root.parent):
            return collector.get(url).content
    finally:
        collector.close()


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        file.write(payload)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def abbreviation(value):
    return ALIASES.get(value, value)


def parse_game(record):
    game_id = str(record["gameId"])
    if not game_id.startswith(PREFIX):
        return None
    timestamp = record.get("gameDateTimeUTC")
    if not timestamp or timestamp.startswith("1900"):
        return None
    tipoff = pd.Timestamp(timestamp)
    if tipoff.tzinfo is None:
        raise ValueError("Missing UTC offset in game timestamp")
    sides = {}
    for side in ("home", "away"):
        team = record[side + "Team"]
        if not team.get("teamId") or not team.get("teamTricode"):
            return None
        sides[side] = dict(id=int(team["teamId"]), code=abbreviation(team["teamTricode"]),
                           name=f"{team.get('teamCity', '')} {team['teamName']}".strip(),
                           score=team.get("score"))
    text = str(record.get("gameStatusText") or "")
    inactive = (str(record.get("postponedStatus", "N")).upper() not in {"N", "", "NONE"}
                or any(word in text.lower() for word in ("postpon", "cancel", "suspend", "delay")))
    return dict(game_id=game_id, tipoff=tipoff.tz_convert("UTC").isoformat(),
                date=tipoff.tz_convert(CENTRAL).date().isoformat(), status=int(record["gameStatus"]),
                status_text=text, inactive=inactive, arena=record.get("arenaName") or "", **sides)


def parse_team(content, team_id):
    match = re.search(rb'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', content, flags=re.S)
    if match is None:
        raise ValueError("NBA team page is missing its embedded data")
    team = json.loads(match[1])["props"]["pageProps"]["team"]
    if int(team["id"]) != team_id or team["scheduleSeason"] != SEASON:
        raise ValueError("NBA team or schedule season differs from the request")
    games = [game for record in team["schedule"] if (game := parse_game(record)) is not None]
    roster = {int(row["PLAYER_ID"]): row["PLAYER"].strip() for row in team["roster"]
              if int(row["TeamID"]) == team_id and str(row["SEASON"]) in {"2026", SEASON}
              and row.get("PLAYER_ID") and row.get("PLAYER")}
    if not games or not roster:
        raise ValueError("NBA team page did not return a usable schedule and roster")
    return dict(team_id=team_id, fetched_at=utc_now().isoformat(), games=games,
                roster=[dict(player_id=pid, player=player) for pid, player in sorted(roster.items())])


def _fetched(fetch, url):
    response = fetch(url)
    return getattr(response, "content", response), getattr(response, "collected_at", None) or utc_now().isoformat()


def refresh_team(team_id, root, fetch):
    url = TEAM_URL.format(team_id=team_id, slug=TEAM_SLUGS[team_id])
    body, fetched_at = _fetched(fetch, url)
    payload = parse_team(body, team_id)
    payload.update(source=url, fetched_at=fetched_at)
    atomic_write(root / "teams" / f"{team_id}.json", json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def refresh_parquet(url, path, columns, fetch):
    payload, fetched_at = _fetched(fetch, url)
    frame = pd.read_parquet(BytesIO(payload))
    if frame.empty or not set(columns).issubset(frame):
        raise ValueError("NBA statistics response has an invalid schema or is empty")
    if url == HF_URL:
        if set(frame.season) != {SEASON} or not frame.game_id.str.startswith(PREFIX).all():
            raise ValueError("Unexpected season or game IDs in Hugging Face logs")
        clean(frame)
    atomic_write(path, payload)
    meta = dict(source=url, fetched_at=fetched_at, sha256=sha256(payload).hexdigest())
    atomic_write(path.with_suffix(".json"), json.dumps(meta, indent=2).encode("utf-8"))


def refresh(root=CACHE, fetch=request):
    """Keep each successful component and retain the previous copy on failure."""
    if fetch is not request:
        return _refresh(root, fetch)

    from src.phase1.storage import JobBusy, job_lock
    from src.phase2.runtime import collector_for

    collector = collector_for()
    try:
        with job_lock(collector.root.parent), collector.batch(priority="optional"):
            return _refresh(root, collector.get)
    except JobBusy as error:
        return [str(error)]
    finally:
        collector.close()


def _refresh(root, fetch):
    tasks = [(slug, refresh_team, (team_id, root, fetch)) for team_id, slug in TEAM_SLUGS.items()]
    tasks.extend([
        ("Hugging Face", refresh_parquet, (HF_URL, root / "huggingface.parquet", IDENTITY + STATS, fetch)),
        ("NBA stats archive", refresh_parquet, (ARCHIVE_URL, root / "archive.parquet",
            ["game_id", "player_id", "team_id", "opp_team_id", "game_date", "home", "min",
             *[stat for stat in STATS if stat != "minutes"]], fetch)),
    ])

    def run(task):
        label, action, args = task
        try:
            action(*args)
        except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as error:
            return f"{label}: {error}"
        return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(copy_context().run, run, task) for task in tasks]
        return [message for future in futures if (message := future.result())]


def snapshots(root=CACHE):
    teams = {}
    schedules = {}
    for path in sorted((root / "teams").glob("*.json")):
        team = json.loads(path.read_text(encoding="utf-8"))
        teams[team["team_id"]] = team
        for game in team["games"]:
            schedules.setdefault(game["game_id"], []).append(game | {"fetched_at": team["fetched_at"]})
    # Block a forecast whenever either official team snapshot flags a postponement or start.
    games = [max(copies, key=lambda game: (
        game["status"] == 3, game["inactive"] or game["status"] != 1, game["fetched_at"]))
        for copies in schedules.values()]
    return sorted(games, key=lambda game: (game["tipoff"], game["game_id"])), teams


def upcoming(games, start, end, now):
    return [game for game in games if start.isoformat() <= game["date"] <= end.isoformat()
            and game["status"] == 1 and not game["inactive"] and pd.Timestamp(game["tipoff"]) > now]


def team_players(team, side, history):
    if team:
        label = team.get("provider_label", "NBA.com roster snapshot")
        return team["roster"], f"{label} · {local_time(team['fetched_at'])}"
    latest = history.drop_duplicates("player_id", keep="last")
    players = latest.loc[latest.team.eq(side["code"]), ["player_id", "player_name"]]
    return players.rename(columns={"player_name": "player"}).to_dict("records"), "Last-known team affiliations"


def local_time(timestamp):
    return pd.Timestamp(timestamp).tz_convert(CENTRAL).strftime("%b %d, %Y · %I:%M %p %Z")


def merge_history(base, season_rows, archive, schedule, rosters, now):
    """Prefer Hugging Face and fill whole missing games only after official final status."""
    finals = {game["game_id"]: game for game in schedule if game["status"] == 3
              and not game["inactive"] and pd.Timestamp(game["tipoff"]) < now}
    dates = {game_id: game["date"] for game_id, game in finals.items()}
    official_dates = pd.to_datetime(season_rows.game_id.map(dates))
    primary = season_rows.loc[season_rows.season.eq(SEASON)
                              & pd.to_datetime(season_rows.game_date).eq(official_dates)]
    primary, _ = clean(primary)
    supplemental = []
    if not archive.empty:
        names = base.drop_duplicates("player_id", keep="last").set_index("player_id").player_name.to_dict()
        names.update(primary.drop_duplicates("player_id", keep="last").set_index("player_id").player_name.to_dict())
        names.update({int(row["player_id"]): row["player"] for snapshot in rosters.values()
                      for row in snapshot["roster"]})
        for game_id, rows in archive.loc[archive.game_id.isin(set(finals) - set(primary.game_id))].groupby("game_id"):
            game = finals[game_id]
            codes = {game[side]["id"]: game[side]["code"] for side in ("home", "away")}
            rows = rows.loc[rows["min"].gt(0)].copy()
            if (rows.empty or rows.duplicated("player_id").any()
                    or set(rows.team_id.astype(int)) != set(codes)
                    or set(rows.opp_team_id.astype(int)) != set(codes)):
                continue
            scores = rows.groupby(rows.team_id.astype(int)).pts.sum()
            if any(scores[game[side]["id"]] != game[side]["score"] for side in ("home", "away")):
                continue
            rows["player_id"] = rows.player_id.astype(int)
            rows["player_name"] = rows.player_id.map(names)
            rows["player_name"] = rows.player_name.fillna("NBA player " + rows.player_id.astype(str))
            rows["game_date"] = game["date"]
            rows["season"] = SEASON
            rows["team"] = rows.team_id.astype(int).map(codes)
            rows["opponent"] = rows.opp_team_id.astype(int).map(codes)
            rows["source"] = "nba_stats_public_archive"
            rows = rows.rename(columns={"min": "minutes"})
            normalized, _ = clean(rows[IDENTITY + STATS + ["source"]])
            if len(normalized) == len(rows):
                supplemental.append(normalized)
    return (pd.concat([base, primary, *supplemental], ignore_index=True)
            .drop_duplicates(KEY, keep="first").sort_values(["game_date", "game_id", "player_id"])
            .reset_index(drop=True))


def operational_history(base, schedule, rosters, now, root=CACHE):
    def read(filename, columns=()):
        path = root / filename
        return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=columns)
    return merge_history(base, read("huggingface.parquet", IDENTITY + STATS), read("archive.parquet"),
                         schedule, rosters, now)


if __name__ == "__main__":
    failures = refresh()
    games, rosters = snapshots()
    print(f"Cached {len(games):,} regular-season games and {len(rosters)} team snapshots.")
    for message in failures:
        print(message)
