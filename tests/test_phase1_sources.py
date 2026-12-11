from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json

import pandas as pd
import pytest
import requests

from src.phase1.sources import (
    ARCHIVE_URL,
    BOXSCORE_URL,
    SCHEDULE_URL,
    TEAM_CODES,
    NbaSource,
    cached_cup_finals,
    parse_archive_schedule,
    parse_official_boxscore,
    parse_official_schedule,
    validate_lineups,
)
from src.phase1.validation import game_type_for_id, validate_game

SEASON = "2026-27"
NOW = datetime(2026, 12, 3, 20, tzinfo=timezone.utc)
HOME = 1610612738
AWAY = 1610612747
GAME_ID = "0022600001"
META = {"source": SCHEDULE_URL, "retrieved_at": NOW.isoformat(), "published_at": None}


class MockHttp:
    def __init__(self, inputs):
        self.inputs = inputs
        self.calls = []
        self.failures = []

    def get(self, url):
        self.calls.append(url)
        response = requests.Response()
        response.url = url
        value = self.inputs[url]
        response.status_code = value if isinstance(value, int) else 200
        response.headers["Last-Modified"] = "Thu, 03 Dec 2026 16:45:45 GMT"
        if isinstance(value, pd.DataFrame):
            buffer = BytesIO()
            value.to_parquet(buffer, index=False)
            response._content = buffer.getvalue()
        elif isinstance(value, dict):
            response._content = json.dumps(value).encode()
        return response


def archive_url(dataset):
    return ARCHIVE_URL.format(dataset=dataset, end_year=2027)


def regular_schedule_rows():
    return [
        {
            "season": 2027, "game_type": "regular_season", "game_id": GAME_ID,
            "game_date": "2026-12-02", "start_time": pd.Timestamp("2026-12-03T01:00Z"),
            "status": "final", "status_text": "Final/OT2", "home_team_id": str(HOME),
            "away_team_id": str(AWAY), "arena_name": "TD Garden", "arena_city": "Boston",
            "neutral_site": False,
        },
        {
            "season": 2027, "game_type": "regular_season", "game_id": "0022600002",
            "game_date": "2026-12-03", "start_time": pd.Timestamp("2026-12-04T01:00Z"),
            "status": "scheduled", "status_text": "TBD", "home_team_id": None,
            "away_team_id": None, "arena_name": None, "arena_city": None,
            "neutral_site": False,
        },
    ]


def official_game(**overrides):
    return {
        "gameId": GAME_ID, "gameStatus": 3, "gameStatusText": "Final",
        "gameDateTimeUTC": "2026-12-03T01:00:00Z", "arenaName": "TD Garden",
        "arenaCity": "Boston", "homeTeam": {"teamId": HOME, "score": 2},
        "awayTeam": {"teamId": AWAY, "score": 2},
    } | overrides


def archive_response():
    player_stats, team_stats, status_rows, names = [], [], [], []
    for player, team, other in ((13, HOME, AWAY), (44, AWAY, HOME)):
        base = {
            "season": 2027, "game_id": GAME_ID, "team_id": str(team), "opp_team_id": str(other),
            "home": team == HOME, "min": 9.2, "pts": 3, "fgm": 1, "fga": 2, "fg3m": 1, "fg3a": 1,
            "ftm": 0, "fta": 0, "tov": 0, "usg_pct": .222, "tm_tov_pct": 12.5, "poss": 21,
        }
        player_stats.append(base | {"player_id": str(player)})
        team_stats.append(base | {"tm_tov_pct": .125})
        status = {"season": 2027, "team_id": str(team), "game_id": GAME_ID,
                  "player_id": str(player), "starter": True, "played": True}
        status_rows.extend([status, status | {
            "player_id": str(player + 1), "starter": False, "played": False,
            "status": "inactive", "reason": "Injury",
        }])
        names.extend([
            {"season": 2027, "player_id": str(player), "name": "João Smith"},
            {"season": 2027, "player_id": str(player + 1), "name": "João Smith"},
        ])
    return {
        SCHEDULE_URL: 403,
        archive_url("schedule"): pd.DataFrame(regular_schedule_rows()),
        archive_url("player_game_logs"): pd.DataFrame(player_stats),
        archive_url("team_game_logs"): pd.DataFrame(team_stats),
        archive_url("player_game_status"): pd.DataFrame(status_rows),
        archive_url("player_seasons"): pd.DataFrame(names),
    }


def test_official_schedule_filters_nonregular_and_normalizes_status():
    records = [
        official_game(),
        official_game(gameId="0022600002", gameStatus=1, gameStatusText="Postponed"),
        official_game(gameId="0022600003", gameStatus=1, gameStatusText="Canceled"),
        official_game(gameId="0022600004", gameStatus=2, gameStatusText="Halftime"),
        official_game(gameId="0022600005", gameStatus=1, gameStatusText="6:00 ET"),
        official_game(gameId="0062600001"),
    ]
    payload = {"leagueSchedule": {"seasonYear": SEASON, "leagueId": "00",
                                  "gameDates": [{"gameDate": "12/02/2026", "games": records}]}}
    games = parse_official_schedule(payload, SEASON, META)
    assert [game["status"] for game in games] == ["final", "postponed", "canceled", "in_progress", "scheduled"]
    assert games[0]["game_date"] == "2026-12-02"
    assert games[0]["venue_timezone"] == "America/New_York"
    assert games[0]["completed_at"] is None
    assert games[3]["home_score"] is None


@pytest.mark.parametrize("provider", ("official", "archive"))
def test_cached_cup_final_preserves_source_and_competition(tmp_path, provider):
    cup_id = "0062600001"
    if provider == "official":
        url = SCHEDULE_URL
        records = [official_game(), official_game(gameId=cup_id, gameStatus=1, gameStatusText="8:00 pm ET")]
        schedule = {"leagueSchedule": {"seasonYear": SEASON, "leagueId": "00",
                                       "gameDates": [{"gameDate": "12/02/2026", "games": records}]}}
        regular_only = parse_official_schedule(schedule, SEASON, META)
    else:
        url = archive_url("schedule")
        regular = regular_schedule_rows()
        cup = regular[0] | {"game_id": cup_id, "game_type": "cup_final", "status": "scheduled", "status_text": "8:00 pm ET"}
        schedule = pd.DataFrame([*regular, cup])
        regular_only = parse_archive_schedule(schedule, SEASON, META)
    http = MockHttp({url: schedule})
    response = http.get(url)
    digest = sha256(response.content).hexdigest()
    raw = tmp_path / "raw"
    raw.joinpath("objects").mkdir(parents=True)
    raw.joinpath("index").mkdir()
    body = raw / "objects" / digest
    body.write_bytes(response.content)
    index = raw / "index" / f"{sha256(url.encode()).hexdigest()}.json"
    index.write_text(json.dumps(dict(source=url, response_url=url, sha256=digest, retrieved_at=NOW.isoformat())), encoding="utf-8")

    assert [game["game_id"] for game in regular_only] == [GAME_ID]
    source = NbaSource(http, now=lambda: NOW, prefer_official=provider == "official")
    assert {game["game_id"] for game in source.schedule(SEASON)} == {GAME_ID, cup_id}
    (cup,) = cached_cup_finals(tmp_path, SEASON)
    assert cup["game_id"] == cup_id
    assert cup["game_type"] == "cup_final" and cup["regular_season"] is False
    assert (cup["home_team_id"], cup["away_team_id"]) == (HOME, AWAY)
    assert (cup["tipoff_at"], cup["status"], cup["source"]) == ("2026-12-03T01:00:00+00:00", "scheduled", url)

    body.write_bytes(b"invalid cache content")
    assert cached_cup_finals(tmp_path, SEASON) == []


@pytest.mark.parametrize("provider", ("official", "archive"))
def test_source_schedule_accepts_only_two_nba_franchises_in_supported_competitions(provider):
    phases = {"0012600001": "preseason", GAME_ID: "regular_season", "0042600001": "playoffs",
              "0052600001": "play_in", "0062600001": "cup_final"}
    if provider == "official":
        url = SCHEDULE_URL
        records = [official_game(gameId=gid) for gid in (*phases, "0032600001")]
        records.append(official_game(gameId="0012600002", awayTeam={"teamId": 50015, "score": 2}))
        schedule = {"leagueSchedule": {"seasonYear": SEASON, "leagueId": "00",
                                       "gameDates": [{"gameDate": "12/02/2026", "games": records}]}}
    else:
        url = archive_url("schedule")
        sample = regular_schedule_rows()[0]
        records = [sample | {"game_id": gid, "game_type": phase} for gid, phase in phases.items()]
        records += [sample | {"game_id": "0032600001", "game_type": "all_star"},
                    sample | {"game_id": "0012600002", "game_type": "preseason", "away_team_id": "50015"}]
        schedule = pd.DataFrame(records)

    source = NbaSource(MockHttp({url: schedule}), now=lambda: NOW, prefer_official=provider == "official")
    results = source.schedule(SEASON)
    assert {game["game_id"]: game["game_type"] for game in results} == phases
    for game in results:
        validate_game(game)
        assert game["regular_season"] == (game["game_id"] == GAME_ID)
    cup = next(game for game in results if game["game_type"] == "cup_final")
    with pytest.raises(ValueError, match="Game type conflicts"):
        validate_game(cup | {"regular_season": True})
    assert game_type_for_id("0032600001", SEASON) is None
    assert game_type_for_id(cup["game_id"], "2025-26") is None


@pytest.mark.parametrize(("game_id", "game_type"), (("0012600001", "preseason"), ("0042600001", "playoffs"),
                                                     ("0052600001", "play_in"), ("0062600001", "cup_final")))
def test_archive_box_score_retains_game_phase(game_id, game_type):
    cached = archive_response()
    for dataset in ("player_game_logs", "team_game_logs", "player_game_status"):
        cached[archive_url(dataset)]["game_id"] = game_id
    game = {"game_id": game_id, "season": SEASON, "home_team_id": HOME, "away_team_id": AWAY, "status": "final"}
    source = NbaSource(MockHttp(cached), now=lambda: NOW, prefer_official=False)
    players, teams = source.box_score(game)
    assert len(players) == 4 and len(teams) == 2
    assert all(row["game_type"] == game_type and row["regular_season"] is False for row in [*players, *teams])


def test_live_box_accepts_final_only_records_dnp_and_actual_starters():
    raw_stats = {
        "minutes": "PT10M30.00S", "points": 2, "fieldGoalsMade": 1, "fieldGoalsAttempted": 3,
        "threePointersMade": 0, "freeThrowsAttempted": 0,
    }
    def side(team, player):
        return {
            "teamId": team, "score": 2, "statistics": raw_stats | {"minutes": "PT265M00.00S"},
            "players": [
                {"name": "Player A", "personId": player, "starter": "1", "played": "1",
                 "statistics": raw_stats},
                {"name": "Player B", "personId": player + 1, "starter": "0", "played": "0",
                 "statistics": {"points": 0}},
            ],
        }
    box = {
        "gameId": GAME_ID, "gameStatus": 3, "gameStatusText": "Final/OT", "period": 5,
        "homeTeam": side(HOME, 11), "awayTeam": side(AWAY, 22),
    }
    game = {"game_id": GAME_ID, "home_team_id": HOME, "away_team_id": AWAY}
    metadata = META | {"source": BOXSCORE_URL.format(game_id=GAME_ID)}
    players, teams = parse_official_boxscore({"game": box}, game, metadata)
    assert players[0]["started"] is True and players[0]["minutes"] == 10.5
    assert players[0]["starter_source"] == metadata["source"]
    assert players[0]["efg_pct"] == pytest.approx(1 / 3)
    assert players[1]["played"] is False and players[1].get("pts") is None
    assert teams[0]["minutes"] == 53 and teams[0]["game_minutes"] == 53
    with pytest.raises(ValueError, match="requested final"):
        parse_official_boxscore({"game": box | {"gameStatus": 2}}, game, metadata)


def test_live_unavailable_uses_cached_archive_and_distinct_identity():
    http = MockHttp(archive_response())
    source = NbaSource(http, now=lambda: NOW)
    games = source.schedule(SEASON)
    assert len(games) == 1
    game = games[0]
    assert game["tipoff_at"] == "2026-12-03T01:00:00+00:00"
    assert game["completed_at"] is None
    assert game["source"] == archive_url("schedule")
    assert game["overtime_periods"] == 2
    for _ in range(2):
        players, teams = source.box_score(game)
        assert {row["player_id"] for row in players} == {13, 14, 44, 45}
        assert {row["player_name"] for row in players} == {"João Smith"}
        active = next(row for row in players if row["player_id"] == 13)
        assert active["played"] is True and active["started"] is True
        assert active["tov"] == 0 and active["tov_pct"] == pytest.approx(.125)
        assert active["advanced_source"] == "official"
        assert active["starter_source"] == archive_url("player_game_status")
        assert active["published_at"] is None
        assert teams[0]["tov_pct"] == pytest.approx(.125)
    assert http.calls.count(archive_url("player_game_logs")) == 1
    assert source.historical_teams(SEASON, games) == teams
    assert http.calls.count(archive_url("team_game_logs")) == 1
    source.begin_update()
    source.schedule(SEASON)
    assert http.calls.count(archive_url("schedule")) == 2


def test_roster_selects_latest_complete_snapshot_and_keeps_older_dates():
    records, names = [], []
    for date in ("2026-12-01", "2026-12-02", "2026-12-03"):
        for team in TEAM_CODES:
            for number in range(13 if date != "2026-12-03" else 1):
                player = team * 100 + number
                records.append({
                    "season": 2027, "as_of_date": date, "team_id": str(team), "player_id": str(player),
                    "position": "G-F", "num": "00", "two_way": False, "how_acquired": None,
                })
                names.append({"season": 2027, "player_id": str(player), "name": f"Player {player}"})
    http = MockHttp({
        archive_url("rosters_daily"): pd.DataFrame(records),
        archive_url("player_seasons"): pd.DataFrame(names).drop_duplicates("player_id"),
    })
    source = NbaSource(http, now=lambda: NOW)
    latest = source.rosters(SEASON)
    assert len(latest) == 390
    assert {row["as_of_date"] for row in latest} == {"2026-12-02"}
    assert latest[0]["available_at"] == "2026-12-03T05:00:00+00:00"
    assert latest[0]["jersey_number"] == "00"
    assert {row["as_of_date"] for row in source.roster_history(SEASON)} == {"2026-12-01", "2026-12-02"}


def test_archive_errors_are_memoized_within_update_and_retried_later():
    responses = archive_response()
    team_url = archive_url("team_game_logs")
    http = MockHttp(responses | {team_url: 503})
    source = NbaSource(http, now=lambda: NOW)
    game = source.schedule(SEASON)[0]
    for _ in range(2):
        with pytest.raises(requests.HTTPError, match="503"):
            source.box_score(game)
    assert http.calls.count(team_url) == 1
    http.inputs[team_url] = responses[team_url]
    source.begin_update()
    assert len(source.box_score(source.schedule(SEASON)[0])[1]) == 2
    assert http.calls.count(team_url) == 2


def test_projection_cutoff_and_complete_lineup_requirement():
    game = {"tipoff_at": "2026-12-04T01:00:00Z", "home_team_id": HOME, "away_team_id": AWAY}
    rows = [
        {"game_id": GAME_ID, "team_id": HOME, "player_id": player_id, "status": "projected",
         "source": "https://example.org/authorized-lineups", "retrieved_at": NOW.isoformat()}
        for player_id in range(11, 16)
    ]
    games = {GAME_ID: game}
    assert validate_lineups(rows[:4], games, NOW) == []
    assert validate_lineups(rows[:4] + rows[:1], games, NOW) == []
    assert len(validate_lineups(rows, games, NOW)) == 5
    assert validate_lineups([row | {"status": "confirmed"} for row in rows], games, NOW) == []
    assert validate_lineups([row | {"published_at": game["tipoff_at"]} for row in rows], games, NOW) == []
    assert validate_lineups([row | {"retrieved_at": game["tipoff_at"]} for row in rows], games, NOW) == []
