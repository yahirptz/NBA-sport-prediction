"""Check verified PBP, archives and point-in-time basketball profiles."""
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import tarfile

import pandas as pd
import pytest
import requests

from src.phase1.storage import ParquetStore
from src.phase42.advanced import (AdvancedCollector, PUBLISHED_EVENTS_SOURCE, advanced_coverage, game_clock,
                                  parse_play_by_play, read_advanced)
from src.phase42.court import court_zone, defender_profile, matchup_zones, normalize_coordinates, team_game_profile, zone_profile
from src.phase42.rotation import common_units, lineup_coverage, lineup_stints, read_lineups, save_lineups
from src.phase44.rotations import validate_player_rotations

HOME, AWAY = 1610612760, 1610612745
GAME = {"game_id": "0022500001", "game_date": "2025-10-21", "season": "2025-26", "status": "final",
        "home_team_id": HOME, "away_team_id": AWAY, "tipoff_at": "2025-10-22T00:00:00Z",
        "completed_at": "2025-10-22T02:40:00Z"}
NOW = datetime(2025, 10, 22, 3, tzinfo=timezone.utc)
PLAYERS = {101: HOME, 102: HOME, 201: AWAY}


def _plays():
    return [
        {"actionId": 1, "actionType": "Made Shot", "period": 1, "clock": "PT11M30.20S",
         "teamId": HOME, "personId": 101, "isFieldGoal": 1, "shotValue": 2, "shotResult": "Made",
         "xLegacy": -12, "yLegacy": 15, "assistPersonId": 102, "possession": HOME, "scoreHome": 2, "scoreAway": 0},
        {"actionId": 2, "actionType": "Missed Shot", "period": 4, "clock": "PT00.50S",
         "teamId": AWAY, "personId": 201, "isFieldGoal": 1, "shotValue": 3, "shotResult": "Missed",
         "xLegacy": 230, "yLegacy": 15, "blockPersonId": 102, "scoreHome": 2, "scoreAway": 0},
    ]


class _Response:
    headers = {}
    url = "https://cdn.nba.com/fixture"
    collected_at = NOW.isoformat()

    def __init__(self, payload):
        self.content = payload if isinstance(payload, bytes) else json.dumps(payload).encode()

    def json(self):
        return json.loads(self.content)


class _HTTP:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def batch(self, **_):
        return nullcontext()

    def get(self, url, **options):
        self.requests.append((url, options))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _store(tmp_path):
    store = ParquetStore(tmp_path)
    store.append({
        "games": pd.DataFrame([GAME]), "players": pd.DataFrame([
            {"game_id": GAME["game_id"], "player_id": player, "team_id": team} for player, team in PLAYERS.items()
        ]),
        "teams": pd.DataFrame([
            {"game_id": GAME["game_id"], "team_id": HOME, "pts": 2, "fga": 1},
            {"game_id": GAME["game_id"], "team_id": AWAY, "pts": 0, "fga": 1},
        ]),
    })
    return store


def test_court_coordinates_and_game_clock():
    assert normalize_coordinates(-232, 15) == (-23.2, 1.5)
    assert normalize_coordinates(-23.2, 1.5, units="feet") == (-23.2, 1.5)
    assert normalize_coordinates(400, 20) == (None, None)
    assert normalize_coordinates(None, float("inf")) == (None, None)
    assert court_zone(-23.2, 1.5, 3) == "left_corner_three"
    assert court_zone(19, 16, 3) == "right_wing_three"
    assert court_zone(0, 24, 3) == "above_break_three"
    assert court_zone(0, 49, 3) == "backcourt"
    assert court_zone(2, 0, 2) == "restricted_area"
    assert court_zone(2, 7, 2) == "paint"
    assert court_zone(7, 15, 2) == "long_midrange"
    assert court_zone(None, 15, 2) is None
    assert game_clock("PT11M30.20S", 1) == 690.2
    assert game_clock("PT05M00S", 5) == 300
    assert game_clock("PT07M00S", 5) is None


def test_pbp_validates_game_participants_and_rejects_conflicting_ids():
    bundle = {"game": {"gameId": GAME["game_id"], "actions": _plays()}}
    events, shots = parse_play_by_play(bundle, GAME, PLAYERS)
    assert events[0]["assisted_by"] == 102
    assert events[0]["possession_team_id"] == HOME
    assert events[1]["blocked_by"] == 102
    assert events[1]["home_margin"] == 2
    assert shots[1]["zone"] == "right_corner_three" and not shots[1]["made"]
    bundle["game"]["actions"][1]["personId"] = 155555
    assert parse_play_by_play(bundle, GAME, PLAYERS)[0][1]["player_id"] is None
    bundle["game"]["actions"][1]["actionId"] = 1
    with pytest.raises(ValueError, match="same event ID"):
        parse_play_by_play(bundle, GAME, PLAYERS)
    with pytest.raises(ValueError, match="does not match"):
        parse_play_by_play({"game": {"gameId": "0022500900", "actions": _plays()}}, GAME, PLAYERS)


def test_managed_incremental_request_is_one_per_final_game_and_cutoff_filtered(tmp_path):
    store = _store(tmp_path)
    http = _HTTP(_Response({"game": {"gameId": GAME["game_id"], "actions": _plays()}}))
    collector = AdvancedCollector(http, store, now=lambda: NOW)
    pending = [GAME["game_id"], "0022500900"]
    result = collector.collect(pending, limit=1)
    assert (result["shots"], result["events"], result["available"]) == (2, 2, 2)
    assert collector.collect(pending, limit=1)["game_checks"] == 0
    assert len(http.requests) == 1
    assert read_advanced(store.view(), "shots", cutoff=NOW - timedelta(minutes=1)).empty
    shots = read_advanced(store.view(), "shots", cutoff=NOW + timedelta(minutes=1))
    assert shots["game_id"].nunique() == 1
    assert set(shots["source_kind"]) == {"official_cdn"}
    attack = zone_profile(shots, player_id=101, league_min_attempts=1)
    defense = zone_profile(shots, team_id=AWAY, defense=True, league_min_attempts=1)
    assert attack["attempts"].sum() == defense["attempts"].sum() == 1
    assert attack.loc[attack["zone"].eq("restricted_area"), "fg_pct"].iloc[0] == 1
    assert defense.loc[defense["zone"].eq("restricted_area"), "league_pps"].isna().all()
    assert not matchup_zones(shots, 101, AWAY).empty
    assert zone_profile(shots, player_id=990000).empty


def test_access_refusal_is_audited_and_prevents_immediate_retry(tmp_path):
    store = _store(tmp_path)
    response = requests.Response()
    response.status_code = 403
    http = _HTTP(requests.HTTPError("Refused source", response=response))
    collector = AdvancedCollector(http, store, now=lambda: NOW)
    report = collector.collect()
    assert report["events"] == 0
    assert report["issues"][0]["reason"] == "Provider returned HTTP 403"
    assert collector.collect()["game_checks"] == 0
    assert len(http.requests) == 1


def test_historical_archive_verifies_identity_and_reuses_successful_checkpoint(tmp_path):
    store = _store(tmp_path)
    shot_fields = ("GAME_ID,GAME_EVENT_ID,PLAYER_ID,TEAM_ID,PERIOD,MINUTES_REMAINING,SECONDS_REMAINING,"
                   "SHOT_TYPE,SHOT_MADE_FLAG,SHOT_ATTEMPTED_FLAG,GAME_DATE,LOC_X,LOC_Y,SHOT_DISTANCE,"
                   "SHOT_ZONE_BASIC,ACTION_TYPE\n")
    csv = shot_fields + (
        f"22500001,1,101,{HOME},1,10,0,2PT Field Goal,1,1,20251021,0,3,0,Restricted Area,Dunk Shot\n"
        f"22500001,2,201,{AWAY},4,0,13,3PT Field Goal,0,1,20251021,230,1,23,Right Corner 3,Jump Shot\n"
        f"22500001,3,101,{AWAY},4,0,1,2PT Field Goal,1,1,20251021,20,40,4,Restricted Area,Layup Shot\n"
    )
    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz") as file:
        member = tarfile.TarInfo("shotdetail_2025.csv")
        member.size = len(csv.encode())
        file.addfile(member, BytesIO(csv.encode()))
    http = _HTTP(_Response(buffer.getvalue()))
    collector = AdvancedCollector(http, store, now=lambda: NOW)
    assert collector.backfill("2025-26", kinds=("shots",))["shots"] == 2
    assert store.view().read("advanced_checks")["skipped_rows"].iloc[0] == 1
    assert collector.backfill("2025-26", kinds=("shots",))["game_checks"] == 0
    assert len(http.requests) == 1 and http.requests[0][1]["shared"]
    assert advanced_coverage(store.view())["shots"]["located"] == 2


def _published_events(*, last_score=2):
    common = {"season": 2026, "game_id": GAME["game_id"], "home_team_id": str(HOME), "away_team_id": str(AWAY),
              "sub_type": None, "description": None, "shot_distance": None, "away_score": 0,
              "matches_box_score": True, "home_score": 2}
    first = {"action_id": 1, "period": 1, "time": 30.2, "team_id": str(HOME), "person_id": "101",
             "action_type": "Made Shot", "shot_result": "Made", "is_field_goal": True, "shot_value": 2, "x": -12, "y": 15}
    last = {"action_id": 2, "period": 4, "time": 2879.5, "team_id": str(AWAY), "person_id": "201",
            "action_type": "Missed Shot", "shot_result": "Missed", "is_field_goal": True, "shot_value": 3,
            "x": 230, "y": 15, "home_score": last_score}
    buffer = BytesIO()
    pd.DataFrame([common | first, common | last]).to_parquet(buffer, index=False)
    return buffer.getvalue()


def test_published_events_use_one_season_request_and_preserve_receipt(tmp_path):
    store = _store(tmp_path)
    http = _HTTP(_Response(_published_events()))
    collector = AdvancedCollector(http, store, now=lambda: NOW)
    result = collector.collect_published("2025-26")
    assert (result["shots"], result["events"], result["available"]) == (2, 2, 2)
    assert collector.collect_published("2025-26")["game_checks"] == 0
    assert len(http.requests) == 1 and http.requests[0][1]["shared"]
    assert "/game_events/season=2026/data.parquet" in http.requests[0][0]
    assert read_advanced(store.view(), "shots", cutoff=NOW - timedelta(seconds=1)).empty
    events = read_advanced(store.view(), "events", cutoff=NOW + timedelta(seconds=1))
    assert events["elapsed_seconds"].tolist() == pytest.approx([30.2, 2879.5])
    assert events["retrieved_at"].tolist() == [NOW.isoformat()] * 2
    assert events["source_kind"].tolist() == [PUBLISHED_EVENTS_SOURCE] * 2
    assert events["player_id"].tolist() == [101, 201]
    assert events[["foul_drawn_by", "assisted_by", "possession_team_id"]].isna().all().all()
    assert read_advanced(store.view(), "shots")["zone"].tolist() == ["restricted_area", "right_corner_three"]


def test_published_events_reject_wrong_final_and_defer_identical_retry(tmp_path):
    collector = AdvancedCollector(_HTTP(_Response(_published_events(last_score=3))), _store(tmp_path), now=lambda: NOW)
    result = collector.collect_published("2025-26")
    assert result["shots"] == result["events"] == 0
    assert len(result["issues"]) == 2
    assert {issue["reason"] for issue in result["issues"]} == {"Play-by-play score disagrees with final team box scores"}
    assert collector.collect_published("2025-26")["game_checks"] == 0
    assert len(collector.http.requests) == 1


def test_published_player_rotations_require_five_players_and_matching_box():
    box = pd.DataFrame([
        {"player_id": player, "team_id": team, "played": True, "game_minutes": 48, "minutes": 48, "pts": 4, "plus_minus": 0}
        for team, players in ((HOME, range(101, 106)), (AWAY, range(201, 206))) for player in players
    ])
    rotations = box[["player_id", "team_id", "pts", "plus_minus"]].assign(
        game_id=GAME["game_id"], season=2026, in_time=0, out_time=2880, period=1, matches_box_score=True)
    assert validate_player_rotations(rotations, GAME, box)["duration_seconds"].sum() == 28800
    stale = rotations.copy()
    stale.loc[0, "plus_minus"] = -1
    with pytest.raises(ValueError, match="plus-minus disagrees"):
        validate_player_rotations(stale, GAME, box)
    impossible = rotations.copy()
    impossible.loc[0, "out_time"] = 2875
    with pytest.raises(ValueError, match="five distinct players"):
        validate_player_rotations(impossible, GAME, box)


def test_published_events_defer_parsing_when_deadline_reached(tmp_path):
    collector = AdvancedCollector(_HTTP(_Response(_published_events())), _store(tmp_path), now=lambda: NOW)
    result = collector.collect_published("2025-26", deadline=NOW)
    assert result["game_checks"] == result["events"] == result["shots"] == 0


def test_defender_metrics_require_explicit_pairings_and_support():
    data = pd.DataFrame([
        {"game_id": GAME["game_id"], "player_id": 101, "defender_id": 201, "possessions": 20.5,
         "minutes": 4, "attempts": 8, "makes": 3, "points": 7},
        {"game_id": GAME["game_id"], "player_id": 102, "defender_id": 201, "possessions": 5.,
         "minutes": 2, "attempts": 2, "makes": 1, "points": 2},
    ])
    matches = defender_profile(data, defender_id=201)
    assert matches["player_id"].tolist() == [101]
    assert matches["fg_pct"].iloc[0] == .375
    assert defender_profile(data, player_id=103).empty


def test_team_profiles_use_both_verified_boxes_for_rates_and_allocations():
    home = {"team_id": HOME, "opponent_id": AWAY, "home": True, "pts": 110, "fgm": 40, "fga": 83,
            "fg3m": 12, "fg3a": 29, "ftm": 18, "fta": 20, "oreb": 10, "dreb": 30, "reb": 40,
            "ast": 24, "tov": 11, "stl": 8, "blk": 4, "pf": 22, "game_minutes": 53}
    away = home | {"team_id": AWAY, "opponent_id": HOME, "home": False, "pts": 105, "fgm": 38, "fga": 87,
                   "fg3m": 13, "fg3a": 35, "ftm": 16, "fta": 22, "oreb": 9, "dreb": 31, "reb": 40}
    boxes = pd.DataFrame([GAME | home, GAME | away])
    result = team_game_profile(boxes, team_id=HOME)
    assert result["opp_pts"].iloc[0] == 105 and result["opp_fta"].iloc[0] == 22
    assert result["efg_pct"].iloc[0] == pytest.approx(46 / 83)
    assert result["estimated_possessions"].iloc[0] == pytest.approx(92.8)
    assert result["pace_per_48"].iloc[0] < 95
    assert result["possession_source"].iloc[0] == "includes_box_estimate"


def test_lineup_detection_reconciles_exact_playing_times_and_rejects_ambiguous_names(tmp_path):
    home = [(101, "Player Young", 6), (102, "Player Brown", 48), (103, "Player Red", 48),
            (104, "Player Green", 48), (105, "Player White", 48), (106, "Player Bench", 42)]
    away = [(200 + i, f"Away Player {i}", 48) for i in range(1, 6)]
    players = pd.DataFrame([{"game_id": GAME["game_id"], "player_id": person, "team_id": team,
                             "player_name": name, "started": person != 106, "played": True,
                             "minutes": minutes, "home": team == HOME, "pts": 2 if person == 101 else 0}
                            for team, group in ((HOME, home), (AWAY, away)) for person, name, minutes in group])
    events = pd.DataFrame([{"game_id": GAME["game_id"], "game_date": GAME["game_date"], "event_id": 1,
                            "period": 1, "elapsed_seconds": 21, "action_type": "Made Shot", "description": "Shot",
                            "made": True, "shot_value": 2, "team_id": HOME, "player_id": 101},
                           {"game_id": GAME["game_id"], "game_date": GAME["game_date"], "event_id": 2,
                            "period": 1, "elapsed_seconds": 360, "action_type": "Substitution",
                            "description": "SUB: Bench FOR Young", "team_id": HOME, "player_id": 106},
                           {"game_id": GAME["game_id"], "game_date": GAME["game_date"], "event_id": 3,
                            "period": 2, "elapsed_seconds": 730, "action_type": "period", "description": "Start"},
                           {"game_id": GAME["game_id"], "game_date": GAME["game_date"], "event_id": 4,
                            "period": 3, "elapsed_seconds": 1440, "action_type": "period", "description": "Start"},
                           {"game_id": GAME["game_id"], "game_date": GAME["game_date"], "event_id": 5,
                            "period": 4, "elapsed_seconds": 2880, "action_type": "period", "description": "End"}])
    stints, rejected = lineup_stints(events, players)
    assert not rejected and stints["home_points"].tolist() == [2, 0, 0, 0, 0]
    assert common_units(stints, HOME)["minutes"].tolist() == [42.0, 6.0]
    recorded_outgoing = events.copy()
    recorded_outgoing.loc[recorded_outgoing.event_id.eq(2), "player_id"] = 101
    replay, rejected = lineup_stints(recorded_outgoing, players)
    pd.testing.assert_frame_equal(stints, replay)
    assert not rejected
    store = ParquetStore(tmp_path)
    event_archive = events.assign(season=GAME["season"], revision="event-1", retrieved_at=NOW.isoformat(),
                                  source="https://fixture.example", source_kind="historical_archive")
    first = players.assign(revision="box-1", retrieved_at=NOW.isoformat())
    store.append({"advanced_events": event_archive, "players": first})
    after = NOW + timedelta(hours=1)
    result = save_lineups(store, now=lambda: after)
    assert result["games_verified"] == 1 and result["stints"] == 5
    first_view = store.view()
    assert read_lineups(first_view, cutoff=NOW).empty
    assert read_lineups(first_view, cutoff=after, team_id=HOME)["box_revision"].unique().tolist() == ["box-1"]
    assert save_lineups(store, now=lambda: after)["commit"] is None
    players.loc[players.player_id.eq(102), "player_name"] = "Another Young"
    invalid, rejected = lineup_stints(events, players)
    assert invalid.empty and "conflict" in rejected[GAME["game_id"]]
    second = players.assign(revision="box-2", retrieved_at=after.isoformat())
    versions = pd.DataFrame([{"game_id": GAME["game_id"], "revision": "box-2"}])
    store.append({"players": second, "box_versions": versions})
    result = save_lineups(store, now=lambda: after + timedelta(minutes=1))
    assert result["games_checked"] == 1 and result["games_verified"] == 0
    current = store.view()
    assert lineup_coverage(current)["state"].tolist() == ["unavailable"]
    assert read_lineups(current).empty
    assert len(read_lineups(current, cutoff=after)) == 5
