"""Mixed-sport entry separates parsed terms from verified result readiness."""

import pytest

from src.phase53.markets import condition_text, market_support
from src.phase53.parser import Resolver, parse_text


NOW = "2026-12-19T22:00:00Z"
EVENT_DATE = "2026-12-19"


@pytest.fixture
def resolver():
    games = [{"game_id": "nba-1", "status": "scheduled", "tipoff_at": "2026-12-20T01:00:00Z",
              "home_team": "BOS", "away_team": "SAS", "home_team_id": 1, "away_team_id": 2}]
    players = [{"player_id": 11, "player_name": "Jayson Tatum", "team_id": 1},
               {"player_id": 22, "player_name": "Victor Wembanyama", "team_id": 2}]
    return Resolver(games, players)


def test_mixed_single_line_retains_each_sport_and_original_conditions(resolver):
    slip = parse_text(
        "$10 FanDuel Tatum 18+ points and [NFL] Chiefs -3.5 vs Broncos today / "
        "CFB Alabama ML vs Georgia today; EPL Arsenal vs Chelsea over 2.5 goals today; "
        "ATP Alcaraz beats Sinner 2026-12-20 @ +550",
        resolver, now=NOW)
    legs = [row["leg"] for row in slip["entries"]]
    assert slip["sport"] == "MIXED"
    assert slip["sports"] == ["NBA", "NFL", "NCAAF", "SOCCER", "TENNIS"]
    assert (slip["platform"], slip["stake"], slip["odds"]) == ("fanduel", "10", "+550")
    assert [(leg["sport"], leg["market"]) for leg in legs] == [
        ("NBA", "pts"), ("NFL", "spread"), ("NCAAF", "moneyline"),
        ("SOCCER", "game_total"), ("TENNIS", "moneyline"),
    ]
    nba, nfl, college, soccer, tennis = legs
    assert (nba["game_id"], nba["player_id"], nba["operator"], nba["threshold"]) == ("nba-1", 11, ">=", "18")
    assert (nfl["team"], nfl["opponent_name"], nfl["threshold"]) == ("Kansas City Chiefs", "Denver Broncos", "-3.5")
    assert (college["team"], college["opponent_name"]) == ("Alabama Crimson Tide", "Georgia Bulldogs")
    assert (soccer["league"], soccer["team"], soccer["opponent_name"]) == ("eng.1", "Arsenal", "Chelsea")
    assert (tennis["league"], tennis["player_name"], tennis["opponent_name"], tennis["event_date"]) == (
        "atp", "Carlos Alcaraz", "Jannik Sinner", "2026-12-20",
    )
    assert all(market_support(leg)["automatically_settleable"] for leg in legs)
    assert not any(market_support(leg)["statistical_prediction_available"] for leg in legs[1:])


@pytest.mark.parametrize("text,sport,market,name,league", [
    ("Chiefs ML today", "NFL", "moneyline", "Kansas City Chiefs", None),
    ("Ohio State +2.5 today", "NCAAF", "spread", "Ohio State Buckeyes", None),
    ("Manchester United under 2.5 goals today", "SOCCER", "team_total", "Manchester United", None),
    ("Soccer EPL Arsenal vs Chelsea draw today", "SOCCER", "draw", "Arsenal", "eng.1"),
    ("UCL Barcelona vs Bayern both teams to score today", "SOCCER", "both_teams_threshold", "Barcelona", "uefa.champions"),
    ("Gauff vs Sabalenka over 2.5 sets today", "TENNIS", "total_sets", "Coco Gauff", None),
    ("WTA Coco Gauff over 3.5 aces today", "TENNIS", "aces", "Coco Gauff", "wta"),
])
def test_external_bets_infer_or_explicitly_resolve_sport(resolver, text, sport, market, name, league):
    entry, = parse_text(text, resolver, now=NOW)["entries"]
    leg = entry["leg"]
    assert (leg["sport"], leg["market"], leg.get("team") or leg.get("player_name"), leg.get("league")) == (
        sport, market, name, league,
    )
    assert leg["event_date"] == EVENT_DATE
    assert market_support(leg)["automatically_settleable"]
    assert not entry["issues"]
    assert name in condition_text(leg)


def test_standalone_sport_headers_do_not_reassign_other_legs(resolver):
    slip = parse_text("NFL\nChicago Bears moneyline today\nTatum over 18.5 points\n"
                      "EPL\nArsenal ML today\nTennis\nDjokovic ML today", resolver, now=NOW)
    assert slip["sports"] == ["NFL", "NBA", "SOCCER", "TENNIS"]
    assert "league" not in slip["entries"][1]["leg"]
    assert slip["entries"][2]["leg"]["league"] == "eng.1"


@pytest.mark.parametrize("text,required_phrase", [
    ("Spurs ML today", "NBA, SOCCER"),
    ("Wemby [NBA] [NFL] over 2.5 points", "conflicting sports"),
    ("NCAAF OSU ML today", "more than one"),
    ("Chicago Bears moneyline", "event date"),
    ("NFL Chiefs vs Broncos game total today", "operator and line"),
    ("NFL Chiefs ML today 2026-12-20", "multiple dates"),
    ("Tennis Alcaraz over 2.5 total sets today", "needed to match"),
    ("Patrick Mahomes over 250.5 passing yards today", "needed to match"),
    ("NFL Travis Kelce anytime touchdown today", "manual"),
])
def test_ambiguity_and_insufficient_booked_terms_cannot_settle(resolver, text, required_phrase):
    entry, = parse_text(text, resolver, now=NOW)["entries"]
    assert any(required_phrase in issue for issue in entry["issues"])
    assert not market_support(entry["leg"])["automatically_settleable"]


def test_football_prop_accepts_booked_matchup_and_separate_provider_reference(resolver):
    entry, = parse_text(
        "Mahomes (Chiefs vs Broncos) over 249.5 passing yards ESPN event ID 401123456",
        resolver, now=NOW)["entries"]
    leg = entry["leg"]
    assert (leg["sport"], leg["player_name"], leg["team"], leg["opponent_name"]) == (
        "NFL", "Patrick Mahomes", "Kansas City Chiefs", "Denver Broncos",
    )
    assert leg["event_id"] == "401123456" and "game_id" not in leg
    assert market_support(leg)["automatically_settleable"]
