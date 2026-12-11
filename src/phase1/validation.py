"""Validation and derived statistics for the Phase 1 storage boundary."""
from datetime import date
import math
from numbers import Integral, Real
import re

from src.phase1.storage import timestamp
from src.preprocess import STATS

TEAM_IDS = dict(zip(
    "ATL BOS CLE NOP CHI DAL DEN GSW HOU LAC LAL MIA MIL MIN BKN NYK ORL IND PHI PHX POR SAC SAN OKC TOR UTA MEM WAS DET CHA".split(),
    range(1610612737, 1610612767),
))
GAME_TYPES_BY_PREFIX = {"001": "preseason", "002": "regular_season", "004": "playoffs", "005": "play_in",
                        "006": "cup_final"}
NBA_GAME_TYPES = frozenset(GAME_TYPES_BY_PREFIX.values())
STATUSES = {"scheduled", "in_progress", "final", "postponed", "canceled", "unknown"}
COUNT_STATS = set(STATS) - {"minutes", "plus_minus"}
REQUIRED_TEAM_STATS = COUNT_STATS | {"minutes"}
TIMESTAMPS = ("event_time", "published_at", "retrieved_at", "completed_at", "observed_at")
SHOT_PAIRS = (("fgm", "fga"), ("fg3m", "fg3a"), ("ftm", "fta"))
OPTIONAL_STATS = {
    "usage_pct", "off_rating", "def_rating", "net_rating", "ast_pct", "reb_pct", "tov_pct",
    "tm_tov_pct", "pace", "possessions", "fg_pct", "fg3_pct", "ft_pct", "efg_pct", "ts_pct",
}


def team_id(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value not in TEAM_IDS.values():
        raise ValueError(f"Invalid NBA team ID {value!r}")
    return int(value)


def player_id(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"Invalid NBA player ID {value!r}")
    return int(value)


def validate_times(row):
    if not row.get("source"):
        raise ValueError("Source is missing")
    retrieved = timestamp(row.get("retrieved_at"))
    for key in TIMESTAMPS:
        if row.get(key) is not None:
            stamp = timestamp(row[key])
            if key in {"published_at", "completed_at"} and stamp > retrieved:
                raise ValueError(f"{key} is later than retrieval")
    return retrieved


def game_type_for_id(game_id, season):
    """Classify official NBA franchise competition IDs in their matching season."""
    if not isinstance(season, str) or not re.fullmatch(r"20[0-9]{2}-[0-9]{2}", season):
        return None
    first = int(season[:4])
    if (season[-2:] != f"{(first + 1) % 100:02d}" or not isinstance(game_id, str)
            or not re.fullmatch(rf"[0-9]{{3}}{season[2:4]}[0-9]{{5}}", game_id)):
        return None
    return GAME_TYPES_BY_PREFIX.get(game_id[:3])


def validate_game(game):
    identifier, season = game["game_id"], game["season"]
    game_type = game_type_for_id(identifier, season)
    if game_type is None:
        raise ValueError(f"Invalid NBA franchise game ID {identifier!r} for {season!r}")
    if (game.get("game_type") not in (None, game_type)
            or game.get("regular_season") not in (None, game_type == "regular_season")):
        raise ValueError(f"Game type conflicts with NBA game ID {identifier!r}")
    first = int(season[:4])
    game_day = date.fromisoformat(game["game_date"])
    if game_day.year not in {first, first + 1}:
        raise ValueError("Calendar date is outside the assigned season")
    if game["status"] not in STATUSES:
        raise ValueError(f"Invalid game status {game['status']!r}")
    if team_id(game["home_team_id"]) == team_id(game["away_team_id"]):
        raise ValueError("The same team cannot play both sides")
    validate_times(game)
    tipoff = timestamp(game["tipoff_at"]) if game.get("tipoff_at") else None
    complete = timestamp(game["completed_at"]) if game.get("completed_at") else None
    if tipoff is not None and complete is not None and complete <= tipoff:
        raise ValueError("Game completion must occur after tipoff")


def _number(row, field, required):
    value = row.get(field)
    if value is None and not required:
        return
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            or (field not in {"plus_minus", "net_rating"} and value < 0)
            or (field in COUNT_STATS | {"plus_minus"} and value != int(value))):
        raise ValueError(f"Invalid or missing {field}: {value!r}")


def validate_stats(row, required):
    for field in set(STATS) | OPTIONAL_STATS:
        _number(row, field, field in required)
    for made, attempted in SHOT_PAIRS:
        if row.get(made) is not None and row.get(attempted) is not None and row[made] > row[attempted]:
            raise ValueError(f"{made} exceeds {attempted}")
    for three, all_shots in (("fg3m", "fgm"), ("fg3a", "fga")):
        if row.get(three) is not None and row.get(all_shots) is not None and row[three] > row[all_shots]:
            raise ValueError(f"{three} exceeds {all_shots}")
    if all(row.get(stat) is not None for stat in ("reb", "oreb", "dreb")) and row["reb"] != row["oreb"] + row["dreb"]:
        raise ValueError("Rebounds do not equal offensive plus defensive rebounds")
    if all(row.get(stat) is not None for stat in ("pts", "ftm", "fgm", "fg3m")):
        if row["pts"] != 2 * row["fgm"] + row["fg3m"] + row["ftm"]:
            raise ValueError("Points do not match the made shots")


def validate_box(game, players, teams):
    """Reject incomplete final boxes before committing any matching player/team records."""
    validate_game(game)
    if game["status"] != "final":
        raise ValueError("Only final games may have a final box score")
    expected = {game["home_team_id"], game["away_team_id"]}
    if len(teams) != 2 or {row["team_id"] for row in teams} != expected:
        raise ValueError("Expected exactly one team box score for each scheduled team")
    if not players or len({player_id(row["player_id"]) for row in players}) != len(players):
        raise ValueError("Player box scores are empty or contain duplicate player IDs")
    for row in [*players, *teams]:
        validate_times(row)
        if row["game_id"] != game["game_id"] or {team_id(row["team_id"]), team_id(row["opponent_id"])} != expected:
            raise ValueError("Box score game or team does not match the schedule")
        if row.get("home") is not None and bool(row["home"]) != (row["team_id"] == game["home_team_id"]):
            raise ValueError("Box score home/away association differs from the schedule")
    for row in players:
        if not row.get("player_name") or not isinstance(row.get("played"), bool):
            raise ValueError("Player name or participation flag is missing")
        if row.get("started") is not None and not isinstance(row["started"], bool):
            raise ValueError("Player starting status must be boolean or null")
        if row.get("started") and not row["played"]:
            raise ValueError("A starter cannot be a nonparticipant")
        validate_stats(row, STATS if row["played"] else ())
        if row["played"] and row["minutes"] < 0:
            raise ValueError("An appearance requires valid playing time")
    for row in teams:
        validate_stats(row, REQUIRED_TEAM_STATS)
        active = [player for player in players if player["team_id"] == row["team_id"] and player["played"]]
        if len(active) < 5:
            raise ValueError("Fewer than five participating players for a team")
        count = sum(player.get("started") is True for player in active)
        if count > 5 or (all(player.get("started") is not None for player in active) and count != 5):
            raise ValueError("Invalid number of starters")
        for field in ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta"):
            if sum(player[field] for player in active) != row[field]:
                raise ValueError(f"Team and player {field} totals disagree")
        side = "home" if row["team_id"] == game["home_team_id"] else "away"
        schedule_score = game.get(f"{side}_score")
        if schedule_score is not None and row["pts"] != schedule_score:
            raise ValueError("Team points disagree with the final schedule score")


def derived_stats(row):
    """Add shooting ratios and joint outcomes without filling source nulls."""
    computations = {
        "fg_pct": ("fgm", "fga", lambda a, b: a / b),
        "fg3_pct": ("fg3m", "fg3a", lambda a, b: a / b),
        "ft_pct": ("ftm", "fta", lambda a, b: a / b),
        "efg_pct": ("fgm", "fg3m", "fga", lambda a, b, c: (a + 0.5 * b) / c),
        "ts_pct": ("pts", "fga", "fta", lambda a, b, c: a / (2 * (b + 0.44 * c))),
    }
    result = dict(row)
    estimated = []
    for field, (*inputs, formula) in computations.items():
        if result.get(field) is not None:
            continue
        values = [result.get(name) for name in inputs]
        if all(value is not None for value in values):
            try:
                result[field] = formula(*values)
                estimated.append(field)
            except ZeroDivisionError:
                result[field] = None
    if estimated:
        result["derived_shooting_fields"] = ",".join(estimated)
    for name, parts in (("pts_reb", ("pts", "reb")), ("pts_ast", ("pts", "ast")),
                        ("reb_ast", ("reb", "ast")), ("pts_reb_ast", ("pts", "reb", "ast"))):
        if all(result.get(part) is not None for part in parts):
            result[name] = sum(result[part] for part in parts)
    if all(result.get(field) is not None for field in ("pts", "reb", "ast", "stl", "blk")):
        categories = sum(result[field] >= 10 for field in ("pts", "reb", "ast", "stl", "blk"))
        result.update(double_double=categories >= 2, triple_double=categories >= 3)
    return result
