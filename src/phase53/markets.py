"""Market registration and independent evidence-readiness labels."""
from dataclasses import dataclass
from operator import eq, ge, gt, le, lt

from src.phase2.targets import DOUBLE_FIELDS
from src.preprocess import TARGETS


@dataclass(frozen=True)
class Market:
    label: str
    subject: str
    fields: tuple[str, ...]
    aliases: tuple[str, ...]


PERIODS = {"full_game": "Full game", "q1": "First quarter", "q2": "Second quarter",
           "q3": "Third quarter", "q4": "Fourth quarter", "h1": "First half",
           "h2": "Second half", "overtime": "Overtime", "regulation": "Regulation"}
OPERATORS = {">": gt, ">=": ge, "<": lt, "<=": le, "=": eq}
DIRECTIONS = {">": "Over", ">=": "At least", "<": "Under", "<=": "At most", "=": "Exactly"}
PERIOD_STATS = frozenset("pts reb ast fg3m fg3a fgm fga ftm fta stl blk tov oreb dreb pf".split())
NBA_TEAMS = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons", "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "Los Angeles Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans",
    "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers",
    "PHX": "Phoenix Suns", "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}
_PLAYER = {
    "pts": ("Points", "points|point|pts"),
    "reb": ("Rebounds", "rebounds|rebound|rebs|reb"),
    "ast": ("Assists", "assists|assist|asts|ast"),
    "fg3m": ("Made threes", "three pointers made|3 pointers made|3 point field goals made|made threes|3pt made|threes|3pm|fg3m"),
    "fg3a": ("Three-point attempts", "three point attempts|three pointers attempted|3 pointers attempted|3 point attempts|3pt attempts|3pa|fg3a"),
    "fgm": ("Field goals made", "field goals made|made field goals|field goal makes|fgm"),
    "fga": ("Field-goal attempts", "field goal attempts|field goals attempted|fga"),
    "ftm": ("Free throws made", "free throws made|free throw makes|made free throws|ftm"),
    "fta": ("Free-throw attempts", "free throw attempts|free throws attempted|fta"),
    "stl": ("Steals", "steals|steal|stl"),
    "blk": ("Blocks", "blocks|block|blk"),
    "tov": ("Turnovers", "turnovers|turnover|tov|to"),
    "oreb": ("Offensive rebounds", "offensive rebounds|offensive boards|oreb"),
    "dreb": ("Defensive rebounds", "defensive rebounds|defensive boards|dreb"),
    "pf": ("Personal fouls", "personal fouls|fouls|pf"),
    "minutes": ("Minutes played", "minutes played|minutes|mins|min"),
    "fantasy_score": ("Fantasy score", "fantasy score|fantasy points|fantasy"),
}
_COMBINATION = {
    "pts_reb_ast": ("Points + rebounds + assists", ("pts", "reb", "ast"), "points + rebounds + assists|pra"),
    "pts_reb": ("Points + rebounds", ("pts", "reb"), "points + rebounds|pr"),
    "pts_ast": ("Points + assists", ("pts", "ast"), "points + assists|pa"),
    "reb_ast": ("Rebounds + assists", ("reb", "ast"), "rebounds + assists|ra"),
    "stl_blk": ("Steals + blocks", ("stl", "blk"), "steals + blocks|stocks|sb"),
    "double_double": ("Double-double", DOUBLE_FIELDS, "double double|double-double"),
    "triple_double": ("Triple-double", DOUBLE_FIELDS, "triple double|triple-double"),
}
MARKET_DEFINITIONS = {key: Market(label, "player", (key,), tuple(aliases.split("|")))
                      for key, (label, aliases) in _PLAYER.items()}
MARKET_DEFINITIONS.update({key: Market(label, "player", fields, tuple(aliases.split("|")))
                           for key, (label, fields, aliases) in _COMBINATION.items()})
MARKET_DEFINITIONS.update({
    "moneyline": Market("Moneyline", "team", (), ("moneyline", "money line", "match winner", "draw no bet", "to win", "ml")),
    "spread": Market("Point spread", "team", (), ("point spread", "spread", "to cover", "cover", "handicap")),
    "game_total": Market("Game total", "game", (), ("game total", "total points", "total")),
    "team_total": Market("Team total", "team", (), ("team total", "team points")),
    "winning_margin": Market("Winning margin", "team", (), ("winning margin", "margin")),
    "both_teams_threshold": Market("Both teams to reach a scoring threshold", "game", (),
                                   ("both teams to reach", "both teams to score", "both teams")),
    "overtime": Market("Overtime periods", "game", (), ("go to overtime", "overtime", "ot")),
    "custom": Market("Custom selection", "manual", (), ()),
})

_EXTERNAL_PLAYER = {
    "passing_yards": ("Passing yards", ("passing yards", "pass yards", "passing yds", "pass yds")),
    "rushing_yards": ("Rushing yards", ("rushing yards", "rush yards", "rushing yds", "rush yds")),
    "receiving_yards": ("Receiving yards", ("receiving yards", "receiving yds", "rec yards", "rec yds")),
    "receptions": ("Receptions", ("receptions", "catches", "recs")),
    "passing_touchdowns": ("Passing touchdowns", ("passing touchdowns", "passing touchdown", "passing tds", "pass tds", "pass td")),
    "rushing_touchdowns": ("Rushing touchdowns", ("rushing touchdowns", "rushing touchdown", "rushing tds", "rush tds", "rush td")),
    "receiving_touchdowns": ("Receiving touchdowns", ("receiving touchdowns", "receiving touchdown", "receiving tds", "rec tds", "rec td")),
    "anytime_touchdown": ("Anytime touchdown", ("anytime touchdown", "anytime td", "atd")),
    "goals": ("Goals", ("goals", "goal")),
    "shots_on_target": ("Shots on target", ("shots on target", "shot on target", "sot")),
    "aces": ("Aces", ("aces", "ace")),
    "double_faults": ("Double faults", ("double faults", "double fault", "double-faults")),
}
MARKET_DEFINITIONS.update({key: Market(label, "player", (), aliases) for key, (label, aliases) in _EXTERNAL_PLAYER.items()})
MARKET_DEFINITIONS.update({
    "total_sets": Market("Total sets", "game", (), ("total sets", "sets")),
    "total_games": Market("Total games", "game", (), ("total games", "games")),
    "draw": Market("Draw", "game", (), ("draw", "tie")),
})
FOOTBALL_STATS = frozenset({"passing_yards", "rushing_yards", "receiving_yards", "receptions", "passing_touchdowns",
                            "rushing_touchdowns", "receiving_touchdowns"})
SOCCER_STATS = frozenset({"goals", "shots_on_target"})
TENNIS_STATS = frozenset({"aces", "double_faults"})
EXTERNAL_MARKETS = {
    "NFL": {"moneyline", "spread", "game_total", "team_total"} | FOOTBALL_STATS,
    "NCAAF": {"moneyline", "spread", "game_total", "team_total"} | FOOTBALL_STATS,
    "SOCCER": {"moneyline", "spread", "game_total", "team_total", "both_teams_threshold", "draw"} | SOCCER_STATS,
    "TENNIS": {"moneyline", "total_sets", "total_games"} | TENNIS_STATS,
}


def external_tracking_supported(leg):
    sport, market = leg.get("sport"), leg.get("market")
    if leg.get("manual") or market not in EXTERNAL_MARKETS.get(sport, ()):
        return False
    if leg.get("period", "full_game") not in ({"full_game", "regulation"} if sport == "SOCCER" else {"full_game"}):
        return False
    identity = leg.get("event_id") or leg.get("provider_event_id")
    date = leg.get("event_date")
    team, player = leg.get("team"), leg.get("player_name")
    opponent = leg.get("opponent_name") or leg.get("opponent")
    if not (identity or date):
        return False
    if market == "moneyline" and sport == "TENNIS":
        return bool(player)
    subject = MARKET_DEFINITIONS[market].subject
    if subject == "team":
        return bool(team)
    if subject == "player":
        return bool(player and (identity or team or sport == "TENNIS"))
    return bool(identity or (team or player) and opponent)


def market_support(leg):
    market = MARKET_DEFINITIONS[leg["market"]]
    period, nba = leg.get("period", "full_game"), leg.get("sport", "NBA") == "NBA"
    if market.subject == "player":
        automatic = bool(market.fields) and (period == "full_game" or set(market.fields) <= PERIOD_STATS)
        if leg["market"] == "fantasy_score":
            automatic = period == "full_game" and bool(leg.get("scoring_profile"))
    else:
        automatic = (leg["market"] not in {"draw", "total_sets", "total_games"} and market.subject in {"team", "game"}
                     and (leg["market"] != "overtime" or period == "full_game"))
    identified = bool(leg.get("game_id") and
                      (market.subject != "player" or leg.get("player_id")) and
                      (market.subject != "team" or leg.get("team_id")))
    tier = (automatic and identified and nba and not leg.get("manual")) if nba else external_tracking_supported(leg)
    exact_frozen = (period == "full_game" and leg["market"] in TARGETS and
                    leg.get("operator") == ">=" and str(leg.get("threshold")) in {
                        str(TARGETS[leg["market"]]), f'{TARGETS[leg["market"]]}.0'})
    predicted = period == "full_game" and (leg["market"] in TARGETS or
                leg["market"] in {"moneyline", "spread", "game_total", "team_total"})
    return {"recordable": True, "automatically_settleable": bool(tier),
            "statistical_prediction_available": bool(predicted and nba),
            "prospectively_validated": False, "frozen_reference_target": bool(exact_frozen and nba)}


def condition_text(leg):
    subject = leg.get("player_name") or leg.get("team") or ""
    label = MARKET_DEFINITIONS[leg["market"]].label
    if (MARKET_DEFINITIONS[leg["market"]].subject == "game" and subject
            and (opponent := leg.get("opponent_name") or leg.get("opponent"))):
        subject = f"{subject} vs {opponent}"
    if leg["market"] == "moneyline":
        condition = "To win"
    elif leg["market"] == "spread":
        line = float(leg["threshold"])
        condition = f"{line:+g} point spread"
    elif leg["market"] == "custom":
        condition = leg.get("label") or label
    elif leg["market"] == "draw":
        condition = "Match to draw"
    elif leg["market"] == "anytime_touchdown":
        condition = "Anytime touchdown"
    else:
        condition = f'{DIRECTIONS[leg["operator"]]} {leg["threshold"]} {label.lower()}'
    return " · ".join(filter(None, (subject, condition, PERIODS.get(leg.get("period", "full_game")))))
