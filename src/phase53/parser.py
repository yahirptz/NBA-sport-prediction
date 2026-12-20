"""Deterministic local wager entry with explicit ambiguity and editable suggestions."""
from collections import defaultdict
from datetime import date, timedelta
from difflib import SequenceMatcher
from itertools import chain
import json
import re

from src.phase1.pipeline import rows
from src.phase1.storage import latest, timestamp
from src.phase53.markets import (EXTERNAL_MARKETS, FOOTBALL_STATS, MARKET_DEFINITIONS, NBA_TEAMS, SOCCER_STATS,
                                 TENNIS_STATS, external_tracking_supported)
from src.phase53.sports_identity import external_names, known_sports, normalized, sport_tag
from src.phase53.store import PLATFORMS, decimal_value


SPORTS = ("NBA", "NFL", "NCAAF", "Soccer", "Tennis", "NHL", "MLB", "NCAAB", "Other")
NICKNAMES = {"wemby": "victor wembanyama", "lebron": "lebron james", "king james": "lebron james",
             "tatum": "jayson tatum", "sga": "shai gilgeous alexander", "jokic": "nikola jokic",
             "joker": "nikola jokic", "steph": "stephen curry", "giannis": "giannis antetokounmpo",
             "luka": "luka doncic", "kd": "kevin durant", "ant": "anthony edwards"}
_PERIOD = {
    "q1": r"q(?:uarter|rt|tr)?\s*1|1(?:st)?\s*(?:quarter|qtr|qrt)|first\s+quarter",
    "q2": r"q(?:uarter|rt|tr)?\s*2|2(?:nd)?\s*(?:quarter|qtr|qrt)|second\s+quarter",
    "q3": r"q(?:uarter|rt|tr)?\s*3|3(?:rd)?\s*(?:quarter|qtr|qrt)|third\s+quarter",
    "q4": r"q(?:uarter|rt|tr)?\s*4|4(?:th)?\s*(?:quarter|qtr|qrt)|fourth\s+quarter",
    "h1": r"(?:h\s*1|1h)|1(?:st)?\s*half|first\s+half",
    "h2": r"(?:h\s*2|2h)|2(?:nd)?\s*half|second\s+half",
    "regulation": r"regulation(?:\s+only)?|90\s*[- ]?\s*minutes?\s+only",
    "overtime": r"overtime\s+only|ot\s+only",
    "full_game": r"full\s+(?:game|time|match)",
}
PERIOD_PATTERNS = {key: re.compile(rf"\b(?:{pattern})\b", re.I) for key, pattern in _PERIOD.items()}
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
COMPARISON = re.compile(rf"(?<!\w)(at least|at most|more than|less than|over|under|higher|lower|>=|<=|>|<|=|o\s*(?={NUMBER})|u\s*(?={NUMBER}))\s*([+-]?{NUMBER})", re.I)
INCLUSIVE = re.compile(rf"(?<![\d.])({NUMBER})\s*\+(?!\w)")
HANDICAP = re.compile(rf"(?<!\w)[+-]{NUMBER}\b")
DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|today|tomorrow|yesterday)\b", re.I)
AMOUNT = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
STAKE = re.compile(rf"(?<!\w)(?:\b(?:stake|wager(?:ed)?|risk|bet|entry fee|amount|for)\s*[:=]?\s*)?"
                   rf"(?:\$\s*(?P<dollars>{AMOUNT})|(?P<units>{NUMBER})\s*(?:units?|u)\b)"
                   rf"|\b(?:stake|wager(?:ed)?|risk|bet|entry fee|amount)\s*[:=]?\s+(?P<explicit>{AMOUNT})(?![\w.])", re.I)
ODDS = re.compile(rf"(?:(?P<format>\b(?:american|decimal))(?:\s+odds)?|\bodds|@)\s*[:=]?\s*"
                  rf"(?P<price>[+-]?{NUMBER})(?![\w.])|\(\s*(?P<parenthetic>[+-][1-9]\d{{2,}})\s*\)", re.I)
MULTIPLIER = re.compile(rf"(?<![\w.])(?:\b(?:(?:payout\s+)?multiplier)\s*[:=]?\s*(?P<tagged>{NUMBER})\s*[x×]?"
                        rf"|(?P<factor>{NUMBER})\s*[x×](?:\s+payout)?)(?!\w)", re.I)
AMERICAN = re.compile(r"[+-][1-9]\d{2,}")
TRAILING_AMERICAN = re.compile(r"(?<=\s)([+-][1-9]\d{2,})\s*$")
PAYOUT = re.compile(rf"\b(?P<label>actual\s+(?:total\s+)?(?:payout|return(?:ed amount)?)|amount returned|"
                    rf"settled payout|paid|potential\s+(?:total\s+)?(?:payout|return)|total\s+(?:payout|return)|"
                    rf"payout|to win|potential\s+(?:net\s+)?profit)\s*[:=]?\s*\$?\s*(?P<amount>{AMOUNT})(?![\w.])", re.I)
PARTS = re.compile(r"[;|•\n]|,(?!\d)")
SELECTION_JOIN = re.compile(r"\s+(?:and|&|/)\s+", re.I)
MATCHUP = re.compile(r"\s*(?:@|\bv(?:s\.?)?(?=\s)|\bat\b|\bagainst\b)\s*", re.I)
OPPONENT_SUFFIX = re.compile(r"^\s*(?:@|v(?:s\.?)?|at|against)\s+(.+)$", re.I)
EVENT_REFERENCE = re.compile(r"\b(?:espn\s+)?(?:event|game|match)(?:\s*id|\s*#)\s*[:=]?\s*(\d{5,20})\b", re.I)
PARENTHESES = re.compile(r"\(([^()]+)\)|\[([^\[\]]+)\]")
DECORATION = {"entry", "stake", "selection", "selections", "pick em", "bet slip", "parlay", "sportsbook", "payout",
              "odds", "multiplier", "power play", "flex", "flex play", "amount", "wager", "bet", "entry fee", "amount wagered"}
TERMINAL_STATUS = {"won", "lost", "push", "void", "cashed out", "settled", "pending"}
MARKET_PATTERNS = sorted(
    ((alias, key, re.compile(rf"\b{re.escape(alias).replace(r'\ ', r'\s+')}\b", re.I))
     for key, market in MARKET_DEFINITIONS.items() for alias in market.aliases), key=lambda row: -len(row[0]))


def _dates(line, today):
    values = set()
    for match in DATE.finditer(line):
        text = match.group().casefold()
        rel = {"today": 0, "tomorrow": 1, "yesterday": -1}
        try:
            values.add(today + timedelta(days=rel[text]) if text in rel else date.fromisoformat(text))
        except ValueError:
            return None, "Check the stated date."
    if len(values) > 1:
        return None, "This selection contains multiple dates."
    return next(iter(values), None), None


class Resolver:
    def __init__(self, games=(), players=(), *, zone="America/Chicago"):
        self.zone = zone
        self.games = list(games)
        self.players = {}
        self.aliases = defaultdict(set)
        self.teams = defaultdict(set)
        self.team_ids = {}
        for team, name in NBA_TEAMS.items():
            words = name.split()
            city = " ".join(words[:-1])
            nick = words[-1]
            for alias in (team, name, nick, city):
                self.teams[normalized(alias)].add(team)
        self.teams.update({"sacramento": {"SAC"}, "portland": {"POR"}, "trail blazers": {"POR"},
                           "oklahoma city": {"OKC"}, "san antonio": {"SAS"}, "new york": {"NYK"},
                           "golden state": {"GSW"}, "la": {"LAC", "LAL"}, "sixers": {"PHI"}})
        self.game_players = defaultdict(set)
        self.historical_players = set()
        for row in sorted(players, key=lambda p: str(p.get("retrieved_at") or p.get("game_date") or "")):
            name, identity = row.get("player_name"), row.get("player_id")
            if name and identity:
                identity = int(identity)
                game_id = row.get("game_id")
                if game_id:
                    self.game_players[str(game_id)].add(identity)
                    self.historical_players.add(str(game_id))
                previous = self.players.get(identity, {})
                if previous.get("roster") and not row.get("roster"):
                    continue
                self.players[identity] = {"player_id": identity, "player_name": name, "roster": bool(row.get("roster")),
                                          "team_id": int(row["team_id"]) if row.get("team_id") else None}
                key = normalized(name)
                for alias in (key, key.split()[-1]):
                    self.aliases[alias].add(identity)
        for alias, full_name in NICKNAMES.items():
            self.aliases[alias].update(self.aliases.get(full_name, ()))
        for game in self.games:
            for side in ("home", "away"):
                if game.get(f"{side}_team_id") and game.get(f"{side}_team"):
                    code = game[f"{side}_team"]
                    self.team_ids["SAS" if code == "SAN" else code] = int(game[f"{side}_team_id"])

    @classmethod
    def from_view(cls, view, *, zone="America/Chicago"):
        games = latest(view.read("games"), ["game_id"])
        rosters = view.read("rosters")
        if not rosters.empty and {"team_id", "retrieved_at"} <= set(rosters.columns):
            latest_receipt = rosters.groupby("team_id")["retrieved_at"].transform("max")
            rosters = rosters.loc[rosters.retrieved_at.eq(latest_receipt)].assign(roster=True)
        players = view.read("players")
        if not players.empty and "game_date" in players:
            players = players.sort_values("game_date").drop_duplicates(["player_id", "game_id"], keep="last")
        fields = {"player_name", "player_id", "team_id", "game_id", "game_date", "retrieved_at", "roster"}
        selected = (rows(frame[[field for field in frame if field in fields]]) for frame in (players, rosters))
        return cls(rows(games), chain.from_iterable(selected), zone=zone)

    def subjects(self, raw, subject):
        token = normalized(raw)
        if subject == "team":
            return [{"team": key, "team_id": self.team_ids.get(key), "name": NBA_TEAMS[key]}
                    for key in sorted(self.teams.get(token, ()))]
        matches = self.aliases.get(token) or set()
        if not matches and len(token) >= 4:
            def score(item):
                name = normalized(item["player_name"])
                return max(SequenceMatcher(None, token, part).ratio() for part in (name, name.split()[-1]))
            ranked = sorted(((score(row), key) for key, row in self.players.items()), reverse=True)
            if ranked and ranked[0][0] >= .76:
                best = ranked[0][0]
                matches = [key for value, key in ranked[:6] if value >= max(.76, best - .055)]
        return [self.players[key] for key in sorted(matches)]

    def schedule(self, choices, day, *, today):
        if not choices:
            return []
        candidates = []
        for game in self.games:
            if game.get("status") in {"canceled", "unknown"} or not game.get("tipoff_at"):
                continue
            decoded = timestamp(game["tipoff_at"]).tz_convert(self.zone).date()
            if (day and decoded != day) or (day is None and not today <= decoded <= today + timedelta(days=2)):
                continue
            gid = str(game["game_id"])
            team_ids = (game.get("home_team_id"), game.get("away_team_id"))
            matching = []
            for row in choices:
                # A verified historical player box is stronger than a present-day team.
                if row.get("player_id") and gid in self.historical_players and game.get("status") == "final":
                    matches = row["player_id"] in self.game_players[gid]
                else:
                    matches = row.get("team_id") in team_ids and row.get("team_id") is not None
                if matches:
                    matching.append(row)
            if matching:
                candidates.append({"game_id": gid, "tipoff_at": game["tipoff_at"], "event_date": str(decoded),
                                   "home_team_id": team_ids[0], "away_team_id": team_ids[1],
                                   "home": game.get("home_team"), "away": game.get("away_team"),
                                   "subjects": matching})
        if not day and candidates:
            local_today = [game for game in candidates if game["event_date"] == str(today)]
            if local_today:
                return local_today
        return candidates


def _condition_fields(line):
    detected = [key for key, pattern in PERIOD_PATTERNS.items() if pattern.search(line)]
    issues = ["Choose the intended period."] if len(detected) > 1 else []
    period = next(iter(detected), "full_game")
    for pattern in PERIOD_PATTERNS.values():
        line = pattern.sub(" ", line)
    line = DATE.sub(" ", line).strip(" \t:–—·")
    if re.fullmatch(r".+?\s+(?:to beat|beats)\s+.+", line, re.I):
        line = re.sub(r"\s+(?:to beat|beats)\s+", " vs ", line, count=1, flags=re.I) + " ML"
    candidates = [(len(alias), match.start(), market, match) for alias, market, pattern in MARKET_PATTERNS
                  if (match := pattern.search(line))]
    found = max(candidates, default=None)
    market = found[2] if found else "custom"
    comp, inclusive, spread = COMPARISON.search(line), INCLUSIVE.search(line), HANDICAP.search(line)
    subject_end = found[-1].start() if found else len(line)
    operator, threshold = ">=", "1"
    if comp:
        keyword, threshold = comp.groups()
        operator = {"at least": ">=", "at most": "<=", "more than": ">", "less than": "<",
                    "over": ">", "under": "<", "higher": ">", "lower": "<", "o": ">", "u": "<"}.get(
            keyword.casefold(), keyword)
        subject_end = min(subject_end, comp.start())
    elif inclusive:
        threshold = inclusive.group(1)
        subject_end = min(subject_end, inclusive.start())
    elif spread and market in {"custom", "spread"}:
        market, operator, threshold = "spread", ">", spread.group()
        subject_end = min(subject_end, spread.start())
    elif market == "moneyline":
        operator, threshold = ">", "0"
    elif market == "draw":
        operator, threshold = "=", "0"
    elif market in {"overtime", "both_teams_threshold"} and re.search(r"\b(?:no|not)\b", line, re.I):
        operator, threshold = "=", "0"
    elif market not in {"double_double", "triple_double", "overtime", "both_teams_threshold", "anytime_touchdown"}:
        issues.append("Confirm the operator and line.")
    raw_subject = line[:subject_end].strip(" -:·([")
    raw_subject = re.sub(r"^on\s+|\s+(?:to|for)$", "", raw_subject, flags=re.I).strip()
    markers = [match.end() for match in (found[-1] if found else None, comp, inclusive, spread) if match]
    if markers and len(_side_parts(raw_subject)) < 2 and (suffix := OPPONENT_SUFFIX.match(line[max(markers):])):
        raw_subject += f" vs {suffix.group(1)}"
    return {"market": market, "period": period, "operator": operator,
            "threshold": format(decimal_value(threshold), "f")}, raw_subject, bool(comp), issues


def _side_parts(text):
    return [item.strip(" .,:·()[]") for item in MATCHUP.split(text) if item.strip(" .,:·()[]")]


def _context_team(line):
    for match in PARENTHESES.finditer(line):
        context = match[1] or match[2]
        names = _side_parts(context)
        if len(names) == 2 or len(names) == 1 and known_sports(names[0]):
            return line[:match.start()] + " " + line[match.end():], names
    return line, []


def _sport_for(subject, contextual, market, resolver, *, explicit, fallback):
    if explicit:
        return explicit, []
    names = [_side_parts(subject), contextual]
    hints = []
    for name in chain.from_iterable(names):
        token = normalized(name)
        found = known_sports(name)
        if token in resolver.teams or token in resolver.aliases:
            found.add("NBA")
        if found:
            hints.append(found)
    if market in FOOTBALL_STATS | {"anytime_touchdown"}:
        hints.append({"NFL", "NCAAF"})
    elif market in SOCCER_STATS | {"draw"}:
        hints.append({"SOCCER"})
    elif market in TENNIS_STATS | {"total_sets", "total_games"}:
        hints.append({"TENNIS"})
    elif market in {"reb", "fg3m", "fg3a", "pts_reb_ast", "double_double", "triple_double"}:
        hints.append({"NBA"})
    if not hints:
        return fallback, []
    agreement = set.intersection(*hints)
    if len(agreement) == 1:
        return next(iter(agreement)), []
    candidates = agreement or set.union(*hints)
    if fallback in candidates and fallback != "NBA":
        return fallback, []
    return "OTHER", sorted(candidates)


def _external_subject(name, sport, issues, *, player=False):
    possibilities = external_names(name, sport, player=player)
    if len(possibilities) > 1:
        label = "player" if player else "team"
        issues.append(f"Confirm the {label}. {name} matches more than one known {label}.")
        return name, sorted(possibilities)
    return next(iter(possibilities), name), []


def _external_leg(leg, subject, contextual, issues, *, comparison):
    market, sport = leg["market"], leg["sport"]
    parts = _side_parts(subject)
    if not parts:
        parts = contextual
    known_team = len(parts) == 1 and bool(external_names(parts[0], sport))
    if comparison and sport in {"NFL", "NCAAF", "SOCCER"} and market in {"custom", "pts", "goals"}:
        if len(parts) == 2:
            market = "game_total"
        elif known_team:
            market = "team_total"
    leg["market"] = market
    definition = MARKET_DEFINITIONS[market]
    is_player = definition.subject == "player" or (sport == "TENNIS" and market != "custom")
    choices = []
    previous_issues = len(issues)
    if parts:
        subject_key = "player_name" if is_player else "team"
        name, variants = _external_subject(parts[0], sport, issues, player=is_player)
        leg[subject_key] = name
        choices = [{subject_key: item, "name": item} for item in variants]
        if len(parts) > 1:
            leg["opponent_name"] = _external_subject(parts[1], sport, issues, player=sport == "TENNIS")[0]
    if is_player and sport != "TENNIS" and contextual:
        leg["team"] = _external_subject(contextual[0], sport, issues)[0]
        if len(contextual) > 1:
            leg["opponent_name"] = _external_subject(contextual[1], sport, issues)[0]
    if sport == "SOCCER" and "draw no bet" in normalized(leg["label"]):
        leg["tie_rule"] = "push"
    if len(issues) > previous_issues:
        leg["manual"] = True
    if market not in EXTERNAL_MARKETS.get(sport, ()):
        leg["manual"] = True
        issues.append("This market needs manual result verification.")
    elif not leg.get("event_date") and not leg.get("event_id"):
        leg["manual"] = True
        issues.append("Add an event date or ESPN event ID to track this selection automatically.")
    elif not external_tracking_supported(leg):
        issues.append("Add the event, team, or player needed to match a verified result.")
    return leg, choices, [], issues


def _parse_condition(line, sport, day, today, resolver, *, preferred=None):
    label = line
    content, explicit, league, tag_issue = sport_tag(line)
    identity = EVENT_REFERENCE.search(content)
    content, contextual = _context_team(EVENT_REFERENCE.sub(" ", content))
    fields, subject, comparison, issues = _condition_fields(content)
    sport, ambiguous = _sport_for(subject, contextual, fields["market"], resolver,
                                  explicit=explicit, fallback=preferred or sport)
    leg = fields | {"sport": sport, "label": label}
    if issues and fields["market"] != "custom":
        leg["manual"] = True
    if day:
        leg["event_date"] = str(day)
    if league:
        leg["league"] = league
    if identity:
        leg["event_id"] = identity.group(1)
    if tag_issue:
        issues.append(tag_issue)
    if ambiguous:
        issues.append("Choose the sport for this selection. Matches " + ", ".join(ambiguous) + ".")
    if sport in EXTERNAL_MARKETS:
        return _external_leg(leg, subject, contextual, issues, comparison=comparison)
    if sport != "NBA":
        if subject:
            leg["team"] = subject
        return leg | {"manual": True}, [], [], issues or ["Manual verification required for this sport."]
    market = fields["market"]
    teams = _side_parts(subject)
    if comparison and market in {"custom", "pts"} and len(teams) == 2 and all(resolver.subjects(part, "team") for part in teams):
        market = "game_total"
        leg["market"] = market
    kind = MARKET_DEFINITIONS[market].subject
    if kind == "manual":
        return leg | {"manual": True}, [], [], issues + ["Choose a recognized market or retain a custom selection."]
    if kind == "game":
        groups = [resolver.subjects(part, "team") for part in teams]
        choices = list(chain.from_iterable(groups))
        games = resolver.schedule(choices, day, today=today)
        if len(groups) == 2 and all(groups):
            games = [game for game in games if len({row["team"] for row in game["subjects"]}) == 2]
    else:
        choices = resolver.subjects(subject, kind)
        leg["player_name" if kind == "player" else "team"] = subject
        games = resolver.schedule(choices, day, today=today)
    if kind != "game":
        if len(choices) == 1:
            leg.update({k: v for k, v in choices[0].items() if k in {"player_id", "player_name", "team", "team_id"}})
        else:
            issues.append(f"Confirm the {kind}." if choices else f"The {kind} name needs review.")
    if len(games) == 1 and (kind == "game" or len(choices) == 1):
        game = games[0]
        leg.update({key: game[key] for key in ("game_id", "tipoff_at", "event_date")})
        if leg.get("team_id") in {game["home_team_id"], game["away_team_id"]}:
            leg["opponent_team_id"] = (game["away_team_id"] if leg["team_id"] == game["home_team_id"] else game["home_team_id"])
        elif kind == "player":
            # Historical team came from the selected box; avoid incorrect team metadata.
            leg.pop("team_id", None)
    else:
        issues.append("Choose the matching game." if games else "No unambiguous game was found in the cached schedule.")
    return leg, choices, games, issues


def _platform_names(profiles):
    names = defaultdict(list)
    alternatives = set()
    spellings = {"fanduel": "fan duel", "draftkings": "draft kings", "bet365": "bet 365", "betmgm": "bet mgm",
                 "prizepicks": "prize picks"}
    for profile in profiles:
        for name in {profile["id"], profile["name"], spellings.get(profile["id"], "")}:
            key = normalized(name)
            if key and profile not in names[key]:
                names[key].append(profile)
                alternatives.add(r"[\s-]+".join(map(re.escape, key.split())))
    if not alternatives:
        return None, names
    alternatives = "|".join(sorted(alternatives, key=len, reverse=True))
    return re.compile(rf"(?:^\s*(?:platform\s*[:=]\s*)?|\b(?:on|at)\s+)(?P<name>{alternatives})(?!\w)", re.I), names


def _has_condition(text):
    return bool(COMPARISON.search(text) or INCLUSIVE.search(text) or HANDICAP.search(text)
                or re.search(r"\b(?:ml|moneyline|money line|to win|match winner|beats|to beat|draw|draw no bet|"
                             r"both teams to score|anytime touchdown|anytime td|double[ -]double|triple[ -]double|overtime)\b",
                             text, re.I))


def _odds_value(price, kind=None):
    kind = kind.casefold() if kind else ("american" if price.startswith(("+", "-")) else "decimal")
    if kind == "american" and not price.startswith(("+", "-")):
        price = "+" + price
    elif kind == "decimal":
        price = price.removeprefix("+")
    return kind, price


def _extract_receipt(line, fields):
    def payout(match):
        label = normalized(match["label"])
        amount = match["amount"].replace(",", "")
        if label.startswith(("actual", "settled", "paid", "amount returned")):
            section = "actual_return"
        elif label == "to win" or "profit" in label:
            section = "potential_profit"
        else:
            section = "potential_total"
        fields[section].append(amount)
        fields["recognized_payout"].append({"label": match["label"], "amount": amount})
        return " "

    def stake(match):
        dollars = match["dollars"] or match["explicit"]
        fields["stake"].append(("dollars", dollars.replace(",", "")) if dollars else ("units", match["units"]))
        return " "

    def odds(match):
        fields["price"].append(_odds_value(match["price"] or match["parenthetic"], match["format"]))
        return " "

    def multiplier(match):
        fields["price"].append(("multiplier", match["factor"] or match["tagged"]))
        return " "

    line = MULTIPLIER.sub(multiplier, PAYOUT.sub(payout, line))
    line = STAKE.sub(stake, ODDS.sub(odds, line)).strip(" \t:–—·")
    if AMERICAN.fullmatch(line):
        fields["price"].append(_odds_value(line))
        return ""
    trailing = TRAILING_AMERICAN.search(line)
    if trailing and _has_condition(line[:trailing.start()]):
        fields["price"].append(_odds_value(trailing[1]))
        return line[:trailing.start()].strip()
    return line


def _one_value(values, warnings, message, *, tagged=False):
    if not values:
        return None
    unique = ({(kind, decimal_value(value)) for kind, value in values} if tagged else
              {decimal_value(value) for value in values})
    if len(unique) != 1:
        warnings.append(message)
        return None
    return values[0]


def parse_text(text, resolver, *, now, platform_profiles=None, sport="NBA", event_date=None):
    if len(text) > 12000:
        raise ValueError("Paste a wager slip of up to 12,000 characters.")
    text = text.translate(str.maketrans({"−": "-", "≥": ">=", "≤": "<"}))
    today = timestamp(now).tz_convert(resolver.zone).date()
    default_date = date.fromisoformat(str(event_date)) if event_date else None
    profiles = platform_profiles or [{"id": key, "name": row[0], "kind": row[1]} for key, row in PLATFORMS.items()]
    platform_pattern, platforms = _platform_names(profiles)
    selected_platforms = {}
    receipt = defaultdict(list)
    initial_sport = (sport or "NBA").upper()
    preferred, league_context = None, None
    result = {"platform": None, "stake": None, "stake_units": None, "odds": None, "multiplier": None,
              "price_format": None, "potential_total": None, "potential_profit": None, "actual_return": None,
              "sport": initial_sport, "sports": [], "event_date": str(default_date) if default_date else None,
              "warnings": [], "entries": []}
    warnings = result["warnings"]
    explicit_dates = set()

    def platform(match):
        selected_platforms.update((row["id"], row) for row in platforms[normalized(match["name"])])
        return " "

    for part in PARTS.split(text)[:45]:
        line = re.sub(r"^[-*]\s+|^\d+\.\s+", "", part.strip())
        if platform_pattern:
            line = platform_pattern.sub(platform, line)
        line = _extract_receipt(line, receipt)
        if platform_pattern:
            line = platform_pattern.sub(platform, line).strip(" \t:–—·")
        token = normalized(line)
        if token in TERMINAL_STATUS:
            result["recognized_status"] = token
        if not token or token in DECORATION or token in TERMINAL_STATUS:
            continue
        untagged, tagged_sport, tagged_league, issue = sport_tag(line)
        if tagged_sport and not normalized(untagged) and not issue:
            preferred, league_context = tagged_sport, tagged_league
            continue
        parts = SELECTION_JOIN.split(line)
        if not all(_has_condition(part) for part in parts):
            parts = [line]
        for selection in parts:
            date_match, date_issue = _dates(selection, today)
            if date_issue:
                warnings.append(date_issue)
            if date_match and not normalized(DATE.sub("", selection)):
                default_date = date_match
                result["event_date"] = str(date_match)
                continue
            if date_match:
                explicit_dates.add(date_match)
            leg, subjects, games, issues = _parse_condition(
                selection, initial_sport, date_match if date_issue else date_match or default_date, today, resolver,
                preferred=preferred)
            if league_context and leg["sport"] == preferred and not leg.get("league"):
                leg["league"] = league_context
            if date_issue:
                leg["manual"] = True
                for key in ("game_id", "event_date", "tipoff_at"):
                    leg.pop(key, None)
                games = []
                issues.append(date_issue)
            result["entries"].append({"leg": leg, "subjects": subjects, "games": games, "issues": issues})
    if selected_platforms:
        if len(selected_platforms) == 1:
            result["platform"] = next(iter(selected_platforms))
        else:
            warnings.append("Multiple platforms were mentioned. Confirm the platform.")
    if stake := _one_value(receipt["stake"], warnings, "Multiple stakes were mentioned. Confirm the wagered amount.", tagged=True):
        kind, amount = stake
        result["stake" if kind == "dollars" else "stake_units"] = amount
    if price := _one_value(receipt["price"], warnings, "Multiple prices were mentioned. Confirm the recorded price.", tagged=True):
        kind, amount = price
        result["price_format"] = kind
        result["multiplier" if kind == "multiplier" else "odds"] = amount
    for section, description in (("potential_total", "potential returns"), ("potential_profit", "potential profits"),
                                 ("actual_return", "actual returns")):
        result[section] = _one_value(receipt[section], warnings, f"Multiple {description} were mentioned. Confirm the amount.")
    if receipt["recognized_payout"]:
        result["recognized_payout"] = receipt["recognized_payout"][-1]
    if not result["event_date"] and len(explicit_dates) == 1:
        result["event_date"] = str(next(iter(explicit_dates)))
    sports = list(dict.fromkeys(entry["leg"]["sport"] for entry in result["entries"]))
    result["sports"] = sports
    if sports:
        result["sport"] = sports[0] if len(sports) == 1 else "MIXED"
    profile = selected_platforms.get(result["platform"])
    result["kind"] = ("pickem" if profile and profile["kind"] == "pickem" else
                      "parlay" if len(result["entries"]) > 1 else "single")
    if not result["entries"]:
        warnings.append("Enter at least one selection.")
    return result


def local_hint(entry, *, client=None, model="qwen3:8b"):
    """Ask an explicitly invoked local model to rank existing choices or abstain."""
    from src.phase5.llm import OllamaClient, OllamaError

    choices = []
    for game in entry.get("games", ())[:8]:
        for subject in (game.get("subjects") or [{}])[:5]:
            name = subject.get("player_name") or subject.get("name") or subject.get("team") or "Game"
            choices.append(f'{name} · {game["away"]} at {game["home"]} · {game["event_date"]}')
    choices = list(dict.fromkeys(choices))[:16]
    if len(choices) < 2:
        return None
    choices.append("unclear")
    schema = {"type": "object", "additionalProperties": False, "required": ["choice"],
              "properties": {"choice": {"type": "string", "enum": choices}}}
    messages = [{"role": "system", "content": "Select an exact existing schedule choice only when the wording "
                 "identifies one result clearly. Otherwise answer unclear. Do not invent data."},
                {"role": "user", "content": json.dumps({"condition": entry["leg"]["label"][:220], "choices": choices})}]
    local = client or OllamaClient(timeout=14, keep_alive="1m")
    try:
        output, _ = local.chat(model, messages, schema, max_tokens=90, num_ctx=2048)
    except (OSError, OllamaError):
        return None
    finally:
        if client is None:
            local.close()
    value = output.get("choice") if isinstance(output, dict) and set(output) == {"choice"} else None
    return value if value in choices and value != "unclear" else None
