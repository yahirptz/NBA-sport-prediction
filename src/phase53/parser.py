"""Deterministic local wager entry with explicit ambiguity and editable suggestions."""
from collections import defaultdict
from datetime import date, timedelta
from difflib import SequenceMatcher
from itertools import chain
import json
import re
from unicodedata import normalize

from src.phase1.pipeline import rows
from src.phase1.storage import latest, timestamp
from src.phase53.markets import MARKET_DEFINITIONS, NBA_TEAMS
from src.phase53.store import PLATFORMS, decimal_value


SPORTS = ("NBA", "NFL", "NHL", "MLB", "Soccer", "Tennis", "NCAAB", "Other")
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
    "regulation": r"regulation(?:\s+only)?",
    "overtime": r"overtime\s+only|ot\s+only",
    "full_game": r"full\s+game",
}
PERIOD_PATTERNS = {key: re.compile(rf"\b(?:{pattern})\b", re.I) for key, pattern in _PERIOD.items()}
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
COMPARISON = re.compile(rf"(?<!\w)(at least|at most|more than|less than|over|under|higher|lower|>=|<=|>|<|=|o\s*(?={NUMBER})|u\s*(?={NUMBER}))\s*([+-]?{NUMBER})", re.I)
INCLUSIVE = re.compile(rf"(?<![\d.])({NUMBER})\s*\+(?!\w)")
HANDICAP = re.compile(rf"(?<!\w)[+-]{NUMBER}\b")
DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|today|tomorrow|yesterday)\b", re.I)
MULTIPLIER = re.compile(rf"(?<![\d.])({NUMBER})\s*[x×]\b", re.I)
STAKE = re.compile(rf"(?<!\w)\$\s*({NUMBER})|\b({NUMBER})\s*(?:u|units?)\b", re.I)
ODDS = re.compile(rf"(?:\bodds\s*[:=]?\s*|@\s*)([+-]?{NUMBER})|\(([+-][1-9]\d{{2,}})\)", re.I)
PAYOUT = re.compile(rf"(actual return|paid|settled payout|potential payout|to win|payout)\s*[:=]?\s*\$({NUMBER})", re.I)
MARKET_PATTERNS = sorted(
    ((alias, key, re.compile(rf"\b{re.escape(alias).replace(r'\ ', r'\s+')}\b", re.I))
     for key, market in MARKET_DEFINITIONS.items() for alias in market.aliases), key=lambda row: -len(row[0]))


def normalized(value):
    text = normalize("NFKD", str(value)).encode("ascii", "ignore").decode().casefold()
    return " ".join(re.findall(r"[a-z0-9]+", text))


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


def _parse_condition(line, sport, day, today, resolver):
    label = line
    detected = [key for key, pattern in PERIOD_PATTERNS.items() if pattern.search(line)]
    issues = []
    if len(detected) > 1:
        issues.append("Choose the intended period.")
    period = next(iter(detected), "full_game")
    for pattern in PERIOD_PATTERNS.values():
        line = pattern.sub(" ", line)
    line = DATE.sub(" ", ODDS.sub(" ", line)).strip()
    candidates = [(match.start(), len(alias), alias, market, match) for alias, market, pattern in MARKET_PATTERNS
                  if (match := pattern.search(line))]
    found = max(candidates, key=lambda item: (item[1], item[0]), default=None)
    market = found[3] if found else "custom"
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
    elif market == "overtime" and re.search(r"\b(?:no|not)\b", line, re.I):
        operator, threshold = "=", "0"
    elif market in {"double_double", "triple_double", "overtime"}:
        pass
    else:
        issues.append("Confirm the operator and line.")
    definition = MARKET_DEFINITIONS[market]
    raw = line[:subject_end].strip(" -:·")
    if definition.subject == "game" and not raw:
        raw = line.split(":")[0] if ":" in line else ""
    leg = {"sport": sport, "market": market, "period": period, "operator": operator,
           "threshold": format(decimal_value(threshold), "f"), "label": label}
    if sport != "NBA":
        return leg | {"manual": True}, [], [], issues + ["Manual verification required for this sport."]
    kind = definition.subject
    if kind == "manual":
        return leg | {"manual": True}, [], [], issues + ["Choose a recognized market or retain a custom selection."]
    if kind == "game":
        raw_teams = re.split(r"\s*(?:@|\bvs\.?\b|\bat\b)\s*", raw, flags=re.I)
        groups = [resolver.subjects(part, "team") for part in raw_teams if part.strip()]
        choices = list(chain.from_iterable(groups))
        games = resolver.schedule(choices, day, today=today)
        if len(groups) == 2 and all(groups):
            games = [game for game in games if len({row["team"] for row in game["subjects"]}) == 2]
    else:
        choices = resolver.subjects(raw, kind)
        leg["player_name" if kind == "player" else "team"] = raw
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


def parse_text(text, resolver, *, now, platform_profiles=None, sport="NBA", event_date=None):
    if len(text) > 12000:
        raise ValueError("Paste a wager slip of up to 12,000 characters.")
    today = timestamp(now).tz_convert(resolver.zone).date()
    default_date = date.fromisoformat(str(event_date)) if event_date else None
    profiles = platform_profiles or [{"id": key, "name": row[0], "kind": row[1]} for key, row in PLATFORMS.items()]
    platforms = {normalized(row["name"]): row for row in profiles}
    platforms.update({normalized(row["id"]): row for row in profiles})
    result = {"platform": None, "stake": None, "stake_units": None, "odds": None, "multiplier": None,
              "sport": sport.upper(), "event_date": str(default_date) if default_date else None, "warnings": [], "entries": []}
    names = sorted(platforms, key=len, reverse=True)
    profile = None
    lines = [re.sub(r"^[-•*]\s+|^\d+\.\s+", "", line.strip()) for line in text.splitlines() if line.strip()]
    for line in lines[:45]:
        token = normalized(line)
        if token.upper() in SPORTS or token.upper() in {name.upper() for name in SPORTS}:
            result["sport"] = token.upper()
            continue
        date_match, date_issue = _dates(line, today)
        if date_issue:
            result["warnings"].append(date_issue)
        if date_match and not DATE.sub("", line).strip():
            default_date = date_match
            result["event_date"] = str(date_match)
            continue
        if match := PAYOUT.search(line):
            result["recognized_payout"] = {"label": match.group(1), "amount": match.group(2)}
            if not PAYOUT.sub("", line).strip():
                continue
        if re.fullmatch(r"(won|lost|push|void|cashed out|settled|pending)", token):
            result["recognized_status"] = token
            continue
        if token in {"entry", "stake", "selection", "selections", "pick em", "bet slip", "parlay", "sportsbook"}:
            continue
        if name := next((name for name in names if token == name or token.startswith(name + " ")), None):
            detected = platforms[name]
            if profile and profile["id"] != detected["id"]:
                result["warnings"].append("Multiple platforms were mentioned. Confirm the platform.")
                result["platform"] = None
            elif not profile:
                profile = detected
                result["platform"] = profile["id"]
            if stake := STAKE.search(line):
                result["stake"], result["stake_units"] = stake.groups()
            if multiplier := MULTIPLIER.search(line):
                result["multiplier"] = multiplier.group(1)
            if odds := ODDS.search(line):
                result["odds"] = next(value for value in odds.groups() if value)
            continue
        if multiplier := MULTIPLIER.search(line):
            result["multiplier"] = multiplier.group(1)
            if normalized(MULTIPLIER.sub("", line)) in {"", "payout", "multiplier", "power play", "flex", "flex play"}:
                continue
        if stake := STAKE.search(line):
            tail = normalized(STAKE.sub("", line))
            if tail in {"", "stake", "entry", "wager", "bet", "entry fee", "amount"}:
                result["stake"], result["stake_units"] = stake.groups()
                continue
        if odds := ODDS.search(line):
            result["odds"] = next(value for value in odds.groups() if value)
            if not ODDS.sub("", line).strip():
                continue
        if re.fullmatch(r"(?:[+-][1-9]\d{2,})", line):
            result["odds"] = line
            continue
        leg, subjects, games, issues = _parse_condition(line, result["sport"], date_match or default_date, today, resolver)
        result["entries"].append({"leg": leg, "subjects": subjects, "games": games, "issues": issues})
    result["kind"] = ("pickem" if profile and profile["kind"] == "pickem" else
                      "parlay" if len(result["entries"]) > 1 else "single")
    if not result["entries"]:
        result["warnings"].append("Enter at least one selection.")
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
