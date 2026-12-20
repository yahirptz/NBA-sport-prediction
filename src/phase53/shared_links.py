"""Import review drafts from allowlisted, anonymously public share pages."""

from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit

import requests

from src.phase1.storage import JobBusy, atomic_bytes, job_lock, timestamp, utc_now
from src.phase53.markets import MARKET_DEFINITIONS, NBA_TEAMS, PERIODS
from src.phase53.parser import PERIOD_PATTERNS
from src.phase53.sports_identity import LEAGUES, LEAGUE_CODES, SPORT_CODES, external_names, normalized
from src.phase53.store import decimal_value


MAX_PAGE = 2_000_000
MAX_LEGS = 30
MAX_AGE = timedelta(hours=24)
FAILURE_AGE = timedelta(minutes=30)
SCRIPTS = re.compile(r"<script\b[^>]*>(.*?)</script\s*>", re.IGNORECASE | re.DOTALL)
NEXT_CHUNK = re.compile(r"^self\.__next_f\.push\((.*)\)\s*;?$", re.DOTALL)
PM_SHARE = re.compile(r"/combos/([A-Za-z0-9]{20})/?")
DK_POST = re.compile(r"/social/post/([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})/?", re.I)
FD_CODE = re.compile(r"[A-Za-z0-9]{4,32}")
MATCHUP = re.compile(r"\s+(?:vs?\.?|at|@)\s+", re.I)
MATCH_DAY = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
LAST_DATE = re.compile(r"(?:^|[^0-9])(\d{4}-\d{2}-\d{2})(?![0-9])")
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
SPREAD = re.compile(rf"\s+([+-]{NUMBER})(?![\d.])")
TOTAL = re.compile(rf"\b(over|under|higher|lower|at least|at most)\s*({NUMBER})(?![\d.])", re.I)
INCLUSIVE = re.compile(rf"(?<![\d.])({NUMBER})\s*\+(?!\w)")
NBA_CODES = frozenset({"pho", "brk", "nor", "no", "sa", "san", "ny"})


def shared_link_identity(link):
    """Recognize public share paths and remove unrelated URL parameters."""
    if not isinstance(link, str) or len(link) > 2048 or any(ord(char) < 32 for char in link):
        raise ValueError("Enter a supported HTTPS shared slip link.")
    try:
        parsed = urlsplit(link.strip())
        if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port is not None:
            raise ValueError
    except ValueError:
        raise ValueError("Enter a supported HTTPS shared slip link.") from None
    if parsed.netloc.casefold() in {"polymarket.us", "www.polymarket.us"} and (share := PM_SHARE.fullmatch(parsed.path)):
        platform, key = "polymarket", share[1]
        url = f"https://polymarket.us/combos/{key}"
    elif parsed.netloc.casefold() == "sportsbook.draftkings.com" and (post := DK_POST.fullmatch(parsed.path)):
        platform, key = "draftkings", post[1].lower()
        url = f"https://sportsbook.draftkings.com/social/post/{key}"
    elif (parsed.netloc.casefold() == "account.sportsbook.fanduel.com" and
          parsed.path.casefold().rstrip("/") == "/sportsbook/addtobetslip"):
        codes = parse_qs(parsed.query, max_num_fields=25).get("shareCode", [])
        if len(codes) != 1 or not FD_CODE.fullmatch(codes[0]):
            raise ValueError("Enter a valid FanDuel share link.")
        platform, key = "fanduel", codes[0]
        url = f"https://account.sportsbook.fanduel.com/sportsbook/addToBetslip?shareCode={key}"
    else:
        raise ValueError("Paste a Polymarket US combo or a supported public sportsbook share link.")
    return {"platform": platform, "source_key": f"{platform}:{key}", "source_url": url}


def _fetch(url, headers):
    with requests.Session() as browser:
        browser.trust_env = False
        with browser.get(url, headers=headers, timeout=(4, 8), stream=True, allow_redirects=False) as response:
            body = b""
            if response.status_code == 200:
                if response.headers.get("Content-Type", "").split(";", 1)[0].lower() != "text/html":
                    raise ValueError("The share did not provide a readable public HTML page.")
                buffer = bytearray()
                for chunk in response.iter_content(chunk_size=32768):
                    buffer.extend(chunk)
                    if len(buffer) > MAX_PAGE:
                        raise ValueError("This shared page exceeds the import size limit.")
                body = bytes(buffer)
            validators = {key: response.headers[key] for key in ("ETag", "Last-Modified") if key in response.headers}
            return response.status_code, validators, body


def _text(value, limit=220):
    if not isinstance(value, str) or value.startswith("$undefined"):
        return ""
    return " ".join(value.split())[:limit]


def _key(value):
    if type(value) is int:
        value = str(value)
    return _text(value, 180)


def _date(value):
    try:
        return date.fromisoformat(value).isoformat()
    except (ValueError, TypeError):
        return None


def _tipoff(value):
    if isinstance(value, str):
        try:
            return timestamp(value).isoformat()
        except (ValueError, TypeError, OverflowError):
            pass
    return None


def _sport(group):
    for field in ("category", "scorebugSport", "sport", "sportSlug", "league"):
        value = normalized(group.get(field) or "")
        if match := LEAGUE_CODES.get(value):
            return match
        if match := SPORT_CODES.get(value):
            return match, None
    return "OTHER", None


def _team(name, sport):
    name = _text(name)
    if not name:
        return ""
    words = name.split()
    nick = " ".join(words[1:]) if words[0].isupper() and len(words[0]) <= 4 and len(words) >= 2 else name
    if sport == "NBA":
        code = words[0].upper()
        if name.isupper() and (code in NBA_TEAMS or code.casefold() in NBA_CODES):
            code = {"PHO": "PHX", "BRK": "BKN", "NOR": "NOP", "NO": "NOP", "SA": "SAS", "SAN": "SAS", "NY": "NYK"}.get(code, code)
            return NBA_TEAMS[code]
        found = [team for team in NBA_TEAMS.values()
                 if normalized(name) == normalized(team) or normalized(nick) in {normalized(team.split()[-1]),
                                                                                 "trail blazers" if team.endswith("Trail Blazers") else ""}]
        return found[0] if len(found) == 1 else name
    if sport in {"NFL", "NCAAF", "SOCCER"}:
        candidates = external_names(name, sport) or external_names(nick, sport)
        if len(candidates) == 1:
            return next(iter(candidates))
    return name


def _opponent(name, matchup):
    token = normalized(name)
    if len(matchup) != 2:
        return ""
    for index, side in enumerate(matchup):
        if token == normalized(side):
            return matchup[1 - index]
    return ""


def _prop_market(label):
    token = normalized(label)
    suffixes = [(len(alias), key) for key, market in MARKET_DEFINITIONS.items() if market.subject == "player"
                for alias in market.aliases if re.search(rf"(?:^| ){re.escape(normalized(alias))}(?: |$)", token)]
    return max(suffixes, default=(0, None))[1]


def _condition(leg, sport, matchup):
    title = _text(leg.get("title") or leg.get("selectionTitle"))
    name = _text(leg.get("selectionTitle"))
    description = _text(leg.get("description"))
    media = leg["media"] if isinstance(leg.get("media"), dict) else {}
    participant = _text(media.get("name") or leg.get("participant"))
    kind = _text(media.get("kind")).casefold()
    condition = f"{title} {description}".strip()
    if sport == "SOCCER" and normalized(name or title) == "draw" and matchup:
        return f"{' vs '.join(matchup)} draw", "draw", "=", "0", "", "event", ""
    if re.search(r"\b(to win|money ?line|match winner)\b", condition, re.I):
        team = _team(participant or re.sub(r"\s+(?:to win|money ?line|match winner)$", "", name or title, flags=re.I), sport)
        opponent = _opponent(team, matchup)
        subject = f"{team} vs {opponent}" if opponent and sport != "NBA" else team
        if team:
            return f"{subject} moneyline", "moneyline", ">", "0", team, "player" if sport == "TENNIS" else "team", opponent
    if "spread" in condition.lower() and (spread := SPREAD.search(name or title)):
        team = _team(participant or (name or title)[:spread.start()], sport)
        opponent = _opponent(team, matchup)
        suffix = f" vs {opponent}" if opponent and sport != "NBA" else ""
        if team:
            return f"{team} {spread[1]} spread{suffix}", "spread", ">", spread[1], team, "team", opponent
    total = TOTAL.search(name or title) or TOTAL.search(title)
    if total and matchup and re.search(r"\b(full (?:game|match) totals?|game total)\b", condition, re.I):
        direction, line = total[1].lower(), total[2]
        operator = ">" if direction in {"over", "higher"} else "<"
        teams = " vs ".join(matchup)
        return f"{teams} {operator} {line} game total", "game_total", operator, line, "", "event", ""
    if (market := _prop_market(f"{description} {title}")) and (total or (inclusive := INCLUSIVE.search(name or title))):
        comparison = TOTAL.search(title) if total else INCLUSIVE.search(title)
        player = _text(leg.get("playerName")) or (participant if kind in {"player", "participant", "athlete"} else "")
        if not player:
            player = title[:comparison.start()].strip() if comparison else (name or title)[:(total or inclusive).start()].strip()
            for alias in MARKET_DEFINITIONS[market].aliases:
                player = re.sub(rf"\s+{re.escape(alias)}$", "", player, flags=re.I)
        if player:
            operator = ({"over": ">", "higher": ">", "under": "<", "lower": "<", "at least": ">=", "at most": "<="}[total[1].lower()]
                        if total else ">=")
            line = total[2] if total else inclusive[1]
            market_label = MARKET_DEFINITIONS[market].aliases[0]
            return f"{player} {operator} {line} {market_label}", market, operator, line, player, "player", ""
    return title, "custom", None, None, participant, None, ""


def _selection(group, leg):
    event_title = _text(group.get("title") or group.get("eventName"))
    sport, league = _sport(group)
    matchup = [_team(team, sport) for team in MATCHUP.split(event_title) if team]
    line_text, market, operator, line, participant, role, opponent = _condition(leg, sport, matchup)
    if not line_text:
        return None
    slug = _key(group.get("eventSlug"))
    stated_date = _date(group.get("eventDate"))
    if not stated_date and (found := LAST_DATE.search(slug)):
        stated_date = _date(found[1])
    description = f'{_text(leg.get("title"))} {_text(leg.get("description"))}'
    markers = [part for part, pattern in PERIOD_PATTERNS.items() if pattern.search(description)]
    period = next(iter(markers), "full_game")
    if market != "custom" and len(markers) > 1:
        line_text, market = _text(leg.get("title")) or line_text, "custom"
    elif market != "custom" and period != "full_game":
        suffix = "overtime only" if period == "overtime" else PERIODS[period].lower()
        line_text = f"{line_text} {suffix}"
    return {"sport": sport, "league": league, "title": _text(leg.get("title")) or line_text,
            "event_title": event_title, "event_date": stated_date,
            "tipoff_at": _tipoff(group.get("startTime") or group.get("eventStartTime")),
            "source_selection_id": _key(leg.get("id")), "source_event_id": _key(group.get("eventId")),
            "source_market": _key(leg.get("marketSlug")), "condition": line_text,
            "participant": participant or None, "participant_kind": role, "opponent": opponent or None,
            "team_names": matchup if len(matchup) == 2 and sport != "TENNIS" else [],
            "market_hint": market, "period": period, "line": line, "operator": operator}


def _flight_objects(html):
    chunks = []
    for script in SCRIPTS.finditer(html):
        if match := NEXT_CHUNK.fullmatch(script[1].strip()):
            try:
                record = json.loads(match[1])
            except ValueError:
                continue
            if isinstance(record, list) and len(record) == 2 and record[0] == 1 and isinstance(record[1], str):
                chunks.append(record[1])
    for line in "".join(chunks).splitlines():
        _, _, value = line.partition(":")
        if '"groups"' not in value or '"selections"' not in value:
            continue
        try:
            record = json.loads(value)
        except ValueError:
            continue
        props = record[3] if isinstance(record, list) and len(record) > 3 else record
        if isinstance(props, dict):
            yield props


def _polymarket(html):
    for props in _flight_objects(html):
        seed = props.get("seed")
        if props.get("comboSlug") and isinstance(seed, dict) and isinstance(seed.get("groups"), list):
            return props, seed["groups"]
    return {}, []


def _draftkings(html):
    if "private post on draftkings" in html.casefold():
        raise ValueError("DraftKings marks this shared post as private. Use screenshots or type the selections.")
    _, found, data = html.partition("window.__INITIAL_STATE__ = ")
    if not found:
        return {}, []
    state, _ = json.JSONDecoder().raw_decode(data)
    ticket = state.get("betslipData") if isinstance(state, dict) else None
    if not isinstance(ticket, dict) or not isinstance(ticket.get("selections"), list):
        return {}, []
    groups = []
    for selection in ticket["selections"][:MAX_LEGS + 1]:
        if not isinstance(selection, dict) or not _text(selection.get("selectionName") or selection.get("title")):
            continue
        groups.append({
            "title": selection.get("eventName"), "eventStartTime": selection.get("eventStartTime"),
            "sport": selection.get("sport"), "league": selection.get("league"), "eventId": selection.get("eventId"),
            "selections": [{"id": selection.get("selectionId"), "selectionTitle": selection.get("selectionName"),
                            "title": selection.get("title") or selection.get("selectionName"),
                            "description": selection.get("marketName"), "participant": selection.get("participant")}],
        })
    return ticket, groups


def _displayed(value):
    try:
        multiplier = decimal_value(value)
    except ValueError:
        return None
    return format(multiplier, "f") if multiplier > 0 else None


def _parse(platform, html):
    props, groups = (_polymarket(html) if platform == "polymarket" else _draftkings(html))
    expected = props.get("legCount")
    expected = expected if type(expected) is int and expected > 0 else None
    rows, seen = [], set()
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("selections"), list):
            continue
        for leg in group["selections"]:
            if not isinstance(leg, dict) or not (row := _selection(group, leg)):
                continue
            key = row["source_selection_id"] or (row["source_event_id"], row["condition"], row["sport"])
            if key in seen:
                continue
            rows.append(row)
            seen.add(key)
            if len(rows) > MAX_LEGS:
                raise ValueError(f"This share exceeds the {MAX_LEGS}-selection tracker limit.")
    if not rows:
        raise ValueError("No selections are visible on this public share. Use screenshots or type the selections.")
    if expected and expected > MAX_LEGS:
        raise ValueError(f"This share exceeds the {MAX_LEGS}-selection tracker limit.")
    warnings = []
    if expected is not None and expected != len(rows):
        warnings.append(f"The page lists {expected} selections and exposes {len(rows)}. Complete the slip before saving.")
    return {"selections": rows, "displayed_multiplier": _displayed(props.get("multiplier")),
            "expected_legs": expected, "warnings": warnings, "error": None}


def _read_cache(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _fresh(cached, now):
    if checked := cached.get("checked_at"):
        return now - timestamp(checked) < (FAILURE_AGE if cached["result"].get("error") else MAX_AGE)
    return False


def _failed(reason):
    return {"error": reason, "selections": [], "expected_legs": None, "displayed_multiplier": None, "warnings": []}


def _refresh(path, identity, now, transport, cached):
    headers = {"Accept": "text/html", "User-Agent": "CourtPredict/6.0 shared-slip preview"}
    previous = cached.get("validators") or {}
    for header, conditional in (("ETag", "If-None-Match"), ("Last-Modified", "If-Modified-Since")):
        if previous.get(header):
            headers[conditional] = previous[header]
    validators = {}
    try:
        status, validators, body = transport(identity["source_url"], headers)
        if status == 304 and cached.get("result") and not cached["result"].get("error"):
            result = cached["result"]
            validators = previous | validators
        elif status == 200 and isinstance(body, bytes) and len(body) <= MAX_PAGE:
            result = _parse(identity["platform"], body.decode("utf-8", errors="replace"))
        else:
            raise ValueError("This share is unavailable publicly. Use screenshots or type the selections.")
    except (requests.RequestException, OSError):
        result = _failed("The shared page could not be reached. Use screenshots or try again later.")
    except ValueError as error:
        # JSON decoder diagnostics can include provider implementation details.
        reason = ("No readable public ticket was found. Use screenshots or type the selections."
                  if isinstance(error, json.JSONDecodeError) else str(error))
        result = _failed(reason)
    validators = {key: value for key, value in validators.items() if key in {"ETag", "Last-Modified"}
                  and isinstance(value, str) and len(value) <= 500 and "\n" not in value and "\r" not in value}
    cached = {"checked_at": now.isoformat(), "validators": validators if not result.get("error") else {}, "result": result}
    atomic_bytes(path, json.dumps(cached, ensure_ascii=False, allow_nan=False).encode())
    return cached


def _localized(row, zone):
    day = (timestamp(row["tipoff_at"]).tz_convert(zone).date().isoformat() if row.get("tipoff_at") else row["event_date"])
    sport = LEAGUES[row["league"]][1] if row["league"] else row["sport"]
    condition = MATCH_DAY.sub("", row["condition"]).strip() if day else row["condition"]
    date_text = f" {day}" if day else ""
    return row | {"event_date": day, "text": f"{sport}: {condition}{date_text}"}


def import_shared_link(cache_root, link, *, now=None, transport=None, zone="America/Chicago"):
    """Return a cached review draft without authentication, writes to the provider, or wager creation."""
    identity = shared_link_identity(link)
    if identity["platform"] == "fanduel":
        return identity | _failed("This FanDuel link opens an app slip. Use screenshots or type the selections.") | {
            "text": "", "cached": False, "request_count": 0}
    now = timestamp(now or utc_now())
    key = sha256(identity["source_key"].encode()).hexdigest()
    directory = Path(cache_root)
    path = directory / f"{key}.json"
    cached = _read_cache(path)
    count = 0
    if not _fresh(cached, now):
        try:
            with job_lock(directory / key):
                cached = _read_cache(path)
                if not _fresh(cached, now):
                    cached = _refresh(path, identity, now, transport or _fetch, cached)
                    count = 1
        except JobBusy:
            if not cached:
                return identity | _failed("The link is already being checked. Try again shortly.") | {
                    "text": "", "cached": False, "request_count": 0}
    result = cached["result"]
    rows = [_localized(row, zone) for row in result["selections"]]
    return identity | result | {"selections": rows, "text": "\n".join(row["text"] for row in rows),
                                "cached": not count, "checked_at": cached["checked_at"], "request_count": count}
