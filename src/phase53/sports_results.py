"""Bounded, point-in-time results from ESPN's public score and summary feeds."""
from datetime import date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import re
from unicodedata import normalize
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import requests

from src.phase1.storage import JobBusy, atomic_bytes, job_lock, timestamp
from src.phase53.markets import EXTERNAL_MARKETS, OPERATORS
from src.phase53.sports_identity import external_names


FEEDS = {"NFL": ("football", "nfl"), "NCAAF": ("football", "college-football")}
FOOTBALL_FIELDS = {
    "passing_yards": "passingYards", "rushing_yards": "rushingYards", "receiving_yards": "receivingYards",
    "receptions": "receptions", "passing_touchdowns": "passingTouchdowns", "rushing_touchdowns": "rushingTouchdowns",
    "receiving_touchdowns": "receivingTouchdowns",
}
SOCCER_FIELDS = {"goals": ("totalGoals", "goals"), "shots_on_target": ("shotsOnTarget", "shotsOnGoal")}
TENNIS_FIELDS = {"aces": ("aces",), "double_faults": ("doubleFaults",)}
LOCAL = "America/Chicago"
ESPN_ZONE = "America/New_York"
BASE = "https://site.api.espn.com/apis/site/v2/sports"
MAX_BYTES = 6 * 1024 * 1024
MAX_REQUESTS = 4
MAX_CATALOG_ROWS = 400


def _text(value):
    return " ".join(re.findall(r"[a-z0-9]+", normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().casefold()))


def _instant(value):
    if not value:
        return None
    try:
        return timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        return None
    return result if result.is_finite() and abs(result) <= 100000000 else None


def _integer(value):
    result = _number(value)
    return int(result) if result is not None and result == result.to_integral_value() and result >= 0 else None


def _scalar(value):
    number = _number(value)
    return format(number, "f") if number is not None else None


def _doc(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digested(value):
    return sha256(_doc(value).encode()).hexdigest()


def _media(value):
    if isinstance(value, dict):
        value = value.get("href")
    if not isinstance(value, str):
        return None
    try:
        url = urlsplit(value)
    except ValueError:
        return None
    if url.scheme == "https" and url.netloc == "a.espncdn.com" and url.path.startswith(("/i/headshots/", "/i/teamlogos/")):
        return value.split("#", 1)[0]
    return None


def _person(row, *, athlete=False, person_id=None):
    uri = row.get("headshot") if athlete else row.get("logo") or next(iter(row.get("logos") or ()), None)
    if athlete and not uri:
        uri = row.get("flag")  # A country badge is still exact-player metadata.
    aliases = sorted({value.strip() for key in ("displayName", "fullName", "shortName", "shortDisplayName",
                                                 "name", "location", "abbreviation", "lastName")
                      if isinstance(value := row.get(key), str) and value.strip()})
    return {"id": str(row.get("id") or person_id or ""), "name": row.get("displayName") or row.get("name"),
            "aliases": aliases, "media_url": _media(uri)}


def _team(row, *, tennis):
    participant = _person(row.get("athlete") or {}, athlete=True, person_id=row.get("id")) if tennis else _person(row.get("team") or {})
    lines = row.get("linescores") or ()
    stats = {entry.get("name"): _scalar(entry.get("value", entry.get("displayValue"))) for entry in row.get("statistics") or ()
             if isinstance(entry, dict) and entry.get("name")}
    return {**participant, "side": row.get("homeAway"), "score": _integer(row.get("score")), "winner": row.get("winner"),
            "sets": [_integer(item.get("value")) for item in lines if isinstance(item, dict)] if tennis else [],
            "stats": stats}


def _outcome(meta):
    kind = meta.get("type") or {}
    name = str(kind.get("name") or "").upper()
    tags = " ".join(str(kind.get(key) or "").lower() for key in ("detail", "description", "shortDetail"))
    if any(word in name + " " + tags.upper() for word in ("CANCEL", "POSTPON", "ABANDON", "SUSPEND", "WALKOVER", "RETIR")):
        return "irregular", name
    if kind.get("state") == "post" and kind.get("completed") is True and (
        name.startswith(("STATUS_FINAL", "STATUS_FULL_TIME")) or name in {"STATUS_END_PEN", "STATUS_AFTER_PENALTIES"}
    ):
        return "final", name
    return "open", name


def _contest(event, match, sport):
    tennis = sport == "TENNIS"
    played = _instant(match.get("startDate") or match.get("date") or (None if tennis else event.get("date")))
    match_id = str(match.get("id") or "")
    entrants = match.get("competitors") or ()
    if (not played or not re.fullmatch(r"[0-9]{1,20}", match_id) or len(entrants) != 2
            or (tennis and any(row.get("type") != "athlete" for row in entrants))):
        return None
    teams = [_team(row, tennis=tennis) for row in entrants]
    if not all(row["id"] for row in teams) or teams[0]["id"] == teams[1]["id"]:
        return None
    metadata = match.get("status") or ({} if tennis else event.get("status")) or {}
    status, source_status = _outcome(metadata)
    if match.get("wasSuspended") and (status != "final" or tennis):
        status = "irregular"
    notes = " ".join(str(item.get("text", "")) for item in match.get("notes") or () if isinstance(item, dict))
    if tennis and re.search(r"\b(?:retired|retirement|walkover|w/o|withdrew|withdrawn|default)\b|\(ret\)", notes, re.I):
        status = "irregular"
    details = " ".join(str((metadata.get("type") or {}).get(field) or "") for field in ("detail", "shortDetail"))
    return {"id": match_id, "tipoff": played.isoformat(), "status": status, "source_status": source_status, "teams": teams,
            "players": [], "extra_time": bool(re.search(r"AET|ET$|PEN", source_status) or
                                             re.search(r"extra time|penalt(?:y shoot|ies)|\bAET\b|\bPKs?\b", details, re.I))}


def _box_rows(payload, sport):
    values = {}
    if sport in FEEDS:
        for team in (payload.get("boxscore") or {}).get("players") or ():
            team_id = str((team.get("team") or {}).get("id") or "")
            for group in team.get("statistics") or ():
                for item in group.get("athletes") or ():
                    name = item.get("athlete") or {}
                    person = _person(name, athlete=True)
                    if not person["id"] or not name.get("id"):
                        continue
                    row = values.setdefault(person["id"], {**person, "team_id": team_id, "stats": {}})
                    for key, stat in zip(group.get("keys") or (), item.get("stats") or ()):
                        if (value := _scalar(stat)) is not None:
                            # Won't silently accept conflicting occurrences of a statistic.
                            row["stats"][key] = value if key not in row["stats"] or row["stats"][key] == value else None
    elif sport == "SOCCER":
        for team in payload.get("rosters") or ():
            team_id = str((team.get("team") or {}).get("id") or "")
            for item in team.get("roster") or ():
                athlete = item.get("athlete") or {}
                person = _person(athlete, athlete=True)
                stats = {row.get("name"): _scalar(row.get("value")) for row in item.get("stats") or ()}
                if person["id"] and _integer(stats.get("appearances")) == 1:
                    values[person["id"]] = {**person, "team_id": team_id, "stats": stats}
    return list(values.values())


def _normal(payload, sport, kind):
    if not isinstance(payload, dict):
        raise ValueError("Invalid ESPN feed")
    records = []
    if kind == "summary":
        event = payload.get("header")
        if not isinstance(event, dict):
            raise ValueError("Missing ESPN game header")
        for comp in event.get("competitions") or ():
            if match := _contest(event, comp, sport):
                if match["status"] == "final":
                    match["players"] = _box_rows(payload, sport)
                records.append(match)
        # Header staleness must not be treated as a successful null result.
        if not records:
            raise ValueError("ESPN summary did not identify the game")
    else:
        if not isinstance(payload.get("events"), list):
            raise ValueError("Missing ESPN scoreboard")
        for event in payload["events"][:MAX_CATALOG_ROWS]:
            if sport == "TENNIS":
                matches = chain.from_iterable(row.get("competitions") or () for row in event.get("groupings") or ()
                                              if "singles" in str((row.get("grouping") or {}).get("slug") or ""))
            else:
                matches = event.get("competitions") or ()
            for comp in matches:
                if match := _contest(event, comp, sport):
                    records.append(match)
                    if len(records) >= MAX_CATALOG_ROWS:
                        return records
    return records


def _sport(leg):
    return str(leg.get("sport") or "").upper()


def _event_id(leg):
    value = str(leg.get("event_id") or leg.get("provider_event_id") or "")
    return value if re.fullmatch(r"[0-9]{1,20}", value) else None


def _leg_date(leg, zone):
    exact = (leg.get("event_date") or "").strip() if isinstance(leg.get("event_date"), str) else ""
    if exact:
        try:
            return date.fromisoformat(exact)
        except ValueError:
            return None
    played = _instant(leg.get("tipoff_at"))
    return played.tz_convert(zone).date() if played else None


def _sources(leg):
    sport, league = _sport(leg), str(leg.get("league") or "").strip().lower()
    if sport in FEEDS:
        return [FEEDS[sport]]
    if sport == "TENNIS":
        return [("tennis", value) for value in ((league,) if league in {"atp", "wta"} else ("atp", "wta"))]
    if sport == "SOCCER":
        # The value only becomes one URL path segment. No URL is accepted from a ticket.
        return [("soccer", league if re.fullmatch(r"[a-z0-9]+(?:\.[a-z0-9]+)*", league) and len(league) <= 32 else "all")]
    return []


def _prop_fields(sport, market):
    fields = FOOTBALL_FIELDS.get(market) if sport in FEEDS else SOCCER_FIELDS.get(market) if sport == "SOCCER" else TENNIS_FIELDS.get(market)
    return (fields,) if isinstance(fields, str) else fields


def _dates_to_providers(day, zone):
    if day is None:
        return ()
    # Date-only slips refer to the user's date, even for events later than midnight Eastern.
    local = ZoneInfo(str(zone))
    start = timestamp(datetime.combine(day, time.min, local))
    provider_day = start.tz_convert(ESPN_ZONE).date()
    end = timestamp(datetime.combine(day + timedelta(days=1), time.min, local)) - timedelta(seconds=1)
    different = end.tz_convert(ESPN_ZONE).date()
    return tuple(dict.fromkeys((provider_day, different)))


def _subject(leg):
    return _text(leg.get("player_name")) if _sport(leg) == "TENNIS" else _text(leg.get("team") or leg.get("team_name"))


def _related_ids(leg):
    field = "provider_player_id" if _sport(leg) == "TENNIS" else "provider_team_id"
    return str(leg.get(field) or ""), str(leg.get("provider_opponent_id") or "")


def _is_supported(leg):
    sport, market = _sport(leg), leg.get("market")
    periods = {"full_game", "regulation"} if sport == "SOCCER" else {"full_game"}
    if (market not in EXTERNAL_MARKETS.get(sport, ()) or leg.get("manual") or leg.get("period", "full_game") not in periods
            or str(leg.get("provider") or "espn").lower() not in {"espn", "espn_public"}
            or leg.get("operator") not in OPERATORS or _number(leg.get("threshold")) is None):
        return False
    subject = _subject(leg) or _related_ids(leg)[0]
    if market in {"moneyline", "team_total", "spread"}:
        return bool(subject)
    if market in {"game_total", "both_teams_threshold", "draw", "total_sets", "total_games"}:
        return bool(subject or _event_id(leg))
    return bool(_prop_fields(sport, market) and (leg.get("player_name") or leg.get("provider_player_id"))
                and (subject or _event_id(leg)))


def _requests_for(leg, now, zone):
    if not _is_supported(leg):
        return []
    day = _leg_date(leg, zone)
    sport = _sport(leg)
    eid = _event_id(leg)
    if day is not None and day > now.tz_convert(zone).date():
        return []
    if eid and sport != "TENNIS":
        return [(sport, section, league, "summary", eid) for section, league in _sources(leg)]
    if day is None:
        return []
    requested = _instant(leg.get("tipoff_at"))
    if requested:
        dates = (requested.tz_convert(ESPN_ZONE).date(),)
    else:
        # Query one named calendar day first. A spillover day is used only when needed.
        dates = _dates_to_providers(day, zone)
    return [(sport, section, league, "scoreboard", stamp.strftime("%Y%m%d"))
            for stamp in dates for section, league in _sources(leg)]


def _transport(url, params):
    with requests.get(url, params=params, timeout=(2, 3), stream=True, allow_redirects=False,
                      headers={"Accept": "application/json", "User-Agent": "CourtPredict/5 local results tracker"}) as response:
        if response.status_code != 200:
            response.raise_for_status()
            raise ValueError("Unexpected ESPN result response")
        data = bytearray()
        for chunk in response.iter_content(chunk_size=65536):
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                raise ValueError("ESPN result payload exceeds cache size limit")
        return json.loads(data)


def _path(root, target):
    return Path(root) / f"{_digested(target)}.json"


def _read(root, target):
    try:
        result = json.loads(_path(root, target).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return result if isinstance(result, dict) and isinstance(result.get("events"), list) else {}


def _stale(snapshot, now):
    return not _instant(snapshot.get("next_at")) or _instant(snapshot.get("next_at")) <= now


def _ttl(events, now, target):
    if not events:
        # A feed may take time to publish a result. Bound retries for missed historical matches.
        query_day = date.fromisoformat(f"{target[-1][:4]}-{target[-1][4:6]}-{target[-1][6:]}") if target[-2] == "scoreboard" else None
        return timedelta(hours=12) if query_day and (now.date() - query_day).days > 3 else timedelta(minutes=40)
    if all(event.get("status") == "final" for event in events):
        latest = max(_instant(event.get("tipoff")) or now for event in events)
        return timedelta(days=14) if now - latest > timedelta(days=3) else timedelta(hours=4)
    return timedelta(minutes=30)


def _fetch(root, target, previous, now, transport):
    sport, segment, league, kind, key = target
    params = {"dates": key, "limit": 240} if kind == "scoreboard" else {"event": key}
    if kind == "scoreboard" and sport == "NCAAF":
        params["groups"] = 80  # ESPN's FBS conference group, not the featured-only list.
    attempted = {"next_at": (now + timedelta(minutes=35)).isoformat()}
    try:
        payload = transport(f"{BASE}/{segment}/{league}/{kind}", params)
        events = _normal(payload, sport, kind)
    except (requests.RequestException, OSError, ValueError, TypeError, AttributeError, KeyError):
        stored = {"events": [], **previous, **attempted}
    else:
        prior = {row["id"]: row for row in previous.get("events", ())}
        observed = now.isoformat()
        for row in events:
            old = prior.get(row["id"]) or {}
            row["observed_at"] = ((old.get("observed_at") or previous.get("observed_at") or observed)
                                  if row == {key: val for key, val in old.items() if key != "observed_at"} else observed)
        if events:
            # A scoreboard refresh may omit an earlier game. Preserve its verified final until a replacement
            # observation for the same provider ID is available.
            received = {row["id"] for row in events}
            events += [row for identity, row in prior.items() if identity not in received and row["status"] == "final"]
        stored = {"events": events or previous.get("events", []), "observed_at": observed}
        stored["next_at"] = (now + _ttl(stored["events"], now, target)).isoformat()
    atomic_bytes(_path(root, target), _doc(stored).encode())
    return stored


def _names(row, sport, *, player):
    aliases = row.get("aliases", ())
    recognized = {next(iter(matches)) for alias in aliases if len(matches := external_names(alias, sport, player=player)) == 1}
    return {_text(value) for value in (*aliases, *recognized)}


def _person_match(row, name, identity, sport, *, player=False):
    return (not identity or identity == row["id"]) and (not name or name in _names(row, sport, player=player))


def _team_match(event, subject, opponent, subject_id, opponent_id, sport):
    if not (subject or opponent or subject_id or opponent_id):
        return [None]
    player = sport == "TENNIS"
    return [entry for i, entry in enumerate(event["teams"])
            if _person_match(entry, subject, subject_id, sport, player=player)
            and _person_match(event["teams"][1 - i], opponent, opponent_id, sport, player=player)]


def _matches(leg, candidates, zone, now):
    grouped = {}
    subject = _subject(leg)
    opponent = _text(leg.get("opponent_name") or leg.get("opponent"))
    subject_id, opponent_id = _related_ids(leg)
    eid = _event_id(leg)
    day = _leg_date(leg, zone)
    for target, snapshot in candidates:
        for event in snapshot.get("events", ()):
            if eid and event["id"] != eid or not (stamp := _instant(event["tipoff"])):
                continue
            observed = _instant(event.get("observed_at") or snapshot.get("observed_at"))
            if not observed or observed > now or (event["status"] == "final" and stamp > now):
                continue
            if day and stamp.tz_convert(zone).date() != day:
                continue
            for team in _team_match(event, subject, opponent, subject_id, opponent_id, _sport(leg)):
                key = (event["id"], (team or {}).get("id"))
                row = grouped.get(key)
                # Summary/final observation wins over an earlier headline for the same event.
                order = (target[-2] == "summary", event["status"] == "final", snapshot.get("observed_at", ""))
                if row is None or order > row[0]:
                    grouped[key] = (order, target, snapshot, event, team)
    return list(grouped.values())


def _summary_target(target, event, leg):
    if target[-2] == "scoreboard" and _sport(leg) != "TENNIS" and event.get("status") == "final":
        if _prop_fields(_sport(leg), leg.get("market")):
            return (*target[:3], "summary", event["id"])
    return None


def _tennis_score(event):
    sets = tuple(row["sets"] for row in event["teams"])
    if len(sets[0]) != len(sets[1]) or len(sets[0]) not in (2, 3, 4, 5):
        return None
    pairs = list(zip(*sets, strict=True))
    if any(None in pair or sorted(pair) not in ([0, 6], [1, 6], [2, 6], [3, 6], [4, 6], [5, 7], [6, 7]) for pair in pairs):
        return None
    winners = (sum(first > second for first, second in pairs), sum(second > first for first, second in pairs))
    if max(winners) not in (2, 3) or any(
            row["winner"] is not (winners[index] > winners[1 - index]) for index, row in enumerate(event["teams"])):
        return None
    return tuple(map(sum, sets)), winners


def _scoreline(event, sport):
    teams = event["teams"]
    if sport == "TENNIS":
        if _tennis_score(event) is None:
            return None
        scores = [", ".join(map(str, row["sets"])) for row in teams]
    else:
        scores = [_integer(row["score"]) for row in teams]
        if None in scores:
            return None
    return " · ".join(f'{str(row.get("name") or row["id"])[:96]} {score}'
                      for row, score in zip(teams, scores, strict=True))


def _player_box(leg, event, team):
    name = _text(leg.get("player_name"))
    pid = str(leg.get("provider_player_id") or "")
    return next(iter(players), None) if len(players := [
        player for player in event.get("players", ()) if _person_match(player, name, pid, _sport(leg), player=True)
        and (not team or team["id"] == player["team_id"])
    ]) == 1 else None


def _actual(leg, event, team):
    market, sport = leg["market"], _sport(leg)
    subject = team
    fields = _prop_fields(sport, market)
    if sport == "TENNIS" and not (score := _tennis_score(event)):
        return None, team
    if fields:
        if sport != "TENNIS":
            subject = _player_box(leg, event, team)
        stats = subject["stats"] if subject else {}
        return next((value for field in fields if (value := _number(stats.get(field))) is not None), None), subject
    if sport == "TENNIS":
        if market == "moneyline" and team and sum(entrant["winner"] is True for entrant in event["teams"]) == 1 and type(team["winner"]) is bool:
            return Decimal(1 if team["winner"] else -1), team
        if market in {"total_sets", "total_games"}:
            return Decimal(sum(score[market == "total_sets"])), team
        return None, team
    scores = [_integer(entrant["score"]) for entrant in event["teams"]]
    if any(score is None for score in scores):
        return None, team
    if market == "game_total":
        return Decimal(sum(scores)), team
    if market == "both_teams_threshold":
        return Decimal(min(scores)), team
    if market == "draw":
        return Decimal(scores[0] - scores[1]), team
    if team is None:
        return None, None
    index = event["teams"].index(team)
    return Decimal(scores[index] if market == "team_total" else scores[index] - scores[1 - index]), team


def _result(leg, match, summary=None):
    _, target, store, event, team = match
    observed = event.get("observed_at") or store.get("observed_at")
    source = {"source": "espn_verified_final" if event["status"] == "final" else "espn_verified_schedule",
              "source_observed_at": observed, "observed_at": observed,
              "source_event_id": event["id"], "source_league": target[2], "event_tipoff_at": event["tipoff"]}
    athlete_market = bool(_prop_fields(_sport(leg), leg.get("market")))
    # For player props an available team mark is explicitly a fallback, never an opponent's image.
    media = {"media_url": team["media_url"], "media_kind": "athlete" if _sport(leg) == "TENNIS" else "team"} if team and team["media_url"] else {}
    if event["status"] == "irregular":
        return source | media | {"status": "pending_verification", "reason": "official_event_interrupted"}
    if event["status"] != "final":
        return source | media | {"status": "open", "reason": "official_final_pending"}
    _, _, _, final, final_team = summary or match
    if final["status"] != "final" or (athlete_market and summary and
            {row["id"]: row["score"] for row in final["teams"]} != {row["id"]: row["score"] for row in event["teams"]}):
        return source | media | {"status": "pending_verification", "reason": "verified_box_mismatch"}
    if _sport(leg) == "SOCCER" and (event["extra_time"] or final["extra_time"]):
        return source | media | {"status": "pending_verification", "reason": "regulation_result_required"}
    value, subject = _actual(leg, final, final_team)
    if subject and subject.get("media_url"):
        media = {"media_url": subject["media_url"], "media_kind": "athlete" if athlete_market or _sport(leg) == "TENNIS" else "team"}
    receipt = source | media | {"source_revision": _digested([target[:3], event["id"], event["source_status"],
                                     [(entry["id"], entry["score"], entry["winner"], entry["sets"]) for entry in final["teams"]],
                                     str(value) if value is not None else None, (subject or {}).get("id")])[:32]}
    if scoreline := _scoreline(final, _sport(leg)):
        receipt["scoreline"] = scoreline
    if summary and (box_observed := final.get("observed_at") or summary[2].get("observed_at")):
        receipt["observed_at"] = max(observed, box_observed)
    if value is None:
        return receipt | {"status": "pending_verification", "reason": "verified_statistic_unavailable"}
    market, operator = leg["market"], leg["operator"]
    threshold = _number(leg["threshold"])
    compare = -threshold if market == "spread" else threshold
    outcome = "won" if OPERATORS[operator](value, compare) else "lost"
    if value == compare and operator in {"<", ">"}:
        if market == "moneyline":
            if leg.get("tie_rule") not in {"push", "loss"}:
                return receipt | {"status": "pending_verification", "reason": "platform_tie_rule_unconfirmed",
                                  "actual_value": str(value)}
            outcome = "push" if leg["tie_rule"] == "push" else "lost"
        else:
            outcome = "push"
    return receipt | {"status": outcome, "actual_value": str(value)}


class _Catalog:
    def __init__(self, root, now, max_requests, transport):
        self.root = Path(root)
        self.now = now
        self.max_requests = max_requests
        self.transport = transport
        self.requests = 0
        self.snapshots = {}
        self.checked = set()

    def read(self, target, refresh):
        previous = self.snapshots.get(target)
        if previous is None:
            previous = _read(self.root, target)
        if refresh and target not in self.checked and self.requests < self.max_requests and _stale(previous, self.now):
            self.checked.add(target)
            try:
                with job_lock(self.root):
                    previous = _read(self.root, target)
                    if _stale(previous, self.now):
                        self.requests += 1
                        previous = _fetch(self.root, target, previous, self.now, self.transport)
            except JobBusy:
                pass
        self.snapshots[target] = previous
        return previous

    def gather(self, leg, zone, refresh):
        targets = _requests_for(leg, self.now, zone)
        if not targets:
            return [], [], False
        primary = [item for item in targets if item[-1] == targets[0][-1]]
        primary_rows = [(item, self.read(item, refresh)) for item in primary]
        matches = _matches(leg, primary_rows, zone, self.now)
        needed = primary
        gathered = primary_rows
        if not matches and all(snapshot.get("observed_at") for _, snapshot in primary_rows):
            secondary = [item for item in targets if item[-1] != targets[0][-1]]
            gathered += [(item, self.read(item, refresh)) for item in secondary]
            matches = _matches(leg, gathered, zone, self.now)
            needed = targets
        incomplete = any(not snapshot.get("observed_at") for _, snapshot in gathered)
        return matches, needed, incomplete

    def observe(self, leg, zone, refresh):
        if not _is_supported(leg):
            return {"status": "pending_verification", "reason": "manual_verification_required"}
        matches, needed, incomplete = self.gather(leg, zone, refresh)
        if len(matches) > 1:
            return {"status": "pending_verification", "reason": "event_match_is_ambiguous"}
        if incomplete and not (_event_id(leg) and len(matches) == 1):
            return {"status": "open", "reason": "verified_feed_unavailable"}
        if not matches:
            return {"status": "open", "reason": "event_not_found" if needed else "event_date_or_identity_needed"}
        match, = matches
        _, target, _, event, _ = match
        summary = None
        if detail := _summary_target(target, event, leg):
            box = _matches(leg, [(detail, self.read(detail, refresh))], zone, self.now)
            summary = next((row for row in box if row[3]["id"] == event["id"]), None)
        return _result(leg, match, summary)

    def due(self, leg, zone, *, reuse_completed=False):
        matches, needed, _ = self.gather(leg, zone, False)
        if len(matches) == 1:
            _, target, _, event, _ = matches[0]
            historical = self.now - _instant(event["tipoff"]) > timedelta(days=3)
            if (event["status"] == "final" and (reuse_completed or historical)
                    and self.observe(leg, zone, False)["status"] in {"won", "lost", "push"}):
                return None
            if detail := _summary_target(target, event, leg):
                needed = [*needed, detail]
        cutoffs = [_instant(self.read(target, False).get("next_at")) for target in needed]
        return min((cutoff.value if cutoff else float("-inf") for cutoff in cutoffs
                    if not cutoff or cutoff <= self.now), default=None)


def collect_external_results(root, legs, now, *, refresh=True, zone=LOCAL, transport=None, max_requests=MAX_REQUESTS,
                             reuse_completed=False):
    """Return observations in leg order and a count of public feed requests attempted."""
    catalog = _Catalog(root, timestamp(now), min(MAX_REQUESTS, max(0, int(max_requests))), transport or _transport)
    legs = list(legs)
    if refresh and catalog.max_requests:
        due = [(expiry, index) for index, leg in enumerate(legs)
               if (expiry := catalog.due(leg, zone, reuse_completed=reuse_completed)) is not None]
        # Unchecked feeds and then the longest-overdue feeds get the request budget first.
        for _, index in sorted(due):
            if catalog.requests >= catalog.max_requests:
                break
            catalog.observe(legs[index], zone, True)
    return [catalog.observe(leg, zone, False) for leg in legs], catalog.requests


def external_results_due(root, legs, now, *, zone=LOCAL):
    """Read cache expiry only; a missing leg or unrecognized market makes no request."""
    catalog = _Catalog(root, timestamp(now), 0, _transport)
    return any(catalog.due(leg, zone) is not None for leg in legs)
