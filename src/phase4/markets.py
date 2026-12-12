"""Optional read-only NBA prop market collection and immutable quote snapshots."""
from collections import defaultdict
from collections.abc import Mapping
from contextlib import closing, contextmanager
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlencode

import requests

from src.phase1.http import CollectionDeadline, CollectionStopped, ProviderCooldown
from src.phase1.injuries import CODE_ALIASES, TEAM_CODES, name_key
from src.phase1.storage import timestamp, utc_now
from src.phase2.usage import BudgetExceeded, endpoint_url
from src.phase4.market_pricing import (
    DEFAULT_MAX_AGE_MINUTES, SOURCE_KINDS, VERIFIED_SOURCES, american_to_decimal, canonical_legs,
    decimal_to_american, fair_decimal_odds, implied_probability, market_no_vig, proportional_no_vig,
    quote_availability, quote_freshness, theoretical_ev, validate_decimal,
)

PROVIDER = "the_odds_api"
EVENTS_ENDPOINT = "https://api.the-odds-api.com/v4/sports/basketball_nba/events"
STANDARD_MARKETS = {
    "player_points": "pts", "player_rebounds": "reb", "player_assists": "ast",
    "player_threes": "fg3m", "player_steals": "stl", "player_blocks": "blk",
    "player_turnovers": "tov", "player_points_rebounds": "pts_reb", "player_points_assists": "pts_ast",
    "player_rebounds_assists": "reb_ast", "player_points_rebounds_assists": "pts_reb_ast",
    "player_blocks_steals": "stl_blk", "player_double_double": "double_double",
    "player_triple_double": "triple_double",
}
MARKET_STATS = STANDARD_MARKETS | {
    f"{key}_alternate": stat for key, stat in STANDARD_MARKETS.items()
    if stat not in {"stl_blk", "double_double", "triple_double"}
}
DEFAULT_MARKETS = ("player_points", "player_rebounds", "player_assists", "player_threes", "player_points_rebounds_assists")
STATUS_ALIASES = {"open": "active", "offered": "active", "available": "active", "disabled": "suspended",
                  "inactive": "unavailable", "cancelled": "removed", "canceled": "removed"}
MARKET_STATUSES = {"active", "suspended", "removed", "unavailable", "closed"}
COLLECTION_BLOCKS = {"budget_exhausted", "credentials_missing", "disabled", "unauthorized", "event_unavailable", "closed"}
_NAME_TO_CODE = {name_key(name): code for name, code in TEAM_CODES.items()} | {"losangelesclippers": "LAC"}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _optional_timestamp(value):
    return timestamp(value).isoformat() if value is not None else None


def _identifier(value, field):
    if value is None or isinstance(value, bool) or str(value) != str(value).strip():
        raise ValueError(f"A market record requires a valid {field}")
    if field == "game_id":
        if not str(value):
            raise ValueError("A market record requires a game ID")
        return str(value)
    try:
        identifier = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"A market record requires a valid {field}") from None
    if identifier <= 0 or (not isinstance(value, str) and identifier != value):
        raise ValueError(f"A market record requires a valid {field}")
    return identifier


def _status(value):
    raw = str(value).strip().casefold()
    status = STATUS_ALIASES.get(raw, raw)
    return status if status in MARKET_STATUSES else "unavailable"


def normalize_quote(value, *, retrieved_at=None):
    """Validate a provider or imported record and derive its stable snapshot and market IDs."""
    if not isinstance(value, Mapping):
        raise ValueError("A market quote must be an object")
    quote = {key: _identifier(value.get(key), key) for key in ("game_id", "player_id", "team_id", "opponent_id")}
    if quote["team_id"] == quote["opponent_id"]:
        raise ValueError("Market player team and opponent must differ")
    provider = str(value.get("provider") or "").strip().casefold()
    sportsbook = str(value.get("sportsbook") or "").strip().casefold()
    source_kind = str(value.get("source_kind") or "manual").strip().casefold()
    if source_kind == "simulated":
        source_kind = "simulation"
    if not provider or not sportsbook or source_kind not in SOURCE_KINDS:
        raise ValueError("Market source requires a provider, sportsbook, and supported source kind")
    legs = canonical_legs(value.get("legs"))
    category = str(value.get("market_category") or ("single_player_combination" if len(legs) > 1 else legs[0]["stat"]))
    status = _status(value.get("status", "active"))
    published_at = _optional_timestamp(value.get("published_at", value.get("provider_timestamp")))
    observed_at = timestamp(value.get("retrieved_at", retrieved_at)).isoformat()
    tipoff_at = timestamp(value.get("tipoff_at")).isoformat()
    source_retrieved_at = _optional_timestamp(value.get("source_retrieved_at"))
    if published_at and timestamp(published_at) > timestamp(observed_at):
        raise ValueError("Market publication cannot be later than retrieval")
    if source_retrieved_at and (timestamp(source_retrieved_at) > timestamp(observed_at)
                                or published_at and timestamp(published_at) > timestamp(source_retrieved_at)):
        raise ValueError("Historical source retrieval must be between publication and import")
    decimal = value.get("decimal_odds")
    american = value.get("american_odds")
    if decimal is not None:
        decimal = validate_decimal(decimal)
    if american is not None:
        from_american = american_to_decimal(american)
        american = int(float(american))
        if decimal is None:
            decimal = from_american
        elif abs(decimal - from_american) > 0.005000001:
            raise ValueError("American and decimal prices disagree")
    if status == "active" and (decimal is None or (source_kind in VERIFIED_SOURCES and published_at is None)):
        status = "unavailable"
    rules = value.get("settlement_rules") or {}
    if not isinstance(rules, Mapping):
        raise ValueError("Market settlement rules must be an object")
    regions = value.get("provider_regions") or ()
    if not isinstance(regions, (list, tuple)) or any(not isinstance(region, str) or not region for region in regions):
        raise ValueError("Market provider regions must be an array of region identifiers")
    source_url = value.get("source_url")
    quote.update(
        provider=provider, sportsbook=sportsbook, source_kind=source_kind, market_category=category,
        legs=legs, decimal_odds=decimal, american_odds=american, status=status, published_at=published_at,
        retrieved_at=observed_at, tipoff_at=tipoff_at, settlement_rules=dict(rules),
        source_retrieved_at=source_retrieved_at,
        verified_actual=source_kind in VERIFIED_SOURCES and value.get("verified_actual") is True,
        source_url=endpoint_url(source_url) if source_url else None,
        provider_event_id=str(value["provider_event_id"]) if value.get("provider_event_id") else None,
        provider_market_id=str(value["provider_market_id"]) if value.get("provider_market_id") else None,
        provider_tipoff_at=_optional_timestamp(value.get("provider_tipoff_at")),
        provider_regions=sorted(set(regions)),
        team=str(value["team"]) if value.get("team") else None,
        opponent=str(value["opponent"]) if value.get("opponent") else None,
        player_name=str(value["player_name"]) if value.get("player_name") else None,
    )
    identity = [quote[key] for key in ("provider", "sportsbook", "source_kind", "game_id", "player_id", "team_id",
                                       "opponent_id", "market_category", "provider_event_id", "legs")]
    quote["market_id"] = hashlib.sha256(_json(identity).encode()).hexdigest()
    quote["quote_id"] = hashlib.sha256(_json(quote).encode()).hexdigest()
    return quote


class MarketStore:
    """Append-only SQLite quotes with as-of reads and separate simulation storage."""

    def __init__(self, root, *, now=utc_now, environment="production", initialize=True):
        if environment not in {"production", "simulation"}:
            raise ValueError("Market environment must be production or simulation")
        self.environment, self.now = environment, now
        self.path = Path(root) / ("phase4-markets.sqlite3" if environment == "production" else "phase4-simulation-markets.sqlite3")
        if not initialize:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS quotes (
                    quote_id TEXT PRIMARY KEY, market_id TEXT NOT NULL, game_id TEXT NOT NULL,
                    player_id INTEGER NOT NULL, published_at TEXT, retrieved_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS market_game_lookup ON quotes (game_id, player_id, retrieved_at);
                CREATE TABLE IF NOT EXISTS market_collection (
                    game_id TEXT NOT NULL, provider TEXT NOT NULL, checked_at TEXT NOT NULL, status TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS market_collection_lookup ON market_collection (game_id, provider, checked_at);
            """)

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            yield db

    def save(self, quote):
        return self.save_many((quote,))[0]

    def save_many(self, quotes):
        records = [normalize_quote(quote, retrieved_at=self.now()) for quote in quotes]
        for quote in records:
            if self.environment == "simulation" and quote["source_kind"] != "simulation":
                raise ValueError("Use simulated quote sources in the simulation market store")
            if self.environment == "production" and quote["source_kind"] == "simulation":
                raise ValueError("Use the simulation market store for simulated quotes")
        with self._connect() as db:
            db.executemany("""
                INSERT OR IGNORE INTO quotes (quote_id, market_id, game_id, player_id, published_at, retrieved_at, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, [(quote["quote_id"], quote["market_id"], quote["game_id"], quote["player_id"],
                   quote["published_at"], quote["retrieved_at"], _json(quote)) for quote in records])
        return records

    def quotes(self, game_id=None, player_id=None, cutoff=None, latest_only=True):
        """Read only quotes actually retrieved and, when known, published by cutoff."""
        if not self.path.is_file():
            return []
        filters, args = [], []
        if game_id is not None:
            filters.append("game_id = ?")
            args.append(str(game_id))
        if player_id is not None:
            filters.append("player_id = ?")
            args.append(int(player_id))
        if cutoff is not None:
            filters.append("retrieved_at <= ? AND (published_at IS NULL OR published_at <= ?)")
            args.extend([timestamp(cutoff).isoformat()] * 2)
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        base = f"SELECT rowid, retrieved_at, payload FROM quotes{where}"
        if latest_only:
            base = f"""
                SELECT rowid, retrieved_at, payload FROM (
                    SELECT rowid, retrieved_at, payload,
                           ROW_NUMBER() OVER (PARTITION BY market_id ORDER BY retrieved_at DESC, rowid DESC) AS rank
                    FROM quotes{where}
                ) WHERE rank = 1
            """
        with self._connect() as db:
            result = db.execute(f"SELECT payload FROM ({base}) ORDER BY retrieved_at DESC, rowid DESC", args)
            return [json.loads(payload) for (payload,) in result]

    def record_collection(self, game_id, provider, status, at=None):
        at = timestamp(at if at is not None else self.now()).isoformat()
        with self._connect() as db:
            db.execute("INSERT INTO market_collection VALUES (?, ?, ?, ?)", (str(game_id), provider, at, status))

    def collection_status(self, game_id, provider=PROVIDER, cutoff=None):
        cutoff = timestamp(cutoff if cutoff is not None else self.now()).isoformat()
        with self._connect() as db:
            row = db.execute("""
                SELECT status FROM market_collection WHERE game_id = ? AND provider = ? AND checked_at <= ?
                ORDER BY checked_at DESC, rowid DESC LIMIT 1
            """, (str(game_id), provider, cutoff)).fetchone()
        return row[0] if row else None

    def quote_issue(self, quote, at=None, max_age_minutes=DEFAULT_MAX_AGE_MINUTES, *, require_settlement=False):
        at = at if at is not None else self.now()
        issue = quote_availability(quote, at, max_age_minutes, require_settlement=require_settlement)
        if issue:
            return issue
        status = self.collection_status(quote["game_id"], quote["provider"], at)
        return status if status in COLLECTION_BLOCKS else None

    def usable_quote(self, game_id, player_id, legs, *, cutoff=None, max_age_minutes=DEFAULT_MAX_AGE_MINUTES,
                     sportsbook=None, require_settlement=False):
        at = cutoff if cutoff is not None else self.now()
        exact = canonical_legs(legs)
        for quote in self.quotes(game_id, player_id, at):
            if quote["legs"] != exact or (sportsbook and quote["sportsbook"] != sportsbook.casefold()):
                continue
            if not self.quote_issue(quote, at, max_age_minutes, require_settlement=require_settlement):
                return quote
        return None


def _team_code(value):
    raw = str(value or "").strip()
    code = CODE_ALIASES.get(raw.upper(), raw.upper())
    return _NAME_TO_CODE.get(name_key(raw), code)


def _matches(game, event, tolerance):
    try:
        difference = abs(timestamp(event["commence_time"]) - timestamp(game["tipoff_at"]))
        return (event.get("sport_key", "basketball_nba") == "basketball_nba"
                and _team_code(event["home_team"]) == _team_code(game["home_team"])
                and _team_code(event["away_team"]) == _team_code(game["away_team"])
                and difference <= tolerance)
    except (KeyError, TypeError, ValueError):
        return False


def match_event(game, events, tolerance_minutes=45):
    """Require an unambiguous matchup and schedule match."""
    tolerance = timedelta(minutes=tolerance_minutes)
    matched = [event for event in events if _matches(game, event, tolerance)]
    return matched[0] if len(matched) == 1 else None


def _roster_names(game, roster):
    names = defaultdict(dict)
    team_ids = (int(game["home_team_id"]), int(game["away_team_id"]))
    for row in roster:
        try:
            team_id, player_id = (_identifier(row.get(key), key) for key in ("team_id", "player_id"))
            name = row.get("player_name") or row.get("name")
            if team_id in team_ids and isinstance(name, str) and name.strip():
                names[name_key(name)][player_id, team_id] = name
        except (TypeError, ValueError):
            continue
    return {key: next(iter(players.items())) for key, players in names.items() if len(players) == 1}


def _provider_leg(stat, outcome):
    direction = str(outcome.get("name") or "").strip().casefold()
    if stat in {"double_double", "triple_double"} and direction in {"yes", "no"}:
        return {"stat": stat, "operator": ">" if direction == "yes" else "<", "threshold": 0.5}
    milestone = re.fullmatch(r"(\d+(?:\.\d+)?)\s*\+", direction)
    if milestone and outcome.get("point") is None:
        return {"stat": stat, "operator": ">=", "threshold": milestone[1]}
    return {"stat": stat, "operator": direction, "threshold": outcome.get("point")}


def _provider_price(outcome, odds_format, status):
    offered = outcome.get("price") if status == "active" else None
    field = "american_odds" if odds_format == "american" else "decimal_odds"
    if offered is not None:
        try:
            (american_to_decimal if odds_format == "american" else validate_decimal)(offered)
        except ValueError:
            return {"status": "unavailable"}
    return {field: offered, "status": status}


def parse_event_odds(event, game, roster, retrieved_at, *, markets=MARKET_STATS, odds_format="decimal"):
    """Normalize a documented event-odds response. Unsupported or ambiguous outcomes remain unpriced."""
    if not isinstance(event.get("bookmakers"), list):
        raise ValueError("Market response is missing its bookmaker list")
    names = _roster_names(game, roster)
    game_id, tipoff = game["game_id"], game["tipoff_at"]
    home_id, away_id = int(game["home_team_id"]), int(game["away_team_id"])
    observed = timestamp(retrieved_at)
    event_id = str(event["id"])
    records = {}
    for bookmaker in event["bookmakers"]:
        if (not isinstance(bookmaker, Mapping) or not isinstance(bookmaker.get("key"), str)
                or not isinstance(bookmaker.get("markets"), list)):
            raise ValueError("Invalid bookmaker market response")
        for market in bookmaker["markets"]:
            if not isinstance(market, Mapping):
                raise ValueError("Invalid bookmaker market response")
            key = market.get("key")
            if key not in markets or key not in MARKET_STATS:
                continue
            if not isinstance(market.get("outcomes"), list):
                raise ValueError("Market response is missing its outcome list")
            stat = MARKET_STATS[key]
            try:
                published = timestamp(market["last_update"])
                if published > observed:
                    published = None
            except (KeyError, TypeError, ValueError):
                published = None
            market_status = _status(market.get("status", "active"))
            for outcome in market["outcomes"]:
                if not isinstance(outcome, Mapping):
                    raise ValueError("Invalid player market outcome")
                identity = names.get(name_key(str(outcome.get("description") or "")))
                if not identity:
                    continue
                (player_id, team_id), player_name = identity
                home = team_id == home_id
                status = market_status if market_status != "active" else _status(outcome.get("status", "active"))
                record = dict(
                    provider=PROVIDER, source_kind="provider", verified_actual=True, sportsbook=bookmaker["key"],
                    game_id=game_id, player_id=player_id, team_id=team_id, opponent_id=away_id if home else home_id,
                    team=game["home_team"] if home else game["away_team"],
                    opponent=game["away_team"] if home else game["home_team"], player_name=player_name,
                    market_category=key, legs=[_provider_leg(stat, outcome)], published_at=published,
                    retrieved_at=observed, tipoff_at=tipoff, provider_event_id=event_id,
                    provider_tipoff_at=event.get("commence_time"),
                    source_url=f"{EVENTS_ENDPOINT}/{event_id}/odds", **_provider_price(outcome, odds_format, status),
                )
                try:
                    record = normalize_quote(record)
                except (TypeError, ValueError):
                    continue
                prior = records.get(record["market_id"])
                if prior and prior["quote_id"] != record["quote_id"]:
                    record = normalize_quote(record | {"status": "unavailable", "decimal_odds": None, "american_odds": None})
                records[record["market_id"]] = record
    return list(records.values())


class TheOddsApiSource:
    """Documented event discovery and one bundled request per event via the shared client."""

    name = PROVIDER

    def __init__(self, http, api_key, markets, regions, deadline=None):
        self.http, self.api_key, self.markets, self.regions = http, api_key, markets, regions
        self.deadline = deadline

    def _get(self, endpoint, *, shared=False, estimated_credits=0, **query):
        url = f"{endpoint}?{urlencode(query)}" if query else endpoint
        return self.http.get(url, headers={"x-api-key": self.api_key}, shared=shared, estimated_credits=estimated_credits,
                             deadline=self.deadline, follow_redirects=False)

    def discover(self):
        return self._get(EVENTS_ENDPOINT, shared=True)

    def event_odds(self, event_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(event_id)):
            raise ValueError("Invalid provider event ID")
        return self._get(f"{EVENTS_ENDPOINT}/{event_id}/odds", regions=",".join(self.regions),
                         markets=",".join(self.markets), oddsFormat="decimal",
                         estimated_credits=len(self.markets) * len(self.regions))


def _collection_failure(error):
    if isinstance(error, CollectionDeadline):
        return "refresh_deadline"
    if isinstance(error, BudgetExceeded):
        return "budget_exhausted"
    if isinstance(error, ProviderCooldown):
        return "provider_cooldown"
    response = getattr(error, "response", None)
    if response is not None:
        try:
            error_code = response.json().get("error_code")
        except (AttributeError, TypeError, ValueError):
            error_code = None
        if error_code == "OUT_OF_USAGE_CREDITS":
            return "budget_exhausted"
        if response.status_code in {401, 403}:
            return "unauthorized"
        if response.status_code == 404:
            return "event_unavailable"
        if response.status_code == 429:
            return "provider_cooldown"
    return "provider_error"


def _provider_quota_empty(response):
    return response.headers.get("x-requests-remaining") == "0"


def _eligible_pregame(game, at):
    if str(game.get("status", "scheduled")).casefold() not in {"scheduled", "pregame"}:
        return False
    starts = [timestamp(game[key]) for key in ("tipoff_at", "actual_tipoff_at") if game.get(key) is not None]
    return bool(starts) and timestamp(at) < min(starts)


class MarketCollector:
    """Refresh only requested pregame games; errors leave the local statistical pipeline available."""

    def __init__(self, http, store, config=None, *, now=utc_now):
        self.http, self.store, self.config, self.now = http, store, dict(config or {}), now
        markets = self.config.get("markets", DEFAULT_MARKETS)
        regions = self.config.get("regions", ("us",))
        if not isinstance(markets, (list, tuple)) or not markets or any(key not in MARKET_STATS for key in markets):
            raise ValueError("Configure at least one supported The Odds API market key")
        if (not isinstance(regions, (list, tuple)) or not regions
                or any(not re.fullmatch(r"[a-z0-9]+", str(region)) for region in regions)):
            raise ValueError("Configure at least one valid The Odds API region")
        self.markets = tuple(dict.fromkeys(markets))
        self.team_receiver = None
        self.regions = tuple(sorted(set(regions)))
        self.match_tolerance_minutes = self.config.get("match_tolerance_minutes", 45)
        if not isinstance(self.match_tolerance_minutes, (int, float)) or not 0 <= self.match_tolerance_minutes <= 120:
            raise ValueError("Market game match tolerance must be 0 through 120 minutes")
        provider = str(self.config.get("provider", PROVIDER)).casefold().replace("-", "_")
        if provider not in {PROVIDER, "odds_api"}:
            raise ValueError("Unsupported live market data provider")
        if not isinstance(self.config.get("enabled", False), bool):
            raise ValueError("Market enabled must be a boolean")
        self.api_key_env = self.config.get("api_key_env", "ODDS_API_KEY")
        if not isinstance(self.api_key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", self.api_key_env):
            raise ValueError("Market api_key_env must name an environment variable")

    def _save_event(self, event, game, roster, retrieved_at):
        rows = parse_event_odds(event, game, roster, retrieved_at, markets=self.markets)
        rows = [row | {"provider_regions": self.regions} for row in rows]
        seen = {row["market_id"] for row in rows}
        for old in self.store.quotes(game["game_id"], cutoff=retrieved_at):
            if (old["provider"] == PROVIDER and old["provider_event_id"] == str(event["id"])
                    and old["market_category"] in self.markets and old.get("provider_regions") == list(self.regions)
                    and old["market_id"] not in seen and old["status"] in {"active", "suspended"}
                    and timestamp(old["retrieved_at"]) < timestamp(retrieved_at)):
                rows.append(old | {"status": "removed", "published_at": None, "retrieved_at": retrieved_at,
                                   "decimal_odds": None, "american_odds": None})
        count = len(self.store.save_many(rows))
        if self.team_receiver is not None:
            count += self.team_receiver.save_event(event, game, retrieved_at)
        return count

    def attach_team_receiver(self, receiver):
        from src.phase42.markets import TEAM_MARKETS

        self.team_receiver = receiver
        self.markets = tuple(dict.fromkeys([*self.markets, *TEAM_MARKETS]))

    def refresh(self, games, roster=(), cutoff=None, *, stop_before=None):
        """Return provider status by game and persist quotes without replacing prior observations."""
        at = timestamp(cutoff if cutoff is not None else self.now())
        deadline = timestamp(stop_before) if stop_before is not None else None
        if isinstance(games, Mapping):
            games = [games] if "game_id" in games else games.values()
        games = list(games)
        statuses = {str(game["game_id"]): "closed" for game in games if not _eligible_pregame(game, at)}
        pending = [game for game in games if str(game["game_id"]) not in statuses]
        count = 0

        def finish(game, status):
            game_id = str(game["game_id"])
            statuses[game_id] = status
            self.store.record_collection(game_id, PROVIDER, status, self.now())

        key = os.environ.get(self.api_key_env, "").strip()
        if self.store.environment != "production" or not self.config.get("enabled", False):
            gate = "disabled"
        else:
            gate = None if key else "credentials_missing"
        if not gate and deadline is not None and timestamp(self.now()) >= deadline:
            gate = "refresh_deadline"
        if pending and not gate:
            source = TheOddsApiSource(self.http, key, self.markets, self.regions, deadline)
            with self.http.batch(game_count=len(pending), priority="optional"):
                try:
                    response = source.discover()
                    events = response.json()
                    if not isinstance(events, list) or any(not isinstance(event, Mapping) for event in events):
                        raise ValueError("Invalid market event discovery response")
                    if _provider_quota_empty(response):
                        gate = "budget_exhausted"
                except CollectionStopped:
                    raise
                except (requests.RequestException, TypeError, ValueError) as error:
                    gate = _collection_failure(error)
                for game in pending:
                    if gate:
                        finish(game, gate)
                        continue
                    if deadline is not None and timestamp(self.now()) >= deadline:
                        finish(game, "refresh_deadline")
                        continue
                    game_id = str(game["game_id"])
                    event = match_event(game, events, self.match_tolerance_minutes)
                    if not event or not event.get("id"):
                        finish(game, "event_unavailable")
                        continue
                    try:
                        response = source.event_odds(str(event["id"]))
                        payload = response.json()
                        if (not isinstance(payload, Mapping) or payload.get("id") != event["id"]
                                or not _matches(game, payload, timedelta(minutes=self.match_tolerance_minutes))):
                            raise ValueError("Event odds did not match its discovered NBA game")
                        retrieved = timestamp(response.collected_at)
                        if not _eligible_pregame(game, retrieved) or retrieved >= timestamp(payload["commence_time"]):
                            finish(game, "closed")
                            continue
                        game_roster = roster.get(game_id, ()) if isinstance(roster, Mapping) else roster
                        count += self._save_event(payload, game, game_roster, retrieved)
                        if _provider_quota_empty(response):
                            gate = "budget_exhausted"
                        finish(game, gate or "ok")
                    except CollectionStopped:
                        raise
                    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
                        status = _collection_failure(error)
                        finish(game, status)
                        if status in {"budget_exhausted", "unauthorized", "provider_cooldown", "refresh_deadline"}:
                            gate = status
        else:
            for game in pending:
                finish(game, gate)
        distinct = set(statuses.values())
        status = next(iter(distinct)) if len(distinct) == 1 else "partial" if distinct else "no_games"
        return {"status": status, "games": statuses, "quotes": count, "provider": PROVIDER}
