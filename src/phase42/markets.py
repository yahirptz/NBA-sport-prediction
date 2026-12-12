"""Provenance-preserving team and exact slate prices, with optional intake only."""
from contextlib import closing
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from src.phase1.storage import timestamp, utc_now
from src.phase4.market_pricing import american_to_decimal, decimal_to_american, implied_probability, validate_decimal
from src.phase42.slate import SlateLeg, combination_issues
from src.phase43.odds import DEFAULT_QUOTE_AGE, quote_state

TEAM_MARKETS = {"h2h": "moneyline", "spreads": "spread", "totals": "game_total", "team_totals": "team_total"}


def quote_expression(legs):
    return sha256(json.dumps(sorted(SlateLeg.parse(leg).leg_id for leg in legs)).encode()).hexdigest()


def _provider_rows(event, game, retrieved_at):
    from src.phase4.markets import PROVIDER, _team_code

    team = {game[f"{side}_team"]: game[f"{side}_team_id"] for side in ("home", "away")}
    game_id = game["game_id"]
    for book in event.get("bookmakers", ()):
        if not book.get("key"):
            continue
        for market in book.get("markets", ()):
            kind = TEAM_MARKETS.get(market.get("key"))
            if not kind or str(market.get("status", "active")).casefold() not in {"active", "open", "available"}:
                continue
            published = market.get("last_update") or book.get("last_update")
            if not published:
                continue
            for outcome in market.get("outcomes", ()):
                if str(outcome.get("status", "active")).casefold() not in {"active", "open", "available"}:
                    continue
                try:
                    who = outcome.get("description") if kind == "team_total" else outcome.get("name")
                    team_id = None if kind == "game_total" else team.get(_team_code(who))
                    if kind != "game_total" and team_id is None:
                        continue
                    comparison = ">"
                    if kind in {"game_total", "team_total"}:
                        comparison = {"over": ">", "under": "<"}[outcome["name"].casefold()]
                    threshold = outcome["point"] if kind != "moneyline" else 0
                    leg = SlateLeg(game_id, kind, threshold=threshold, operator=comparison, team_id=team_id)
                    odds = validate_decimal(outcome["price"])
                    if timestamp(published) > timestamp(retrieved_at):
                        continue
                except (KeyError, TypeError, ValueError):
                    continue
                yield {"legs": [leg.to_dict()], "provider": PROVIDER, "sportsbook": book["key"],
                       "decimal_odds": odds, "published_at": published, "source_kind": "provider",
                       "provider_event_id": event.get("id"), "verified_actual": True}


class SlateOddsStore:
    def __init__(self, root, *, environment="production", now=utc_now):
        self.path = Path(root) / "phase42" / ("odds.sqlite3" if environment == "production" else "simulation-odds.sqlite3")
        self.now = now

    def _save(self, quotes, games, *, at, verified):
        games = {str(game["game_id"]): game for game in games}
        at = timestamp(at)
        accepted = []
        for quote in quotes:
            legs = [SlateLeg.parse(raw) for raw in quote["legs"]]
            if not 1 <= len(legs) <= 5 or (len(legs) > 1 and combination_issues(legs, games)):
                raise ValueError("A price requires one condition or a compatible exact combination")
            for leg in legs:
                game = games.get(leg.game_id)
                if (not game or not game.get("tipoff_at") or game.get("status") != "scheduled"
                        or game.get("actual_tipoff_at") or timestamp(game["tipoff_at"]) <= at):
                    raise ValueError("A quoted condition must identify a scheduled pregame NBA matchup")
                if leg.team_id and leg.team_id not in (game["home_team_id"], game["away_team_id"]):
                    raise ValueError("A quoted condition must identify a team in the scheduled matchup")
            book = str(quote.get("sportsbook") or "").strip()
            if not book:
                raise ValueError("Supply the exact quote's named source")
            raw = quote.get("decimal_odds")
            decimal = validate_decimal(raw) if raw is not None else american_to_decimal(quote["american_odds"])
            if raw is not None and quote.get("american_odds") is not None:
                american_to_decimal(quote["american_odds"])
                if decimal_to_american(decimal) != int(quote["american_odds"]):
                    raise ValueError("Decimal and American odds disagree")
            published = timestamp(quote["published_at"]) if quote.get("published_at") else None
            if published is not None and published > at:
                raise ValueError("A market publication cannot follow its retrieval date")
            expiry = timestamp(quote["expires_at"]) if quote.get("expires_at") else None
            provider = str(quote.get("provider") or "").strip()
            if verified and (not provider or not published):
                raise ValueError("A verified quote requires a named provider and publication time")
            rules = quote.get("settlement_rules") if verified and quote.get("settlement_terms_verified") else None
            record = {"legs": [leg.to_dict() for leg in legs], "sportsbook": book, "decimal_odds": decimal,
                      "american_odds": decimal_to_american(decimal), "provider": provider if verified else "manual",
                      "reported_provider": provider or None,
                      "source_kind": "provider" if verified else "manual",
                      "published_at": published.isoformat() if published is not None else None, "retrieved_at": at.isoformat(),
                      "expires_at": expiry.isoformat() if expiry is not None else None,
                      "status": str(quote.get("status") or "active").strip().casefold(),
                      "verified_actual": bool(verified), "settlement_terms_verified": bool(rules), "settlement_rules": rules,
                      "provider_event_id": quote.get("provider_event_id") if verified else None,
                      "market_id": str(quote.get("market_id") or "")[:200] or None,
                      "source_reference": str(quote.get("source_reference", ""))[:300],
                      "tipoffs": {leg.game_id: timestamp(games[leg.game_id]["tipoff_at"]).isoformat() for leg in legs},
                      "implied_probability": implied_probability(decimal), "expected_value": None}
            payload = json.dumps(record, sort_keys=True, ensure_ascii=False)
            quote_id = sha256(payload.encode()).hexdigest()
            record["quote_id"] = quote_id
            accepted.append((quote_id, quote_expression(legs), record["retrieved_at"], json.dumps(record, sort_keys=True)))
        if accepted:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS slate_odds (id TEXT PRIMARY KEY, expression TEXT, observed TEXT, quote TEXT)")
                db.execute("CREATE INDEX IF NOT EXISTS expression_idx ON slate_odds (expression, observed)")
                db.execute("CREATE INDEX IF NOT EXISTS observed_idx ON slate_odds (observed)")
                db.executemany("INSERT OR IGNORE INTO slate_odds VALUES (?, ?, ?, ?)", accepted)
        return len(accepted)

    def save_manual(self, quotes, games):
        return self._save(quotes, games, at=self.now(), verified=False)

    def save_event(self, event, game, retrieved_at):
        return self.save_provider_quotes(_provider_rows(event, game, retrieved_at), [game], retrieved_at)

    def save_provider_quotes(self, quotes, games, retrieved_at):
        """Accept parsed exact prices from an authorized provider adapter."""
        return self._save(quotes, games, at=retrieved_at, verified=True)

    def available(self, games, at, *, lengths=(1, 2, 3, 4, 5), max_age_minutes=DEFAULT_QUOTE_AGE, limit=500):
        """Load fresh stored prices for one slate without requesting each combination."""
        if not self.path.is_file() or not lengths or limit < 1:
            return []
        at = timestamp(at)
        starts = {str(game["game_id"]): game["tipoff_at"] for game in games
                  if game.get("tipoff_at") and game.get("status") == "scheduled"}
        qualifiers = ",".join("?" for _ in lengths)
        minimum = (at - timedelta(minutes=max_age_minutes)).isoformat()
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='slate_odds'").fetchone() is None:
                return []
            prices = db.execute(f"""SELECT quote FROM slate_odds WHERE observed BETWEEN ? AND ?
                                    AND json_array_length(quote, '$.legs') IN ({qualifiers})
                                    ORDER BY observed DESC, id LIMIT ?""",
                                (minimum, at.isoformat(), *lengths, limit)).fetchall()
        active, seen = [], set()
        for (payload,) in prices:
            quote = json.loads(payload)
            if not quote["tipoffs"].keys() <= starts.keys():
                continue
            identity = quote_expression(quote["legs"]), quote["provider"], quote["sportsbook"], tuple(sorted(quote["tipoffs"].items()))
            if identity in seen:
                continue
            seen.add(identity)
            expected = {game: starts[game] for game in quote["tipoffs"]}
            if quote_state(quote, at, max_age_minutes=max_age_minutes, tipoffs=expected) in {"current", "reported"}:
                active.append(quote)
        return active

    def exact(self, legs, cutoff=None, *, tipoffs=None):
        if not self.path.is_file():
            return None
        at = timestamp(self.now() if cutoff is None else cutoff)
        query = quote_expression(legs)
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='slate_odds'").fetchone() is None:
                return None
            rows = db.execute("SELECT quote FROM slate_odds WHERE expression=? AND observed<=? ORDER BY observed DESC",
                              (query, at.isoformat())).fetchall()
        for row in rows:
            quote = json.loads(row[0])
            if tipoffs and any(timestamp(quote["tipoffs"][key]) != timestamp(time) for key, time in tipoffs.items()):
                continue
            return quote
        return None
