"""Provenance-preserving team and exact slate prices, with optional intake only."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from src.phase1.storage import timestamp, utc_now
from src.phase4.market_pricing import american_to_decimal, implied_probability, validate_decimal
from src.phase42.slate import SlateLeg, combination_issues

TEAM_MARKETS = {"h2h": "moneyline", "spreads": "spread", "totals": "game_total", "team_totals": "team_total"}


def _identifier(legs):
    return sha256(json.dumps(sorted(leg.leg_id for leg in legs)).encode()).hexdigest()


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
            if not 1 <= len(legs) <= 4 or (len(legs) > 1 and combination_issues(legs, games)):
                raise ValueError("A price requires one condition or a compatible exact combination")
            for leg in legs:
                game = games.get(leg.game_id)
                if not game or not game.get("tipoff_at") or game.get("status") != "scheduled" or timestamp(game["tipoff_at"]) <= at:
                    raise ValueError("A quoted condition must identify a scheduled pregame NBA matchup")
                if leg.team_id and leg.team_id not in (game["home_team_id"], game["away_team_id"]):
                    raise ValueError("A quoted condition must identify a team in the scheduled matchup")
            book = str(quote.get("sportsbook") or "").strip()
            if not book:
                raise ValueError("Supply the exact quote's named source")
            raw = quote.get("decimal_odds")
            decimal = validate_decimal(raw) if raw is not None else american_to_decimal(quote["american_odds"])
            published = timestamp(quote["published_at"]) if quote.get("published_at") else None
            if published is not None and published > at:
                raise ValueError("A market publication cannot follow its retrieval date")
            record = {"legs": [leg.to_dict() for leg in legs], "sportsbook": book, "decimal_odds": decimal,
                      "provider": quote.get("provider") if verified else "manual", "source_kind": "provider" if verified else "manual",
                      "published_at": published.isoformat() if published is not None else None, "retrieved_at": at.isoformat(),
                      "verified_actual": bool(verified and published is not None), "settlement_terms_verified": False,
                      "provider_event_id": quote.get("provider_event_id") if verified else None,
                      "source_reference": str(quote.get("source_reference", ""))[:300],
                      "tipoffs": {leg.game_id: timestamp(games[leg.game_id]["tipoff_at"]).isoformat() for leg in legs},
                      "implied_probability": implied_probability(decimal), "expected_value": None}
            payload = json.dumps(record, sort_keys=True, ensure_ascii=False)
            accepted.append((sha256(payload.encode()).hexdigest(), _identifier(legs), record["retrieved_at"], payload))
        if accepted:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS slate_odds (id TEXT PRIMARY KEY, expression TEXT, observed TEXT, quote TEXT)")
                db.execute("CREATE INDEX IF NOT EXISTS expression_idx ON slate_odds (expression, observed)")
                db.executemany("INSERT OR IGNORE INTO slate_odds VALUES (?, ?, ?, ?)", accepted)
        return len(accepted)

    def save_manual(self, quotes, games):
        return self._save(quotes, games, at=self.now(), verified=False)

    def save_event(self, event, game, retrieved_at):
        return self._save(_provider_rows(event, game, retrieved_at), [game], at=retrieved_at, verified=True)

    def exact(self, legs, cutoff=None, *, tipoffs=None):
        if not self.path.is_file():
            return None
        at = timestamp(self.now() if cutoff is None else cutoff)
        query = _identifier(SlateLeg.parse(leg) for leg in legs)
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
