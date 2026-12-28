"""Immutable daily paper forecasts, exact price receipts, and verified revisions."""

from collections import defaultdict
from contextlib import closing, contextmanager
from datetime import timedelta
from hashlib import sha256
from itertools import zip_longest
import json
import logging
from math import isfinite
from numbers import Real
from pathlib import Path
import sqlite3

from src.phase1.pipeline import rows
from src.phase1.storage import timestamp, utc_now
from src.phase2.ledger import _json
from src.phase4.market_pricing import american_to_decimal, decimal_to_american, validate_decimal
from src.phase4.markets import MarketStore
from src.phase42.advanced import read_advanced
from src.phase42.ledger import _result
from src.phase42.markets import SlateOddsStore, quote_expression
from src.phase42.slate import PLAYER_STATS, SlateLeg, combination_issues
from src.phase43.odds import DEFAULT_QUOTE_AGE, assess_price, player_market_quote, quote_state
from src.phase45.claims import FIELDS
from src.phase5.settlement import GAME_METRICS, SCHEDULE_VOIDS, _measurement, _observed_game, _outcomes, _visible
from src.phase61.periods import PERIODS, game_period_outcomes


CENTRAL = "America/Chicago"
PERIOD_STATS = {"pts", "reb", "ast", "fg3m", "pts_reb_ast"}
PERIOD_ALIASES = {"full": "full_game", "game": "full_game", "first_quarter": "q1", "first_half": "h1"}
STATUSES = ("won", "lost", "pending", "push", "void")
LOG = logging.getLogger(__name__)
SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_forecasts (
    id TEXT PRIMARY KEY, slate_date TEXT NOT NULL, published_at TEXT NOT NULL, lock_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS daily_forecast_date ON daily_forecasts(slate_date, published_at);
CREATE TABLE IF NOT EXISTS daily_grades (
    sequence INTEGER PRIMARY KEY, forecast_id TEXT NOT NULL REFERENCES daily_forecasts(id),
    revision TEXT NOT NULL, evaluated_at TEXT NOT NULL, payload TEXT NOT NULL, UNIQUE(forecast_id, revision)
);
CREATE INDEX IF NOT EXISTS daily_grade_lookup ON daily_grades(forecast_id, evaluated_at, sequence);
CREATE TABLE IF NOT EXISTS daily_prices (
    sequence INTEGER PRIMARY KEY, forecast_id TEXT NOT NULL REFERENCES daily_forecasts(id),
    receipt_id TEXT NOT NULL, observed_at TEXT NOT NULL, payload TEXT NOT NULL, UNIQUE(forecast_id, receipt_id)
);
CREATE INDEX IF NOT EXISTS daily_price_lookup ON daily_prices(forecast_id, observed_at, sequence);
"""


def _stamp(value):
    return timestamp(value).isoformat(timespec="microseconds")


def _dump(value):
    return _json(value, canonical=True)


def _key(value):
    return sha256(_dump(value).encode()).hexdigest()


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _probability(value):
    return _number(value) and 0 <= value <= 1


def _period(raw):
    value = str(raw.get("period") or "full_game").casefold()
    return PERIOD_ALIASES.get(value, value)


def _canonical_leg(raw):
    period = _period(raw)
    leg = SlateLeg.parse(raw)
    if period != "full_game" and (period not in PERIODS or leg.market_type == "player_prop" and leg.stat not in PERIOD_STATS):
        raise ValueError("No verified result format for this period and statistic")
    return raw | leg.to_dict() | {"period": period, "leg_id": leg.leg_id if period == "full_game" else _key((period, leg.event_key))[:24]}


def _identity(legs):
    return sorted((_period(leg), SlateLeg.parse(leg).leg_id) for leg in legs)


def _match_quote(quote, legs, games, at):
    """Accept a known exact receipt and preserve its original venue and source clocks."""
    if not isinstance(quote, dict):
        return None
    try:
        if _identity(quote.get("legs", ())) != _identity(legs):
            return None
        starts = {leg["game_id"]: games[leg["game_id"]]["tipoff_at"] for leg in legs}
        state = quote_state(quote, at, max_age_minutes=DEFAULT_QUOTE_AGE, tipoffs=starts)
        if state not in {"current", "reported"}:
            return None
        price = validate_decimal(quote["decimal_odds"]) if quote.get("decimal_odds") is not None else american_to_decimal(quote["american_odds"])
        return quote | {"decimal_odds": price, "american_odds": decimal_to_american(price), "implied_probability": 1 / price,
                        "retrieved_at": _stamp(quote["retrieved_at"]), "price_kind": "verified_quote" if state == "current" else "reported_quote"}
    except (KeyError, ValueError, TypeError, ArithmeticError):
        return None


def _freeze(games, row, at):
    legs = [_canonical_leg(raw) for raw in row["legs"]]
    if not 1 <= len(legs) <= 3 or len(_identity(legs)) != len(set(_identity(legs))):
        raise ValueError("A paper forecast requires one to three distinct conditions")
    probability, cutoff = row["probability"], timestamp(row["cutoff_at"])
    version = row.get("model_version")
    if not _probability(probability) or cutoff > at or not isinstance(version, str) or not version.strip():
        raise ValueError("A pregame model version, evidence cutoff, and finite probability are required")
    if row.get("source_captured_at") and not cutoff <= timestamp(row["source_captured_at"]) <= at:
        raise ValueError("The source forecast receipt must precede publication")
    members = {key: games[key] for key in sorted({leg["game_id"] for leg in legs})}
    starts = []
    for leg in legs:
        game = members[leg["game_id"]]
        scheduled = timestamp(game["tipoff_at"])
        if game.get("status", "scheduled") != "scheduled" or scheduled <= at or game.get("actual_tipoff_at"):
            raise ValueError("Forecasts may only be published before every listed game starts")
        if game.get("retrieved_at") and timestamp(game["retrieved_at"]) > at:
            raise ValueError("A future schedule receipt cannot support publication")
        if leg.get("team_id") and leg["team_id"] not in (game["home_team_id"], game["away_team_id"]):
            raise ValueError("The selected team does not match the scheduled game")
        if leg.get("tipoff_at") and timestamp(leg["tipoff_at"]) != scheduled:
            raise ValueError("The selection uses a different scheduled occurrence")
        if any(leg.get(field) and timestamp(leg[field]) > at for field in ("cutoff_at", "data_cutoff", "prediction_timestamp")):
            raise ValueError("A future condition receipt cannot support publication")
        leg["tipoff_at"] = _stamp(scheduled)
        starts.append(scheduled)
    for period in {leg["period"] for leg in legs}:
        scoped = [leg for leg in legs if leg["period"] == period]
        if len(scoped) > 1 and (issues := combination_issues(scoped, members)):
            raise ValueError(issues[0])
    marginals = [leg.get("probability") for leg in legs]
    if len(legs) > 1 and all(map(_probability, marginals)):
        if not max(0., sum(marginals) - len(legs) + 1) - 1e-9 <= probability <= min(marginals) + 1e-9:
            raise ValueError("The joint probability conflicts with its published marginal probabilities")
    lock = min(starts)
    day = lock.tz_convert(CENTRAL).date().isoformat()
    origin = row.get("publication_kind") or row.get("origin") or "statistical"
    analyst = str(row.get("analyst") or "statistical").strip() or "statistical"
    identity = _key((day, str(origin).casefold(), analyst.casefold(), _identity(legs)))[:32]
    quote = _match_quote(row.get("market_quote") or row.get("quote"), legs, members, at)
    forecast = row | {"candidate_id": row.get("id"), "id": identity, "legs": legs, "games": members,
                      "slate_date": day, "published_at": _stamp(at), "lock_at": _stamp(lock), "cutoff_at": _stamp(cutoff),
                      "publication_kind": origin, "analyst": analyst, "research": row.get("research") or {}, "market_quote": quote}
    forecast.pop("quote", None)
    return forecast | {"market_assessment": assess_price(forecast, quote, at=at)}


class DailyArchive:
    """Own daily research only. Publication payloads and receipts never update in place."""

    def __init__(self, root, environment="production", *, now=utc_now):
        if environment not in {"production", "simulation"}:
            raise ValueError("Unknown daily research environment")
        self.root, self.environment, self.now = Path(root), environment, now
        self.path = self.root / "phase65" / environment / "daily.sqlite3"

    @contextmanager
    def _write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            yield db

    def _read(self, query, args=()):
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
            if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='daily_forecasts'").fetchone():
                return []
            db.row_factory = sqlite3.Row
            return list(db.execute(query, args))

    def publish(self, games, forecasts, *, now=None):
        """Freeze eligible conditions at the current publication clock."""
        at = timestamp(self.now() if now is None else now)
        return self._publish(games, forecasts, at)

    def _publish(self, games, forecasts, at):
        originals = games.values() if isinstance(games, dict) and "game_id" not in games else games
        originals = (games,) if isinstance(games, dict) and "game_id" in games else originals
        scope = {str(game["game_id"]): dict(game) for game in originals}
        accepted, rejected = [], []
        for row in forecasts:
            try:
                accepted.append(_freeze(scope, row, at))
            except (KeyError, TypeError, ValueError) as error:
                rejected.append({"candidate_id": row.get("id"), "reason": str(error)})
        result = {"published": 0, "duplicates": 0, "excluded": rejected, "ids": []}
        if accepted:
            with self._write() as db:
                for forecast in accepted:
                    inserted = db.execute("INSERT OR IGNORE INTO daily_forecasts VALUES(?,?,?,?,?)",
                                          (forecast["id"], forecast["slate_date"], forecast["published_at"],
                                           forecast["lock_at"], _dump(forecast))).rowcount
                    if inserted:
                        result["published"] += 1
                        result["ids"].append(forecast["id"])
                        if quote := forecast["market_quote"]:
                            self._write_price(db, forecast["id"], quote)
                    else:
                        result["duplicates"] += 1
        return result

    def import_ai_publication(self, analysis_store, run_id):
        """Mirror an already frozen manual AI publication using its archived clocks."""
        game = analysis_store.get(run_id, events=False)
        publication = game.get("publication") if game else None
        if not publication:
            return {"published": 0, "duplicates": 0, "excluded": [], "ids": []}
        published = timestamp(publication["published_at"])
        if published > timestamp(self.now()):
            raise ValueError("The manual research publication is not yet visible")
        report = game.get("report") or {}
        forecasts = [row | {"publication_kind": "ai", "analysis_run_id": run_id,
                            "analyst": row.get("analyst") or "AI Research",
                            "model_version": row.get("model_version") or row.get("provenance", {}).get("model_version"),
                            "research": row.get("research") or {"summary": row.get("rationale"), "report": report,
                                                                  "expectations": publication.get("expectations", [])}}
                     for row in publication.get("forecasts", ())]
        return self._publish(publication["games"], forecasts, published)

    def _write_price(self, db, identity, quote):
        digest = _key(quote)
        return db.execute("INSERT OR IGNORE INTO daily_prices(forecast_id,receipt_id,observed_at,payload) VALUES(?,?,?,?)",
                          (identity, digest, quote["retrieved_at"], _dump(quote))).rowcount

    def save_manual_odds(self, forecast_id, *, sportsbook, american_odds=None, decimal_odds=None, now=None):
        at = timestamp(self.now() if now is None else now)
        record = self._read("SELECT payload FROM daily_forecasts WHERE id=? AND published_at<=?", (forecast_id, _stamp(at)))
        if not record:
            raise ValueError("Daily forecast not found")
        forecast = json.loads(record[0]["payload"])
        if at >= timestamp(forecast["lock_at"]):
            raise ValueError("Manual odds can only be recorded before the forecast locks")
        book = str(sportsbook or "").strip()
        if not book:
            raise ValueError("Enter the sportsbook printed on the price")
        price = validate_decimal(decimal_odds) if decimal_odds is not None else american_to_decimal(american_odds)
        american = decimal_to_american(price)
        if american_odds is not None and decimal_to_american(american_to_decimal(american_odds)) != american:
            raise ValueError("American and decimal odds disagree")
        quote = {"sportsbook": book, "provider": "manual", "source_kind": "manual", "verified_actual": False,
                 "decimal_odds": price, "american_odds": american, "implied_probability": 1 / price,
                 "retrieved_at": _stamp(at), "price_kind": "reported_quote", "legs": forecast["legs"],
                 "tipoffs": {g: game["tipoff_at"] for g, game in forecast["games"].items()}}
        with self._write() as db:
            self._write_price(db, forecast_id, quote)
        return quote

    def _forecasts(self, at, *, start=None, end=None):
        stamp = _stamp(at)
        filters, values = ["f.published_at<=?"], [stamp]
        for day, operator in ((start, ">="), (end, "<=")):
            if day is not None:
                filters.append(f"f.slate_date{operator}?")
                values.append(str(day)[:10])
        matched = self._read("""SELECT f.payload,g.payload AS grade FROM daily_forecasts f LEFT JOIN daily_grades g ON
                             g.sequence=(SELECT sequence FROM daily_grades WHERE forecast_id=f.id AND evaluated_at<=?
                                         ORDER BY evaluated_at DESC,sequence DESC LIMIT 1) WHERE """
                             + " AND ".join(filters) + " ORDER BY f.slate_date DESC,f.published_at,f.id", (stamp, *values))
        return [(json.loads(row["payload"]), json.loads(row["grade"]) if row["grade"] else None) for row in matched]

    def history(self, *, start=None, end=None, now=None):
        """Read forecasts and latest evidence left visible by an as-of clock."""
        at = timestamp(self.now() if now is None else now)
        matched = self._forecasts(at, start=start, end=end)
        if not matched:
            return []
        prices = defaultdict(list)
        for record in self._read("SELECT forecast_id,payload FROM daily_prices WHERE observed_at<=? ORDER BY observed_at,sequence",
                                 (_stamp(at),)):
            prices[record["forecast_id"]].append(json.loads(record["payload"]))
        return [forecast | {"status": grade["status"] if grade else "pending", "settlement": grade,
                            "odds": _price_history(forecast, prices[forecast["id"]], at, grade)} for forecast, grade in matched]

    def performance(self, *, start=None, end=None, now=None):
        from src.phase65.performance import summarize

        return summarize(self.history(start=start, end=end, now=now))

    def lessons(self, legs, *, now=None, limit=5):
        """Retrieve recent verified successes and misses for matching player or team markets."""
        if not 1 <= limit <= 30:
            raise ValueError("Request between 1 and 30 daily lessons")
        at = timestamp(self.now() if now is None else now)
        scope = {_lesson_scope(leg) for leg in legs}
        exact = {(_lesson_scope(leg), leg.get("operator"), leg.get("threshold")) for leg in legs}
        candidates = self._forecasts(at, start=(at - timedelta(days=120)).tz_convert(CENTRAL).date())
        outcomes = {"won": [], "lost": []}
        seen = set()
        matching = []
        for forecast, grade in candidates:
            if not grade:
                continue
            for leg, result in zip(forecast["legs"], grade["legs"], strict=True):
                status = result["status"]
                if status not in outcomes or _lesson_scope(leg) not in scope:
                    continue
                matching.append(((_lesson_scope(leg), leg.get("operator"), leg.get("threshold")) in exact, forecast, grade, leg, result))
        for _, forecast, grade, leg, result in sorted(matching, key=lambda item: item[0], reverse=True):
            key = leg["game_id"], _lesson_scope(leg), result.get("box_revision")
            if key in seen:
                continue
            seen.add(key)
            outcomes[result["status"]].append({"forecast_id": forecast["id"], "published_at": forecast["published_at"],
                                              "evaluated_at": grade["evaluated_at"], "leg": leg, "result": result,
                                              "review": grade.get("review"), "analyst": forecast["analyst"],
                                              "model_version": forecast["model_version"]})
        return [item for pair in zip_longest(outcomes["lost"], outcomes["won"]) for item in pair if item][:limit]


def _lesson_scope(leg):
    return (_period(leg), leg.get("market_type", "player_prop"), leg.get("stat"),
            leg.get("player_id") or leg.get("team_id"))


def _quote_key(quote):
    return quote.get("provider"), quote.get("sportsbook")


def _price_history(forecast, prices, at, grade=None):
    original = forecast.get("market_quote")
    clocks = (grade or {}).get("game_clocks", {})
    lock = min([timestamp(forecast["lock_at"]), *(timestamp(clock) for clock in clocks.values() if clock)])
    eligible = [quote for quote in prices if timestamp(quote["retrieved_at"]) < lock]
    verified = [quote for quote in eligible if quote["price_kind"] == "verified_quote"]
    comparison = [quote for quote in verified if not original or _quote_key(original) == _quote_key(quote)]
    current = closing_price = clv = expected = None
    if at < lock:
        live = [_match_quote(quote, forecast["legs"], forecast["games"], at) for quote in eligible]
        valid = [quote for quote in live if quote]
        current = next((quote for quote in reversed(valid) if quote["price_kind"] == "verified_quote"), None)
        current = current or (valid[-1] if valid else None)
    else:
        closing_price = next((quote for quote in reversed(comparison) if quote.get("is_closing") is True
                              or quote.get("quote_kind") == "closing"), None)
    if closing_price and original and original["price_kind"] == "verified_quote":
        clv = original["decimal_odds"] / closing_price["decimal_odds"] - 1
    if current:
        expected = assess_price(forecast, current, at=at).get("expected_unit_return")
    else:
        expected = (forecast.get("market_assessment") or {}).get("expected_unit_return")
    return {"original": original, "current": current, "closing": closing_price, "clv": clv,
            "closing_line_value": clv, "last_verified_pregame": comparison[-1] if comparison else None,
            "expected_unit_return": expected, "reported": next((quote for quote in reversed(eligible)
                if quote["price_kind"] == "reported_quote"), None), "snapshots": eligible}


def _cached_prices(store, matched, at):
    """Import exact existing NBA price receipts. Period prices never inherit full-game quotes."""
    after = _stamp(at - timedelta(days=3))
    active = [row for row, _ in matched if row["lock_at"] >= after and
              all(leg["period"] == "full_game" for leg in row["legs"])]
    if not active:
        return 0
    slate = SlateOddsStore(store.root, environment=store.environment)
    player_store = MarketStore(store.root, environment=store.environment, initialize=False)
    indexed = defaultdict(list)
    for forecast in active:
        indexed[quote_expression(forecast["legs"])].append(forecast)
    offers = defaultdict(list)
    if slate.path.is_file():
        with closing(sqlite3.connect(slate.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='slate_odds'").fetchone():
                for expression, payload in db.execute("SELECT expression,quote FROM slate_odds WHERE observed>=? AND observed<=?",
                                                       (after, _stamp(at))):
                    if expression in indexed:
                        offers[expression].append(json.loads(payload))
    singles = {(leg["game_id"], leg["player_id"]) for forecast in active for leg in forecast["legs"]
               if leg.get("player_id") is not None}
    for game, player in singles:
        for incoming in player_store.quotes(game, player, cutoff=at, latest_only=False):
            if incoming.get("source_kind") != "provider" or incoming.get("verified_actual") is not True:
                continue
            quote = player_market_quote(incoming)
            if (identity := quote_expression(quote["legs"])) in indexed:
                quote["tipoffs"] = {game: quote.get("tipoff_at") or quote.get("provider_tipoff_at")}
                offers[identity].append(quote)
    entries = []
    for identity, forecasts in indexed.items():
        for forecast in forecasts:
            for quote in offers.get(identity, ()):
                if not quote.get("retrieved_at"):
                    continue
                seen = timestamp(quote["retrieved_at"])
                if seen < timestamp(forecast["published_at"]) or seen >= timestamp(forecast["lock_at"]):
                    continue
                exact = _match_quote(quote, forecast["legs"], forecast["games"], seen)
                if exact and exact["price_kind"] == "verified_quote":
                    entries.append((forecast["id"], exact))
    if not entries:
        return 0
    with store._write() as db:
        return sum(store._write_price(db, identity, quote) for identity, quote in entries)


def _period_result(leg, game, labels):
    parsed = SlateLeg.parse(leg)
    period = leg["period"]
    person = game["players"].get(leg.get("player_id"))
    if parsed.market_type == "player_prop":
        if not person or leg.get("team_id") and person.get("team_id") != leg["team_id"]:
            return {"status": "pending", "reason": "verified_player_box_unavailable"}
        if person.get("played") is False:
            return {"status": "void", "reason": "verified_nonparticipation"}
        row = labels.get((period, parsed.stat, parsed.player_id))
    elif parsed.market_type == "game_total":
        row = labels.get((period, "game_total", 0))
    else:
        row = labels.get((period, "team_total", parsed.team_id))
    if row is None:
        return {"status": "pending", "reason": "verified_period_result_unavailable"}
    actual = row["actual"]
    if parsed.market_type in {"spread", "moneyline"}:
        other = next(team for team in (game["schedule"]["home_team_id"], game["schedule"]["away_team_id"]) if team != parsed.team_id)
        opposing = labels.get((period, "team_total", other))
        if opposing is None:
            return {"status": "pending", "reason": "verified_period_result_unavailable"}
        actual -= opposing["actual"]
        if parsed.market_type == "moneyline" and actual == 0:
            return {"status": "pending", "reason": "period_moneyline_tie_rule_unavailable", "actual_value": 0}
    win, push = parsed.masks(actual)
    return {"status": "won" if win else "push" if push else "lost", "actual_value": actual,
            "event_revision": row["event_revision"], "observed_at": row["available_at"]}


def _grade_leg(leg, original, at, schedule, version, boxes, derived, labels, previous):
    if previous.get("reason") in SCHEDULE_VOIDS:
        return previous
    game = _observed_game(original, at, schedule, version, boxes, derived)
    if game["status"] != "final":
        return game
    if leg["period"] == "full_game":
        result = _result(SlateLeg.parse(leg), game["players"], game["score"], game["schedule"])
    else:
        result = _period_result(leg, game, labels)
    return {"box_revision": game["box_revision"], "observed_at": game["observed_at"],
            "final_score": list(game["score"])} | result


def _overall(legs):
    statuses = {leg["status"] for leg in legs}
    if "pending" in statuses:
        return "pending"
    if "lost" in statuses:
        return "lost"
    if "push" in statuses:
        return "push"
    if "void" in statuses:
        return "void"
    return "won"


def _review(forecast, graded, games):
    evidence = forecast.get("research") or {}
    expectations = [dict(row) for row in evidence.get("expectations", ()) if isinstance(row, dict) and row.get("game_id") in games]
    known = {(item.get("game_id"), item.get("player_id"), item.get("metric")) for item in expectations}
    for condition in evidence.get("conditions", ()):
        leg, context = condition.get("leg") or {}, condition.get("context") or {}
        gid, player = leg.get("game_id"), leg.get("player_id")
        if gid not in games or player is None:
            continue
        projected = condition.get("expected") or {}
        estimated_time = projected.get("minutes") or {}
        if not estimated_time:
            estimated_time = {"mean": context.get("expected_minutes", context.get("recent_minutes_mean_10")),
                              "source": "published_playing_time_reference"}
        for metric, estimate in {"minutes": estimated_time, **(projected.get("opportunities") or {})}.items():
            if (gid, player, metric) in known or not isinstance(estimate, dict) or not _number(estimate.get("mean")):
                continue
            low, high = estimate.get("p10"), estimate.get("p90")
            bounds = [low, high] if _number(low) and _number(high) and low <= high else None
            expectations.append({"subject": "player", "metric": metric, "expected": estimate["mean"], "interval": bounds,
                                 "game_id": gid, "player_id": player, "team_id": leg.get("team_id"),
                                 "source": estimate.get("source") or "published_daily_opportunity_estimate",
                                 "evidence_kind": "saved_player_projection"})
            known.add((gid, player, metric))
    measurements = []
    for item in expectations:
        eligible = (GAME_METRICS if item.get("subject") == "game" else FIELDS if
                    item.get("evidence_kind") == "experimental_derived_projection" else PLAYER_STATS)
        if item.get("metric") in eligible and _number(item.get("expected")) and item.get("subject") in {"player", "game"}:
            entry = {"evidence_kind": "saved_player_projection", "player_id": None} | item
            measurements.append(_measurement(entry, games[item["game_id"]]))
    conditions = [{"leg_id": leg["leg_id"], "status": result["status"], "actual": result.get("actual_value"),
                   "reason": result.get("reason"), "scope": "one verified result"}
                  for leg, result in zip(forecast["legs"], graded, strict=True)]
    for index, recorded in enumerate(evidence.get("conditions", ())[:len(conditions)]):
        observed = conditions[index]
        if observed["status"] not in {"won", "lost"}:
            continue
        trend = recorded.get("evidence") or {}
        for name, keys in (("recent_history", ("last_10",)), ("matchup_history", ("same_opponent", "comparable_matchups"))):
            candidates = {item["key"]: item for item in trend.get("splits", ())
                          if item.get("n", 0) >= 8 and _number(item.get("rate")) and item["rate"] != .5}
            sample = next((candidates[key] for key in keys if key in candidates), None)
            if sample:
                observed[name] = {"hits": sample["hits"], "n": sample["n"], "source": sample["key"],
                                  "matches_recorded_majority": (sample["rate"] > .5) == (observed["status"] == "won")}
    return {"conditions": conditions, "measurements": measurements,
            "verified_measurements": sum(item["status"] == "verified" for item in measurements),
            "evidence_limit": "One result tests the frozen condition and measured projections. It does not establish the cause or a recurring trend."}


def refresh_settlements(settings, view, now=None):
    """Settle daily research through exact local box and play-by-play receipts."""
    at = timestamp(now or utc_now())
    store = DailyArchive(settings.phase1.root, settings.environment)
    matched = store._forecasts(at)
    if not matched:
        return {"forecasts": 0, "updated": 0, "prices": 0, "external_requests": 0}
    try:
        prices = _cached_prices(store, matched, at)
    except (sqlite3.Error, KeyError, TypeError, ValueError) as error:
        LOG.warning("Could not read exact daily price receipts: %s", error)
        prices = 0
    ids = {key for forecast, _ in matched for key in forecast["games"]}
    schedules = {str(row["game_id"]): row for row in _visible(view, "games", ids, at)}
    versions = {str(row["game_id"]): row for row in _visible(view, "box_versions", ids, at)}
    period_games = {leg["game_id"] for forecast, _ in matched for leg in forecast["legs"] if leg["period"] != "full_game"}
    final_games = {gid for gid in versions if (schedules.get(gid) or {}).get("status") == "final"}
    events, lineage = {}, {}
    if period_games & final_games:
        try:
            attempts = read_advanced(view, "events", cutoff=at)
        except (KeyError, TypeError, ValueError) as error:
            LOG.warning("Daily period evidence is incomplete: %s", error)
            attempts = None
        if attempts is not None and not attempts.empty:
            for gid, game in attempts.loc[attempts.game_id.isin(period_games & final_games)].groupby("game_id", sort=False):
                events[gid] = rows(game)
                lineage[gid] = events[gid][0]["revision"], events[gid][0]["retrieved_at"]
    from src.phase45.store import CHECKS

    exposed = {row["game_id"] for forecast, _ in matched for row in (forecast.get("research") or {}).get("expectations", ())
               if row.get("evidence_kind") == "experimental_derived_projection"}
    advanced = {str(row["game_id"]): row.get("batch_id") for row in _visible(view, CHECKS, exposed & final_games, at,
                                                                     time="derived_at")} if exposed else {}
    todo = []
    for forecast, previous in matched:
        period_ids = {leg["game_id"] for leg in forecast["legs"] if leg["period"] != "full_game"}
        derived_ids = {row["game_id"] for row in (forecast.get("research") or {}).get("expectations", ())
                       if row.get("evidence_kind") == "experimental_derived_projection"}
        source = _key({gid: ([schedules.get(gid, {}).get(key) for key in
                             ("status", "tipoff_at", "actual_tipoff_at", "completed_at", "home_team_id", "away_team_id")],
                            [versions.get(gid, {}).get(key) for key in ("revision", "retrieved_at")],
                            lineage.get(gid) if gid in period_ids else None,
                            advanced.get(gid) if gid in derived_ids else None) for gid in forecast["games"]})
        if source != (previous or {}).get("source_revision") and any(gid in schedules for gid in forecast["games"]):
            todo.append((forecast, previous or {}, source))
    if not todo:
        return {"forecasts": len(matched), "updated": 0, "prices": prices, "external_requests": 0}
    updated_games = {gid for forecast, _, _ in todo for gid in forecast["games"]}
    boxes, derived = _outcomes(view, {gid: versions[gid] for gid in updated_games & final_games}, at,
                               include_derived=bool(exposed & updated_games))
    periods = {}
    for gid in updated_games & events.keys():
        game_boxes = {name: member.get(gid, []) for name, member in boxes.items()}
        try:
            labels, _ = game_period_outcomes(schedules[gid], versions[gid], game_boxes, events[gid], extended=True)
        except (KeyError, TypeError, ValueError) as error:
            LOG.warning("Daily period result for %s could not be verified: %s", gid, error)
            labels = []
        periods[gid] = {(row["period"], row["market"], row["subject_id"]): row for row in labels}
    receipts = []
    for forecast, previous, source in todo:
        published = timestamp(forecast["published_at"])
        grades = dict(zip((leg["leg_id"] for leg in forecast["legs"]), previous.get("legs", ())))
        pieces = [_grade_leg(leg, forecast["games"][leg["game_id"]], published, schedules.get(leg["game_id"]),
                             versions.get(leg["game_id"]), boxes, derived, periods.get(leg["game_id"], {}),
                             grades.get(leg["leg_id"], {})) for leg in forecast["legs"]]
        status = _overall(pieces)
        observed = {gid: _observed_game(game, published, schedules.get(gid), versions.get(gid), boxes, derived)
                    for gid, game in forecast["games"].items()}
        review = _review(forecast, pieces, observed) if status != "pending" else None
        evaluated = _stamp(at)
        grade = {"status": status, "legs": pieces, "review": review, "source_revision": source, "evaluated_at": evaluated,
                 "game_clocks": {gid: (schedules.get(gid) or {}).get("actual_tipoff_at") for gid in forecast["games"]}}
        receipts.append((forecast["id"], source, evaluated, _dump(grade)))
    with store._write() as db:
        changed = db.executemany("INSERT OR IGNORE INTO daily_grades(forecast_id,revision,evaluated_at,payload) VALUES(?,?,?,?)",
                                 receipts).rowcount
    return {"forecasts": len(matched), "updated": changed, "prices": prices, "external_requests": 0}
