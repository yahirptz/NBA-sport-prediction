"""Scan date-scoped cached forecast sources and rank reproducible paper evidence."""

from collections import defaultdict
from datetime import date
from math import ceil, floor, isfinite
from numbers import Real

from src.phase1.pipeline import rows
from src.phase1.storage import ParquetStore, latest, timestamp, utc_now
from src.phase2.ledger import Ledger
from src.phase4.markets import MarketStore
from src.phase42.config import IntelligenceSettings
from src.phase42.ledger import SlateLedger
from src.phase42.markets import SlateOddsStore, quote_expression
from src.phase42.service import IntelligenceStore
from src.phase42.slate import SlateLeg, combination_issues
from src.phase43.context import _observed_before
from src.phase43.odds import assess_price, player_market_quote, quote_state


FULL = "full_game"
MIN_GAMES = 10
STANDARD_MARKETS = {"pts", "reb", "ast"}
PERIOD_SOURCE = {"q1", "h1"}
PRODUCTION = "validated_production"
INELIGIBLE = {"out", "confirmed_unavailable", "inactive", "unavailable"}
STALE = {"stale_roster", "stale_player_history", "stale_schedule"}
METHOD = "daily-statistical-research-v1"


def _probability(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and 0 <= value <= 1


def selected_games(settings, day, *, now=None, view=None):
    day = date.fromisoformat(str(day)[:10]).isoformat()
    at = timestamp(now or utc_now())
    source = view if view is not None else ParquetStore(settings.phase1.root).view()
    frame = source.read("games")
    if frame.empty:
        return []
    known = _observed_before(frame, at, ("retrieved_at",), ("published_at",))
    if known.empty:
        return []
    schedule = latest(known, ["game_id"])
    zone = settings.phase1.timezone
    result = [row for row in rows(schedule) if row.get("tipoff_at") and timestamp(row["tipoff_at"]).tz_convert(zone).date().isoformat() == day]
    return sorted(result, key=lambda row: (timestamp(row["tipoff_at"]), str(row["game_id"])))


def pregame(game, cutoff):
    return (game.get("status") == "scheduled" and not game.get("actual_tipoff_at")
            and game.get("tipoff_at") and cutoff < timestamp(game["tipoff_at"]))


def condition_key(leg):
    identity = SlateLeg.parse(leg).leg_id
    return f'{leg.get("period") or FULL}:{identity}'


def forecast_key(legs):
    return tuple(sorted(condition_key(leg) for leg in legs))


def _team_name(game, team_id):
    return next((game.get(f"{side}_team") for side in ("home", "away") if game[f"{side}_team_id"] == team_id), None)


def _leg(game, row, *, period=FULL):
    game_id = str(game["game_id"])
    condition = SlateLeg.parse({"game_id": game_id, "market_type": row.get("market_type", "player_prop"),
        "team_id": row.get("team_id"), "player_id": row.get("player_id"), "stat": row.get("stat", row.get("target")),
        "threshold": row["threshold"], "operator": row["operator"]})
    opponent = row.get("opponent_id")
    if opponent is None and condition.team_id:
        opponent = game["away_team_id"] if condition.team_id == game["home_team_id"] else game["home_team_id"]
    return condition.to_dict() | {"period": period, "player_name": row.get("player_name"), "team": _team_name(game, condition.team_id),
        "opponent": _team_name(game, opponent), "opponent_id": opponent, "tipoff_at": game["tipoff_at"],
        "home_team": game.get("home_team"), "away_team": game.get("away_team"),
        "historical_support": row.get("historical_support", row.get("historical_appearances")),
        "availability": row.get("availability"), "lineup_status": (row.get("context_features") or {}).get("lineup_status"),
        "probability": row.get("probability"), "push_probability": row.get("push_probability"),
        "validation_status": row.get("validation_status"), "model_version": row.get("model_version")}


def _context(player):
    context = player.get("context_features") or {}
    return {key: context[key] for key in ("lineup_status", "expected_starter", "lineup_source", "lineup_published_at",
        "confirmed_unavailable_teammate_ids", "workload_evidence", "recent_minutes_mean_10", "recent_start_fraction",
        "opponent_points_allowed_10", "days_rest", "back_to_back") if key in context} | {
        "availability": player.get("availability"), "injury_status": player.get("injury_status"),
        "warnings": player.get("data_warnings", ()), "historical_appearances": player.get("historical_appearances")}


def _candidate(legs, probability, cutoff, version, *, status, method, contexts=None, push=None, interval=None,
               quote=None, assumptions=(), evidence=None, captured_at=None):
    identity = "|".join(forecast_key(legs))
    return {"id": identity, "legs": legs, "probability": float(probability), "push_probability": push,
            "cutoff_at": timestamp(cutoff).isoformat(), "source_captured_at": timestamp(captured_at or cutoff).isoformat(),
            "model_version": version, "validation_status": status, "analyst": "Statistical engine",
            "publication_kind": "statistical", "research": {"headline": "Daily statistical research", "method": method,
                "conditions": [{"leg": leg, "context": context} for leg, context in zip(legs, contexts or [{}] * len(legs), strict=True)],
                "limitations": list(assumptions), "probability_interval": interval, "source_evidence": evidence or {}},
            "market_quote": quote, "mc_interval": interval}


def _official(row, game):
    if (row.get("kind") != "model" or row.get("eligibility") != "eligible"
            or row.get("availability") in INELIGIBLE or not _probability(row.get("probability"))
            or (row.get("historical_appearances") or 0) < MIN_GAMES or not row.get("model_version")
            or STALE.intersection(row.get("data_warnings") or ())):
        return None
    probability, operator, line = float(row["probability"]), row["operator"], row["threshold"]
    # The production classifiers are inclusive binary events, so the complement is exact.
    if probability < .5:
        if operator not in {">=", "<="}:
            return None
        operator, line = ("<=", ceil(line) - 1) if operator == ">=" else (">=", floor(line) + 1)
        probability = 1 - probability
    leg = _leg(game, row | {"operator": operator, "threshold": line, "probability": probability,
                           "push_probability": 0., "validation_status": PRODUCTION})
    return _candidate([leg], probability, row["cutoff_at"], row["model_version"], status=PRODUCTION,
                      method="Saved production classifier", contexts=[_context(row)], push=0., captured_at=row["created_at"],
                      assumptions=("Conditional on player participation.",))


def _upcoming_input(ledger, game, at):
    start = timestamp(game["tipoff_at"])
    snapshots = ledger.snapshots(game["game_id"])
    safe = [row for row in snapshots if timestamp(row["cutoff_at"]) <= timestamp(row["created_at"]) <= at < start
            and timestamp(row["scheduled_tipoff_at"]) == start]
    if not safe:
        return [], [], None
    snapshot = max(safe, key=lambda row: (row["official"], timestamp(row["created_at"]), row["id"]))
    return (ledger.snapshot_players(game["game_id"], snapshot_id=snapshot["id"]),
            ledger.predictions(game["game_id"], snapshot_id=snapshot["id"]), snapshot)


def _period_candidates(game, roster, snapshot, bank):
    from src.phase64.periods import VARIANT, forecast_rows

    if not snapshot or not bank:
        return []
    by_id = {row["player_id"]: row for row in roster if row.get("eligibility") == "eligible"
             and not STALE.intersection(row.get("data_warnings") or ())}
    forecasts = forecast_rows(bank, game, roster, cutoff=snapshot["cutoff_at"], subjects=set(by_id))
    result = []
    for row in forecasts:
        player = by_id[row["subject_id"]]
        variant = row["variants"][VARIANT]
        if row["period"] not in PERIOD_SOURCE or (row.get("subject_history") or 0) < MIN_GAMES:
            continue
        probability = variant["probability"]
        operator, line = (">=", row["threshold"]) if probability >= .5 else ("<=", ceil(row["threshold"]) - 1)
        probability = max(probability, 1 - probability)
        values = player | {"operator": operator, "threshold": line, "stat": row["market"],
                            "probability": probability, "model_version": variant["version"], "push_probability": 0.,
                            "historical_support": row["subject_history"], "validation_status": "experimental"}
        leg = _leg(game, values, period=row["period"])
        result.append(_candidate([leg], probability, row["production_cutoff"], variant["version"], status="experimental",
                      method="V6.4 period-specific specialist", push=0., captured_at=snapshot["created_at"],
                      contexts=[_context(player) | {"period_evidence": row["information"]}],
                      assumptions=("Period forecasts are experimental and conditional on participation.",)))
    return result


def _supported_saved(row, games, roster, at, *, combined=False):
    if (not _probability(row.get("probability")) or not row.get("model_version") or not row.get("cutoff_at")
            or not row.get("legs")):
        return None
    at_source = timestamp(row.get("created_at") or row.get("saved_at") or row["cutoff_at"])
    cutoff = timestamp(row["cutoff_at"])
    if cutoff > at_source or at_source > at:
        return None
    entries, contexts = [], []
    for source in row["legs"]:
        game = games.get(str(source["game_id"]))
        if not game or not pregame(game, at) or source.get("tipoff_at") and timestamp(source["tipoff_at"]) != timestamp(game["tipoff_at"]):
            return None
        player = roster.get((str(source["game_id"]), source.get("player_id")), {})
        if source.get("player_id") and (not player or player.get("eligibility") != "eligible"
                or player.get("availability") in INELIGIBLE or STALE.intersection(player.get("data_warnings") or ())
                or (source.get("historical_support") or 0) < MIN_GAMES):
            return None
        entries.append(_leg(game, player | source))
        contexts.append(_context(player))
    if combined and (len(entries) not in {2, 3} or combination_issues([SlateLeg.parse(leg) for leg in entries], games)):
        return None
    limitations = list(row.get("assumptions") or ())
    if combined:
        limitations += ["Saved joint research model. Cross-game independence remains an approximation." if row.get("independence")
                        else "Saved joint research model."]
    evidence = {key: row[key] for key in ("input_snapshots", "per_game", "cross_game_dependence_bounds", "selection_review") if key in row}
    return _candidate(entries, row["probability"], cutoff, row["model_version"], status=row.get("validation_status", "experimental"),
                      method="Saved correlated slate forecast" if combined else "Saved statistical alternative or team forecast",
                      contexts=contexts, push=row.get("push_probability"), interval=row.get("mc_interval"),
                      quote=row.get("market_quote"), assumptions=limitations, evidence=evidence, captured_at=at_source)


def _team_candidates(store, game, at):
    from src.phase42.models import TeamForecast
    from src.phase42.service import _team_legs
    from src.phase42.slate import team_value

    record = store.current(game)
    if not record or not record.get("team_forecast"):
        return []
    cutoff, captured = timestamp(record["cutoff_at"]), timestamp(record["created_at"])
    if not cutoff <= captured <= at:
        return []
    model = TeamForecast.from_snapshot(record["team_forecast"])
    if model.support < MIN_GAMES:
        return []
    scores = model.simulate(2048)
    result = []
    for leg in _team_legs(record):
        value = team_value(leg, scores[:, 0], scores[:, 1], game["home_team_id"], game["away_team_id"])
        wins, pushes = leg.masks(value)
        probability, push = float(wins.mean()), float(pushes.mean())
        if probability < .5:
            continue
        saved = _leg(game, leg.to_dict() | {"probability": probability, "push_probability": push,
                                          "model_version": model.version, "validation_status": model.validation_status})
        result.append(_candidate([saved], probability, cutoff, model.version, status=model.validation_status,
                     method="Saved team score distribution", push=push, captured_at=captured,
                     evidence={"team_model_games": model.support, "projected_scores": list(model.mean_scores),
                               "team_forecast_snapshot": record["snapshot_id"]},
                     assumptions=("Alternative lines are statistical conditions. A sportsbook price must match the exact line.",)))
    return result


def _quote_index(root, environment, games, at, max_age):
    slate = SlateOddsStore(root, environment=environment)
    players = MarketStore(root, environment=environment, initialize=False)
    offers = slate.available(games.values(), at, lengths=(1, 2, 3), max_age_minutes=max_age, limit=1800)
    for game_id, game in games.items():
        for raw in players.quotes(game_id=game_id, cutoff=at):
            quote = player_market_quote(raw)
            if not players.quote_issue(raw, at, max_age):
                offers.append(quote)
    result = defaultdict(list)
    for quote in offers:
        try:
            key = quote_expression(quote["legs"])
            tips = {str(leg["game_id"]): games[str(leg["game_id"])]["tipoff_at"] for leg in quote["legs"]}
            if quote_state(quote, at, max_age_minutes=max_age, tipoffs=tips) == "current":
                result[key].append(quote)
        except (KeyError, TypeError, ValueError):
            continue
    return result


def _price(candidate, quotes, at, max_age):
    legs = candidate["legs"]
    if any(leg["period"] != FULL for leg in legs):
        return candidate | {"market_quote": None}
    key = quote_expression(legs)
    existing = candidate.get("market_quote")
    possible = list(quotes.get(key, ()))
    if existing and existing.get("legs") and key == quote_expression(existing["legs"]):
        possible.append(existing)
    tips = {leg["game_id"]: leg["tipoff_at"] for leg in legs}
    verified = [q for q in possible if quote_state(q, at, max_age_minutes=max_age, tipoffs=tips) == "current"]
    quote = max(verified, key=lambda q: (q["decimal_odds"], timestamp(q["retrieved_at"])), default=None)
    assessment = assess_price(candidate, quote, at=at, max_age_minutes=max_age)
    return candidate | {"market_quote": quote, "market_assessment": assessment}


def _featured(candidates):
    categories, picked = set(), []
    for candidate in candidates:
        legs = candidate["legs"]
        first = legs[0]
        if len(legs) > 1:
            group = ("parlay", len(legs), tuple(sorted({leg["game_id"] for leg in legs})))
        else:
            group = (first["game_id"], first["period"], first["stat"] or first["market_type"])
        featured = group not in categories and candidate["probability"] >= (.55 if len(legs) == 1 else .15)
        if featured:
            categories.add(group)
        picked.append(candidate | {"featured": featured})
    return picked


def _mixed_game(game, people, snapshot, official, periods, opportunity):
    if not snapshot or not periods or not official or not opportunity.get("simulation"):
        return []
    import numpy as np

    from src.phase2.targets import OPERATORS
    from src.phase63.minutes import minutes_context
    from src.phase63.opportunity import simulate_game
    from src.phase63.pregame import _usable, simulation_roster

    cutoff = snapshot["cutoff_at"]
    if not _usable(opportunity, timestamp(cutoff), str(game["game_date"])[:10]):
        return []
    minutes = minutes_context(opportunity["minutes"], game, people, cutoff=cutoff)
    inputs, expected = simulation_roster(people, minutes)
    result = simulate_game(inputs, game, opportunity["simulation"], samples=768, minute_overrides=expected, summarize=False)
    if result is None or not result.period_evidence:
        return []
    first = sorted((row for row in periods if row["legs"][0]["period"] == "q1" and row["probability"] >= .55),
                   key=lambda row: (-row["probability"], row["id"]))
    later = sorted((row for row in official if row["probability"] >= .55), key=lambda row: (-row["probability"], row["id"]))
    for leader in first[:4]:
        picked = [leader]
        used = {leader["legs"][0]["player_id"]}
        for row in later:
            subject = row["legs"][0]["player_id"]
            if subject in used:
                continue
            used.add(subject)
            picked.append(row)
            if len(picked) == 3:
                break
        family = []
        for row in picked:
            leg = row["legs"][0]
            draws = result.draws(leg["period"], leg["stat"], leg["player_id"])
            if draws is None:
                break
            mask = OPERATORS[leg["operator"]](draws, leg["threshold"])
            family.append((leg | {"probability": (float(mask.sum()) + .5) / (len(mask) + 1),
                                  "model_version": result.version, "validation_status": "experimental"}, mask,
                           row["research"]["conditions"][0]["context"]))
        alternatives = []
        for length in (2, 3):
            if len(family) < length:
                continue
            legs, masks, contexts = zip(*family[:length], strict=True)
            wins = np.logical_and.reduce(masks)
            probability = (float(wins.sum()) + .5) / (len(wins) + 1)
            if not .15 <= probability <= .8:
                continue
            radius = 1.96 * (probability * (1 - probability) / len(wins)) ** .5
            alternatives.append(_candidate(list(legs), probability, cutoff, result.version, status="experimental",
                method="Aligned V6.3 game simulation", contexts=list(contexts), push=0.,
                interval=[max(0., probability - radius), min(1., probability + radius)], captured_at=snapshot["created_at"],
                assumptions=("Shared pace, scoring and allocation preserve dependencies across periods in the same game.",
                             "The interval covers simulation sampling. Model error can be larger.",
                             "Research forecast conditional on participation and modeled regulation."),
                evidence={"simulation_draws": len(wins), "independence": float(np.prod([leg["probability"] for leg in legs]))}))
        if alternatives:
            return alternatives
    return []


def scan(settings, day, *, now=None, view=None):
    """Inspect all scheduled games on a date with no network or writes."""
    at = timestamp(now or utc_now())
    day = date.fromisoformat(str(day)[:10]).isoformat()
    root, environment = settings.phase1.root, settings.environment
    view = view if view is not None else ParquetStore(root).view()
    schedule = selected_games(settings, day, now=at, view=view)
    games = {str(game["game_id"]): game for game in schedule if pregame(game, at)}
    config = IntelligenceSettings.load(settings.intelligence_config)
    ledger, slate = Ledger(root, environment=environment), SlateLedger(root, environment=environment)
    from src.phase63.pregame import read_bank as read_opportunity
    from src.phase64.pregame import read_bank

    bank = read_bank(root, environment).get("periods") or {}
    opportunity = read_opportunity(root, environment) if games and bank else {}
    intelligence = IntelligenceStore(root, environment)
    roster, scan_games, candidates = {}, [], []
    for game_id, game in games.items():
        people, forecasts, snapshot = _upcoming_input(ledger, game, at)
        for row in people:
            roster[(game_id, row["player_id"])] = row
        official = [candidate for row in forecasts if (candidate := _official(row, game)) is not None]
        periods = _period_candidates(game, people, snapshot, bank)
        alternative = [candidate for row in slate.records(game_id=game_id, mode="individual", limit=1200)
                       if (candidate := _supported_saved(row, games, roster, at)) is not None]
        if not any(row["legs"][0]["market_type"] != "player_prop" for row in alternative):
            alternative.extend(_team_candidates(intelligence, game, at))
        candidates.extend([*official, *periods, *alternative, *_mixed_game(game, people, snapshot, official, periods, opportunity)])
        scan_games.append({"game_id": game_id, "players": len(people),
                           "eligible_players": sum(row.get("eligibility") == "eligible" for row in people),
                           "saved_source": bool(snapshot), "snapshot_id": snapshot["id"] if snapshot else None,
                           "conditions": len(official) + len(periods) + len(alternative)})
    feed = intelligence.slate()
    if feed.get("day") == day and feed.get("at") and timestamp(feed["at"]) <= at:
        for item in (*feed.get("candidates", ()), *feed.get("market_candidates", ())):
            if candidate := _supported_saved(item | {"saved_at": feed["at"]}, games, roster, at, combined=True):
                candidates.append(candidate)
    quotes = _quote_index(root, environment, games, at, config.quote_max_age_minutes)
    candidates = [_price(candidate, quotes, at, config.quote_max_age_minutes) for candidate in candidates]
    # Keep the validated, exact production estimate ahead of a simulation for the same condition.
    candidates.sort(key=lambda row: (row["validation_status"] == PRODUCTION, bool(row["market_quote"]), row["probability"]), reverse=True)
    selected = {row["id"]: row for row in reversed(candidates)}
    unique = [row for row in candidates if selected.get(row["id"]) is row]
    return {"date": day, "as_of": at.isoformat(), "games": schedule, "candidates": _featured(unique),
            "coverage": {"scheduled": len(schedule), "upcoming": len(games), "scanned": scan_games,
                         "eligible_players": sum(row["eligible_players"] for row in scan_games), "conditions": len(unique)},
            "external_requests": 0}


def start_research(settings, day, *, service_config, research_config="phase5.toml", now=None, mode="deep"):
    from src.phase5.runner import start_background
    from src.phase5.settings import ResearchSettings, research_request

    at = timestamp(now or utc_now())
    games = selected_games(settings, day, now=at)
    selected = [str(game["game_id"]) for game in games if pregame(game, at)]
    if not selected:
        raise ValueError("There are no upcoming verified games for that date.")
    config = ResearchSettings.load(research_config)
    request = research_request(mode, config.preferred_model, game_ids=selected, refresh=False, register=True, daily_research=True)
    return start_background(settings, request, service_config=service_config, research_config=research_config)
