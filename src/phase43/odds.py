"""Price evidence and settlement-aware comparisons for local paper research."""
from datetime import timedelta
from math import prod

from src.phase1.storage import timestamp, utc_now
from src.phase4.market_pricing import (
    american_to_decimal, decimal_to_american, fair_decimal_odds, implied_probability,
    theoretical_ev, validate_decimal,
)
from src.phase42.slate import SlateLeg

DEFAULT_QUOTE_AGE = 20


def _identity(legs):
    return sorted(SlateLeg.parse(leg).leg_id for leg in legs)


def _quoted_decimal(quote):
    if quote.get("decimal_odds") is None:
        return american_to_decimal(quote.get("american_odds"))
    decimal = validate_decimal(quote["decimal_odds"])
    if quote.get("american_odds") is not None:
        supplied = american_to_decimal(quote["american_odds"])
        if decimal_to_american(decimal) != decimal_to_american(supplied) and abs(decimal - supplied) > .005000001:
            raise ValueError("Decimal and American odds disagree")
    return decimal


def _tipoffs(quote):
    values = quote.get("tipoffs") or {}
    if not values and quote.get("tipoff_at") and quote.get("game_id"):
        values = {str(quote["game_id"]): quote["tipoff_at"]}
    return {str(game_id): timestamp(at) for game_id, at in values.items()}


def player_market_quote(quote):
    """Adapt stored Phase 4 player-market rows to exact slate condition identities."""
    identity = {"game_id": str(quote["game_id"]), "market_type": "player_prop", "player_id": quote["player_id"],
                "team_id": quote.get("team_id")}
    return quote | {"legs": [identity | leg for leg in quote["legs"]],
                    "settlement_terms_verified": bool((quote.get("settlement_rules") or {}).get("rule_id"))}


def quote_state(quote, at, *, max_age_minutes=DEFAULT_QUOTE_AGE, tipoffs=None):
    """Check the original publication, receipt, expiration, and game occurrence."""
    if not quote:
        return "unavailable"
    if quote.get("source_kind") == "simulation":
        return "simulated"
    if quote.get("status", "active") not in {"active", "open", "available"}:
        return "inactive"
    at = timestamp(at)
    window = timedelta(minutes=max_age_minutes)
    if window < timedelta(0):
        raise ValueError("Quote freshness must be nonnegative")
    try:
        _quoted_decimal(quote)
        observed = timestamp(quote["retrieved_at"])
        published = timestamp(quote["published_at"]) if quote.get("published_at") else None
        expiry = timestamp(quote["expires_at"]) if quote.get("expires_at") else None
        provider_start = timestamp(quote["provider_tipoff_at"]) if quote.get("provider_tipoff_at") else None
        starts = _tipoffs(quote)
        if tipoffs and any(starts.get(str(game_id)) != timestamp(tip) for game_id, tip in tipoffs.items()):
            return "different_game_occurrence"
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return "invalid"
    if observed > at or published is not None and published > observed:
        return "unavailable"
    closing = [moment for moment in (min(starts.values()) if starts else None, expiry, provider_start) if moment is not None]
    if closing and min(closing) <= at:
        return "closed"
    if at - (published or observed) > window:
        return "stale"
    if (published is not None and starts and quote.get("source_kind") == "provider" and quote.get("provider")
            and quote.get("sportsbook") and quote.get("verified_actual") is True):
        return "current"
    return "reported"


def _settlement(quote):
    rules = quote.get("settlement_rules") or {}
    if (quote.get("settlement_terms_verified") is True and rules.get("rule_id")
            and rules.get("push_policy") == "refund" and rules.get("void_policy") == "refund"):
        return rules
    return None


def assess_price(forecast, quote=None, *, at=None, max_age_minutes=DEFAULT_QUOTE_AGE):
    """Join an exact price to a forecast without promoting its probability or payout assumptions."""
    at = timestamp(at if at is not None else forecast.get("cutoff_at") or utc_now())
    legs = forecast.get("legs", ())
    tipoffs = {leg["game_id"]: leg["tipoff_at"] for leg in legs if leg.get("tipoff_at")}
    state = quote_state(quote, at, max_age_minutes=max_age_minutes, tipoffs=tipoffs)
    if quote:
        try:
            exact = bool(legs) and _identity(legs) == _identity(quote.get("legs", ()))
        except (KeyError, TypeError, ValueError):
            exact = False
        if not exact:
            state = "different_conditions"
    live = state == "current"
    decimal = _quoted_decimal(quote) if live or state == "reported" else None
    win, push = forecast.get("probability"), forecast.get("push_probability", 0)
    has_player = any(leg.get("player_id") is not None for leg in legs)
    modeled_void = forecast.get("void_probability", None if has_player else 0)
    terms = _settlement(quote) if live else None
    compound_refund = len(legs) <= 1 or terms is not None and terms.get("combination_push_policy") == "refund_all"
    fair = differential = expected_return = None
    break_even = implied_probability(decimal) if decimal is not None else None
    if win is not None and push is not None:
        refund = push + (modeled_void or 0)
        if not refund or compound_refund:
            fair = fair_decimal_odds(win, push, modeled_void or 0)
        if break_even is not None and live and (not refund or terms is not None and compound_refund) and refund < 1:
            differential = win / (1 - refund) - break_even
        calibrated = forecast.get("validation_status") == "champion" and forecast.get("probability_calibrated") is True
        if live and calibrated and terms is not None and modeled_void is not None:
            if compound_refund or not (push or modeled_void):
                expected_return = theoretical_ev(decimal, win, push, modeled_void)
    return {
        "price_kind": "verified_quote" if live else "reported_quote" if decimal is not None else "unpriced",
        "quote_state": state, "bookmaker": quote.get("sportsbook") if quote else None,
        "assessed_at": at.isoformat(), "quote_max_age_minutes": max_age_minutes,
        "decimal_odds": decimal, "american_odds": decimal_to_american(decimal) if decimal is not None else None,
        "break_even_probability": break_even, "probability_difference": differential,
        "model_fair_decimal": fair, "model_fair_american": decimal_to_american(fair) if fair and fair > 1 else None,
        "expected_unit_return": expected_return, "settlement_verified": terms is not None,
        "conditional_on_participation": has_player and modeled_void is None,
    }


def in_target_range(assessment, lower=100, upper=200):
    """Use exact fresh provider quotes for the configured research range."""
    minimum, maximum = american_to_decimal(lower), american_to_decimal(upper)
    if minimum > maximum:
        raise ValueError("The target odds range must be ordered")
    value = assessment.get("decimal_odds")
    return (assessment.get("price_kind") == "verified_quote" and value is not None
            and minimum <= value <= maximum)


def odds_band(assessment):
    if assessment.get("price_kind") != "verified_quote" or assessment.get("decimal_odds") is None:
        return None
    value = assessment["decimal_odds"]
    if value < 2:
        return "below +100"
    for boundary, label in ((2.5, "+100 to +150"), (3, "+150 to +200"), (4, "+200 to +300")):
        if value <= boundary:
            return label
    return "above +300"


def paper_unit_return(record, states):
    """Settle an immutable verified price only when the saved rule covers the observed states."""
    if "pending" in states:
        return None
    assessment = record.get("market_assessment") or {}
    quote = record.get("market_quote") or {}
    if assessment.get("price_kind") != "verified_quote" or not (rules := _settlement(quote)):
        return None
    capture = record.get("created_at") or assessment.get("assessed_at")
    if not capture or assess_price(record, quote, at=capture, max_age_minutes=assessment.get(
        "quote_max_age_minutes", DEFAULT_QUOTE_AGE))["price_kind"] != "verified_quote":
        return None
    if states == {"won"}:
        return _quoted_decimal(quote) - 1
    refunds = states & {"push", "void"}
    if "lost" in states and (not refunds or rules.get("losing_leg_controls") is True):
        return -1.
    if refunds and "lost" not in states and (len(record["legs"]) == 1 or rules.get("combination_push_policy") == "refund_all"):
        return 0.
    return None


def estimate_cross_game_price(legs, quotes, *, at, max_age_minutes=DEFAULT_QUOTE_AGE):
    """Multiply comparable individual prices for distinct games as a mathematical estimate."""
    if len(legs) < 2 or len({leg.get("game_id") for leg in legs}) != len(legs) or len(legs) != len(quotes):
        return None
    pairs = {(quote.get("provider"), quote.get("sportsbook")) for quote in quotes if quote}
    if len(pairs) != 1:
        return None
    assessments = [assess_price({"legs": [leg]}, quote, at=at, max_age_minutes=max_age_minutes)
                   for leg, quote in zip(legs, quotes, strict=True)]
    if any(item["price_kind"] != "verified_quote" for item in assessments):
        return None
    decimal = prod(item["decimal_odds"] for item in assessments)
    return {"price_kind": "estimated_cross_game_price", "decimal_odds": decimal,
            "american_odds": decimal_to_american(decimal), "bookmaker": next(iter(pairs))[1]}
