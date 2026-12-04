"""Exact market expressions, price conversions, and pregame quote checks."""
from datetime import timedelta
from math import isfinite
import re

from src.phase1.storage import timestamp, utc_now
from src.phase3.distribution import SUPPORTED_TARGETS

STAT_ALIASES = {
    "points": "pts", "rebounds": "reb", "assists": "ast", "threes": "fg3m",
    "three_pointers_made": "fg3m", "3pm": "fg3m", "steals": "stl", "blocks": "blk",
    "turnovers": "tov", "minutes_played": "minutes", "min": "minutes",
    "points_rebounds": "pts_reb", "points_assists": "pts_ast", "rebounds_assists": "reb_ast",
    "points_rebounds_assists": "pts_reb_ast", "steals_blocks": "stl_blk", "blocks_steals": "stl_blk",
    "pr": "pts_reb", "pa": "pts_ast", "ra": "reb_ast", "pra": "pts_reb_ast", "sb": "stl_blk",
}
OPERATORS = {
    ">": ">", ">=": ">=", "<": "<", "<=": "<=", "≥": ">=", "≤": "<=",
    "over": ">", "under": "<", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=",
    "at_least": ">=", "at_most": "<=",
}
SOURCE_KINDS = {"provider", "historical", "manual", "simulation"}
VERIFIED_SOURCES = {"provider", "historical"}
DEFAULT_MAX_AGE_MINUTES = 20


def _finite_number(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be a finite number") from None
    if not isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def canonical_legs(legs):
    """Normalize stat and operator names while preserving exact quoted thresholds and directions."""
    if not legs or isinstance(legs, (str, bytes, dict)):
        raise ValueError("A market requires a list of statistical legs")
    normalized = []
    for leg in legs:
        if hasattr(leg, "to_dict"):
            leg = leg.to_dict()
        if not isinstance(leg, dict):
            raise ValueError("A market leg must contain its stat, operator, and threshold")
        stat = re.sub(r"[\s+–-]+", "_", str(leg.get("stat", leg.get("market", ""))).strip().casefold())
        stat = STAT_ALIASES.get(stat, stat)
        operator = OPERATORS.get(str(leg.get("operator", leg.get("direction", ""))).strip().casefold())
        threshold = _finite_number(leg.get("threshold", leg.get("line")), "Market threshold")
        if stat not in SUPPORTED_TARGETS or operator is None or threshold < 0:
            raise ValueError("Invalid market statistic, direction, or threshold")
        normalized.append((stat, operator, threshold or 0.0))
    if len(set(normalized)) != len(normalized):
        raise ValueError("A market cannot repeat the same leg")
    return [dict(stat=stat, operator=operator, threshold=threshold)
            for stat, operator, threshold in sorted(normalized)]


def american_to_decimal(odds):
    odds = _finite_number(odds, "American odds")
    if abs(odds) < 100 or not odds.is_integer():
        raise ValueError("American odds must be a whole number of at least +100 or at most -100")
    return 1 + (odds / 100 if odds > 0 else 100 / abs(odds))


def validate_decimal(odds):
    odds = _finite_number(odds, "Decimal odds")
    if odds <= 1:
        raise ValueError("Decimal odds must exceed 1")
    return odds


def decimal_to_american(odds):
    odds = validate_decimal(odds)
    return round((odds - 1) * 100 if odds >= 2 else -100 / (odds - 1))


def implied_probability(odds):
    return 1 / validate_decimal(odds)


def _probabilities(win, push, void):
    values = tuple(_finite_number(p, "Probability") for p in (win, push, void))
    if min(values) < 0 or max(values) > 1 or sum(values) > 1 + 1e-12:
        raise ValueError("Win, push and void probabilities must be between 0 and 1 and sum to at most 1")
    return values


def fair_decimal_odds(win_probability, push_probability=0, void_probability=0):
    """Break-even payout odds where pushes and voids refund the unit stake."""
    win, push, void = _probabilities(win_probability, push_probability, void_probability)
    return max(1, (1 - push - void) / win) if win else None


def theoretical_ev(decimal_odds, win_probability, push_probability=0, void_probability=0):
    """Expected unit profit for a supplied price under the specified refund assumptions."""
    odds = validate_decimal(decimal_odds)
    win, push, void = _probabilities(win_probability, push_probability, void_probability)
    return win * odds + push + void - 1


def proportional_no_vig(first_decimal, second_decimal):
    """Normalize two comparable quoted sides, conditional on a decisive result."""
    first, second = (implied_probability(odds) for odds in (first_decimal, second_decimal))
    total = first + second
    return {"first_implied": first, "second_implied": second, "overround": total - 1,
            "first_no_vig": first / total, "second_no_vig": second / total}


def quote_freshness(quote, at=None, max_age_minutes=DEFAULT_MAX_AGE_MINUTES, cached_minutes=5):
    """Classify a quote using its original provider update and retrieval clocks."""
    if quote is None:
        return "unavailable"
    if quote["source_kind"] == "simulation":
        return "simulated"
    if quote["status"] != "active":
        return quote["status"]
    if quote["source_kind"] in {"manual", "historical"}:
        return quote["source_kind"]
    check_at = timestamp(at if at is not None else utc_now())
    max_age = _finite_number(max_age_minutes, "Maximum quote age")
    recent_age = _finite_number(cached_minutes, "Recent cache age")
    if max_age < 0 or recent_age < 0:
        raise ValueError("Quote freshness windows must be nonnegative")
    observed = timestamp(quote["retrieved_at"])
    if quote.get("published_at") is None:
        return "unavailable"
    published = timestamp(quote["published_at"])
    if check_at < observed or observed < published:
        return "unavailable"
    scheduled = timestamp(quote["tipoff_at"])
    provider_start = quote.get("provider_tipoff_at")
    earliest_start = min(scheduled, timestamp(provider_start)) if provider_start else scheduled
    if check_at >= earliest_start:
        return "closed"
    if check_at - published > timedelta(minutes=max_age):
        return "stale"
    if check_at - observed > timedelta(minutes=min(recent_age, max_age)):
        return "recently_cached"
    return "current"


def quote_availability(quote, at=None, max_age_minutes=DEFAULT_MAX_AGE_MINUTES, *, require_settlement=False):
    """Return a reason a price is ineligible for current-market comparisons, or None."""
    freshness = quote_freshness(quote, at, max_age_minutes)
    if freshness not in {"current", "recently_cached"}:
        return freshness
    if not quote.get("verified_actual") or quote.get("decimal_odds") is None:
        return "unverified_price"
    if require_settlement:
        rules = quote.get("settlement_rules") or {}
        rule_id = rules.get("rule_id")
        if not isinstance(rule_id, str) or not rule_id.strip() or rules.get("push_policy") not in {"refund", "all_or_nothing"}:
            return "market_settlement_rules_unavailable"
    return None


def market_no_vig(first, second, *, at=None, max_age_minutes=DEFAULT_MAX_AGE_MINUTES):
    """Use both sides from one book market and retrieval, never prices from different snapshots."""
    checks = ("provider", "sportsbook", "game_id", "player_id", "market_category", "published_at", "retrieved_at")
    at = at if at is not None else utc_now()
    if (quote_availability(first, at, max_age_minutes) or quote_availability(second, at, max_age_minutes)
            or any(first.get(key) != second.get(key) for key in checks)
            or len(first["legs"]) != 1 or len(second["legs"]) != 1):
        return None
    a, b = first["legs"][0], second["legs"][0]
    directions = frozenset((a["operator"], b["operator"]))
    if (a["stat"] != b["stat"] or a["threshold"] != b["threshold"]
            or directions not in ({">", "<"}, {">=", "<"}, {">", "<="})):
        return None
    return proportional_no_vig(first["decimal_odds"], second["decimal_odds"])
