"""Explicit read-only links to exact published NBA paper conditions."""
from collections import Counter
from decimal import Decimal, InvalidOperation

from src.phase1.storage import timestamp


def _condition(leg, *, paper=False):
    if not leg.get("game_id") or leg.get("period", "full_game") != "full_game":
        return None
    try:
        threshold = Decimal(str(leg["threshold"]))
    except (KeyError, InvalidOperation, ValueError):
        return None
    if not threshold.is_finite():
        return None
    market = leg.get("market_type") if paper else leg.get("market")
    subject = leg.get("player_id") or leg.get("team_id")
    if market == "player_prop":
        market, subject = leg.get("stat"), leg.get("player_id")
    if market == "game_total":
        subject = None
    return str(leg["game_id"]), market, subject, leg.get("operator"), threshold


def research_matches(research_store, wager):
    """Find complete exact wager or exact leg matches against earlier pregame receipts."""
    conditions = Counter(item for row in wager["legs"] if row.get("sport", wager.get("sport")) == "NBA"
                         and (item := _condition(row)) is not None)
    if not conditions:
        return []
    matches = []
    for run_id, report in research_store.publications():
        published = report["published_at"]
        for forecast in report.get("forecasts", ()):
            legs = Counter(item for row in forecast["legs"] if (item := _condition(row, paper=True)) is not None)
            matched = sum((conditions & legs).values())
            if not matched:
                continue
            matches.append({"run_id": run_id, "forecast_id": forecast["id"], "matched_legs": matched,
                            "leg_count": len(forecast["legs"]), "probability": forecast["probability"],
                            "published_at": published, "title": forecast.get("title") or "Published paper forecast",
                            "exact_wager": matched == len(forecast["legs"]) == len(wager["legs"]),
                            "published_before_placement": timestamp(published) <= timestamp(wager["placed_at"])})
    return sorted(matches, key=lambda row: (row["exact_wager"], row["matched_legs"], row["published_at"]), reverse=True)
