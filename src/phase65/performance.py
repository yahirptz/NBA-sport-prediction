"""Paper-only evaluation on frozen probabilities and exact published prices."""

from collections import Counter, defaultdict

from src.phase3.training import probability_metrics
from src.phase43.odds import odds_band
from src.phase65.archive import STATUSES


def _units(row):
    quote = (row.get("odds") or {}).get("original") or {}
    if quote.get("price_kind") != "verified_quote" or row["status"] == "pending":
        return None
    pieces = {leg["status"] for leg in (row.get("settlement") or {}).get("legs", ())}
    if pieces == {"won"}:
        return quote["decimal_odds"] - 1
    neutral = pieces & {"push", "void"}
    rules = quote.get("settlement_rules") or {}
    if "lost" in pieces and (not neutral or quote.get("settlement_terms_verified") and rules.get("losing_leg_controls") is True):
        return -1.
    if neutral and "lost" not in pieces:
        if len(row["legs"]) == 1 or (quote.get("settlement_terms_verified") and rules.get("combination_push_policy") == "refund_all"
                                     and all(rules.get(f"{status}_policy") == "refund" for status in neutral)):
            return 0.
    return None


def _evaluate(rows):
    counts = Counter(row["status"] for row in rows)
    outcomes = [row for row in rows if row["status"] in {"won", "lost"} and
                all(leg["status"] in {"won", "lost"} for leg in (row["settlement"] or {}).get("legs", ()))]
    returns = [profit for row in rows if (profit := _units(row)) is not None]
    comparables = [value for row in rows if (value := (row.get("odds") or {}).get("clv")) is not None]
    score = probability_metrics([row["status"] == "won" for row in outcomes], [row["probability"] for row in outcomes])
    num = counts["won"] + counts["lost"]
    return {**{status: counts[status] for status in STATUSES}, "forecasts": len(rows), "graded": len(outcomes),
            "hit_rate": counts["won"] / num if num else None, "brier": score.get("brier"), "log_loss": score.get("log_loss"),
            "calibration": score if outcomes else None, "units": sum(returns) if returns else None,
            "roi": sum(returns) / len(returns) if returns else None, "priced_settled": len(returns),
            "mean_clv": sum(comparables) / len(comparables) if comparables else None, "clv_count": len(comparables)}


def summarize(rows):
    groups = {name: defaultdict(list) for name in ("calendar", "by_kind", "by_analyst", "by_market", "by_period", "by_odds")}
    for row in rows:
        quote = (row.get("odds") or {}).get("original") or {}
        key = {"calendar": row["slate_date"], "by_kind": "individual" if len(row["legs"]) == 1 else "parlay",
               "by_analyst": row["analyst"], "by_market": " / ".join(sorted({leg["stat"] if leg["market_type"] == "player_prop"
                                                                         else leg["market_type"] for leg in row["legs"]})),
               "by_period": " / ".join(sorted({leg["period"] for leg in row["legs"]})),
               "by_odds": odds_band(quote) or ("Reported price" if quote else "No published price")}
        for name, value in key.items():
            groups[name][value].append(row)
    overall = _evaluate(rows)
    return {"overall": overall, "calibration": overall["calibration"],
            **{name: {key: _evaluate(group) for key, group in sorted(groups[name].items())} for name in groups}}
