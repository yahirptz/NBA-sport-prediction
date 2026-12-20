"""Decimal cash reconciliation and local-time summaries for recorded wagers."""
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from zoneinfo import ZoneInfo

from src.phase1.storage import timestamp, utc_now


def _paid(row):
    return row.get("payment")


def _cash_profit(row):
    return row["payment"]["amount_cents"] - row["stake_cents"]


def _ratio(numer, denom):
    return Decimal(numer) / denom if denom else None


def _day(at, zone):
    return timestamp(at).tz_convert(zone).date()


def event_day(wager, zone):
    """Use the last scheduled event in the slip, with the wager date as a fallback."""
    dates = []
    results = (wager.get("evaluation") or {}).get("legs", ())
    for index, leg in enumerate(wager["legs"]):
        result = results[index] if index < len(results) else {}
        verified = result.get("verified_check") or result
        tipoff = verified.get("event_tipoff_at") or leg.get("tipoff_at")
        if tipoff:
            dates.append(_day(tipoff, zone))
        elif leg.get("event_date"):
            dates.append(date.fromisoformat(leg["event_date"]))
    if wager.get("event_date") and (not dates or len(dates) < len(wager["legs"])):
        dates.append(date.fromisoformat(wager["event_date"]))
    if dates:
        return max(dates)
    return date.fromisoformat(wager["wager_date"]) if wager.get("wager_date") else _day(wager["placed_at"], zone)


def calendar_day(wager, zone, *, date_basis="event"):
    if date_basis == "settlement" and (payment := _paid(wager)):
        return _day(payment["settled_at"], zone)
    return date.fromisoformat(wager["calendar_date"]) if wager.get("calendar_date") else event_day(wager, zone)


def _status(row):
    return row.get("manual_status") or (_paid(row) or row.get("evaluation") or {}).get("status", "open")


def _empty():
    return {"pnl_cents": 0, "pnl_units": Decimal(0), "staked_cents": 0, "returns_cents": 0,
            "pending_stake_cents": 0, "pending": 0, "settled": 0, "count": 0, "outcomes": Counter(), "wagers": []}


def _accumulate(summary, wager):
    summary["count"] += 1
    summary["outcomes"][_status(wager)] += 1
    summary["wagers"].append(wager)
    if _paid(wager):
        net = _cash_profit(wager)
        summary["pnl_cents"] += net
        summary["pnl_units"] += _ratio(net, wager["unit_cents"])
        summary["staked_cents"] += wager["stake_cents"]
        summary["returns_cents"] += wager["payment"]["amount_cents"]
        summary["settled"] += 1
    else:
        summary["pending_stake_cents"] += wager["stake_cents"]
        summary["pending"] += 1


def _materialize(summary):
    return summary | {"outcomes": dict(summary["outcomes"]), "roi": _ratio(summary["pnl_cents"], summary["staked_cents"])}


def balances(snapshot):
    transactions = Counter()
    for row in snapshot["transactions"]:
        transactions[row["kind"]] += row["amount_cents"]
    summary = _empty()
    for wager in snapshot["wagers"]:
        _accumulate(summary, wager)
    starting = (snapshot.get("bankroll") or {}).get("starting_cents", 0)
    cash_balance = (starting + transactions["deposit"] - transactions["withdrawal"] + transactions["cash_bonus"]
                    + summary["pnl_cents"])
    total_staked = summary["staked_cents"] + summary["pending_stake_cents"]
    limit = snapshot.get("settings", {}).get("spending_limit_cents")
    return {"combined": {
        "starting_cents": starting, "available_cents": cash_balance - summary["pending_stake_cents"],
        "recorded_cents": cash_balance, "pending_stake_cents": summary["pending_stake_cents"],
        "total_staked_cents": total_staked, "total_returns_cents": summary["returns_cents"],
        "net_profit_cents": summary["pnl_cents"], "profit_units": summary["pnl_units"],
        "deposits_cents": transactions["deposit"], "withdrawals_cents": transactions["withdrawal"],
        "bonus_cents": transactions["cash_bonus"], "promotion_cents": transactions["promo_credit"] - transactions["promo_debit"],
        "transfers_in_cents": transactions["transfer"], "transfers_out_cents": transactions["transfer"],
        "wager_count": summary["count"], "settled_count": summary["settled"], "pending_count": summary["pending"],
        "average_stake_cents": _ratio(total_staked, summary["count"]),
        "roi": _ratio(summary["pnl_cents"], summary["staked_cents"]), "outcomes": dict(summary["outcomes"]),
        "spending_limit_cents": limit, "over_exposure_limit": bool(limit and summary["pending_stake_cents"] > limit),
    }}


def wager_sports(row):
    return {leg.get("sport") or row["sport"] for leg in row.get("legs", ())} or {row["sport"]}


def wager_matches(row, filters):
    filters = filters or {}
    for field in ("platform", "kind"):
        if filters.get(field) and row[field] not in filters[field]:
            return False
    if filters.get("sport") and not ({row["sport"]} | wager_sports(row)).intersection(filters["sport"]):
        return False
    return not filters.get("market") or any(leg["market"] in filters["market"] for leg in row["legs"])


def calendar_summary(snapshot, year, month=None, *, filters=None, date_basis="event", zone="America/Chicago"):
    """Group each slip's latest financial result once on the selected date basis."""
    zone = ZoneInfo(str(zone))
    total = _empty()
    days = defaultdict(_empty)
    for wager in snapshot["wagers"]:
        if not wager_matches(wager, filters):
            continue
        day = calendar_day(wager, zone, date_basis=date_basis)
        if day.year != year or month is not None and day.month != month:
            continue
        _accumulate(days[day.isoformat()], wager)
        _accumulate(total, wager)
    return {"year": year, "month": month, "date_basis": date_basis, "zone": str(zone),
            "days": {key: _materialize(value) for key, value in sorted(days.items())}, "total": _materialize(total)}


def _cash_timeline(snapshot, settled, zone):
    daily = defaultdict(lambda: {"cash": 0, "pnl": 0, "units": Decimal(0)})
    opening = snapshot.get("bankroll")
    if opening:
        history = snapshot["accounts"] if opening["source"] == "legacy" else [opening]
        for row in history:
            daily[_day(row["opened_at"], zone)]["cash"] += row["starting_cents"]
    for row in snapshot["transactions"]:
        amount = {"deposit": row["amount_cents"], "withdrawal": -row["amount_cents"],
                  "cash_bonus": row["amount_cents"]}.get(row["kind"], 0)
        if amount:
            day = _day(row["at"], zone)
            daily[day]["cash"] += amount
    for wager in snapshot["wagers"]:
        if _paid(wager):
            day = _day(wager["payment"]["settled_at"], zone)
            daily[day]["cash"] += _cash_profit(wager)
    for wager in settled:
        day = _day(wager["payment"]["settled_at"], zone)
        net = _cash_profit(wager)
        daily[day]["pnl"] += net
        daily[day]["units"] += _ratio(net, wager["unit_cents"])
    cash = pnl = peak = drawdown = 0
    units = Decimal(0)
    timeline = []
    for day, values in sorted(daily.items()):
        cash += values["cash"]
        pnl += values["pnl"]
        units += values["units"]
        peak = max(peak, pnl)
        drawdown = max(drawdown, peak - pnl)
        timeline.append({"date": day.isoformat(), "recorded_cents": cash, "net_profit_cents": pnl, "net_units": units})
    return timeline, drawdown


def _categories(row):
    legs = row["legs"]
    return {"platform": {row["platform_name"]}, "sport": wager_sports(row), "record_type": {row["kind"]},
            "legs": {str(len(legs))}, "player": {leg["player_name"] for leg in legs if leg.get("player_name")},
            "team": {leg["team"] for leg in legs if leg.get("team")}, "market": {leg["market"] for leg in legs},
            "period": {leg["period"] for leg in legs}, "direction": {
                "Higher" if leg["operator"] in {">", ">="} else "Lower" if leg["operator"] in {"<", "<="} else "Exact" for leg in legs},
            "research": {"Associated recorded wagers" if row.get("research_link") else "Independent recorded wagers"}}


def performance(snapshot, *, filters=None, zone="America/Chicago", now=None):
    zone = ZoneInfo(str(zone))
    day = _day(now or utc_now(), zone)
    first = day.fromordinal(day.toordinal() - day.weekday())
    monthly, weekly, lifetime = _empty(), _empty(), _empty()
    rows = [row for row in snapshot["wagers"] if wager_matches(row, filters)]
    settled = sorted([row for row in rows if _paid(row)], key=lambda item: (item["payment"]["settled_at"], item["id"]))
    groups = defaultdict(lambda: defaultdict(_empty))
    longest = {"won": 0, "lost": 0}
    run, mark = 0, None
    for row in settled:
        status = _status(row)
        if status in longest:
            run = run + 1 if status == mark else 1
            mark = status
            longest[mark] = max(longest[mark], run)
    for row in rows:
        _accumulate(lifetime, row)
        row_day = calendar_day(row, zone, date_basis="settlement")
        if (row_day.year, row_day.month) == (day.year, day.month):
            _accumulate(monthly, row)
        if first <= row_day <= day:
            _accumulate(weekly, row)
        for group, values in _categories(row).items():
            for value in values:
                _accumulate(groups[group][value], row)
    timeline, drawdown = _cash_timeline(snapshot, settled, zone)
    # Bet-by-bet realized drawdown also catches a decline and recovery on the same date.
    peak = cumulative = 0
    for row in settled:
        cumulative += _cash_profit(row)
        peak = max(peak, cumulative)
        drawdown = max(drawdown, peak - cumulative)
    return {"lifetime": _materialize(lifetime), "month": _materialize(monthly), "week": _materialize(weekly),
            "groups": {group: {label: _materialize(summary) for label, summary in sorted(labels.items())}
                       for group, labels in groups.items()},
            "timeline": timeline, "max_drawdown_cents": drawdown, "streaks": longest,
            "largest_losses": sorted((row for row in settled if _cash_profit(row) < 0), key=_cash_profit)[:5],
            "average_stake_cents": _ratio(sum(row["stake_cents"] for row in rows), len(rows)),
            "pending_exposure_cents": lifetime["pending_stake_cents"]}
