"""Convert recorded wager prices and amounts without changing settlement data."""

from decimal import Decimal, ROUND_HALF_UP
import re

from src.phase53.store import decimal_value


CENT = Decimal("0.01")
HUNDRED = Decimal(100)


def _present(value):
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _cash(value, name, *, positive=False):
    raw = decimal_value(value)
    amount = raw.quantize(CENT, rounding=ROUND_HALF_UP)
    if raw < 0 or positive and amount == 0:
        raise ValueError(f"{name} must be {'positive' if positive else 'zero or more'}.")
    return amount


def quote_stake(amount, *, unit_size, stake_format="dollars"):
    """Use the exact dollar stake the ledger will record to derive stake units."""
    if stake_format not in {"dollars", "units"}:
        raise ValueError("Choose dollars or units for the wagered amount.")
    unit = _cash(unit_size, "Unit size", positive=True)
    if not _present(amount):
        return {"dollars": None, "units": None}
    value = decimal_value(amount)
    if stake_format == "units":
        value *= unit
    stake = _cash(value, "Wagered amount", positive=True)
    return {"dollars": stake, "units": stake / unit}


def quote_potential(stake, *, price=None, price_format=None, potential_total=None):
    """Estimate the return including stake. A manual total overrides this estimate only."""
    stake = _cash(stake, "Wagered amount", positive=True) if _present(stake) else None
    if price_format not in {None, "auto", "american", "decimal", "multiplier"}:
        raise ValueError("Choose American odds, decimal odds, or a payout multiplier.")
    american = decimal = multiplier = calculated = None
    american_exact = None
    if _present(price):
        price_text = str(price).strip().replace("−", "-")
        if price_format in {None, "auto"}:
            if explicit := re.fullmatch(r"(american|decimal|multiplier)\s+(.+)", price_text, re.I):
                price_format, price_text = explicit[1].lower(), explicit[2]
            else:
                price_format = ("multiplier" if price_text.lower().endswith(("x", "×")) else
                                "american" if price_text.startswith(("+", "-")) else "decimal")
        if price_format == "multiplier" and price_text.lower().endswith(("x", "×")):
            price_text = price_text[:-1].strip()
        value = decimal_value(price_text)
        if price_format == "american":
            if value != value.to_integral_value() or abs(value) < 100:
                raise ValueError("American odds must be whole numbers of at least 100 in either direction.")
            american, american_exact = int(value), True
            # Compute the return from the ratio so a recurring decimal multiplier
            # cannot move a half-cent payout below the rounding boundary.
            denominator = HUNDRED if value > 0 else abs(value)
            numerator = abs(value) + HUNDRED
        else:
            if price_format == "decimal" and value <= 1:
                raise ValueError("Decimal odds must be greater than 1.00.")
            if price_format == "multiplier" and value <= 0:
                raise ValueError("A payout multiplier must be positive.")
            numerator, denominator = value, Decimal(1)
        multiplier = numerator / denominator
        if multiplier > 1:
            decimal = multiplier
            if american is None:
                profit_factor = decimal - 1
                equivalent = HUNDRED * profit_factor if decimal >= 2 else -HUNDRED / profit_factor
                american = int(equivalent.to_integral_value(rounding=ROUND_HALF_UP))
                american_exact = equivalent == american
        if stake is not None:
            calculated = (stake * numerator / denominator).quantize(CENT, rounding=ROUND_HALF_UP)
    overridden = _present(potential_total)
    total = _cash(potential_total, "Potential total payout") if overridden else calculated
    return {"stake": stake, "price_format": price_format, "american": american, "american_exact": american_exact,
            "decimal": decimal, "multiplier": multiplier, "potential_total": total, "manual_payout": overridden,
            "potential_profit": total - stake if total is not None and stake is not None else None}
