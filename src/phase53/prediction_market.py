"""Decimal accounting for already executed binary prediction-market positions."""
from decimal import Decimal

from src.phase53.store import cents, decimal_value, dollars


def _price(value, *, label):
    if isinstance(value, str):
        value = value.strip()
        if value.endswith("¢"):
            parsed = decimal_value(value[:-1]) / 100
        else:
            parsed = decimal_value(value.removeprefix("$"))
    else:
        parsed = decimal_value(value)
    if not 0 <= parsed <= 1:
        raise ValueError(f"{label} must be between $0 and $1 per share.")
    return parsed


def _quantity(value):
    count = decimal_value(value)
    if count <= 0:
        raise ValueError("The recorded share quantity must be positive.")
    return count


def quote_market_position(entry_price, quantity, *, total_cost=None):
    """Return share inputs and the all-in purchase cost in dollars."""
    price = _price(entry_price, label="Entry price")
    count = _quantity(quantity)
    provided = total_cost is not None and (not isinstance(total_cost, str) or bool(total_cost.strip()))
    cost = cents(total_cost if provided else price * count)
    if cost <= 0:
        raise ValueError("Record a positive acquisition cost for the purchased shares.")
    return {"entry_price": price, "quantity": count, "total_cost": dollars(cost)}


def quote_market_proceeds(side, quantity, *, resolved_side=None, redemption_price=None, actual_proceeds=None):
    """Quote full, split, or manually confirmed proceeds without assuming resolution."""
    count = _quantity(quantity)
    held_side = str(side).strip().lower()
    if held_side not in {"yes", "no"}:
        raise ValueError("Choose a Yes or No position.")
    if actual_proceeds is not None and (not isinstance(actual_proceeds, str) or bool(actual_proceeds.strip())):
        return dollars(cents(actual_proceeds))
    if redemption_price is not None and resolved_side is not None:
        raise ValueError("Supply one confirmed redemption rule.")
    if redemption_price is not None:
        rate = _price(redemption_price, label="Redemption price")
    elif resolved_side is not None:
        result = str(resolved_side).strip().lower()
        if result not in {"yes", "no"}:
            raise ValueError("Choose the verified Yes or No resolution.")
        rate = Decimal(result == held_side)
    else:
        return None
    return dollars(cents(rate * count))
