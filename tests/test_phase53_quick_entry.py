"""Verify exact money conversions and deterministic single-line ticket entry."""

from decimal import Decimal

import pytest

from src.phase53.parser import Resolver, parse_text
from src.phase53.pricing import quote_potential, quote_stake


@pytest.fixture
def resolver():
    game = {"game_id": "g1", "status": "scheduled", "tipoff_at": "2026-12-20T01:00:00Z", "home_team": "BOS",
            "away_team": "SAS", "home_team_id": 1, "away_team_id": 2}
    players = [{"player_id": 11, "player_name": "Jayson Tatum", "team_id": 1},
               {"player_id": 22, "player_name": "Victor Wembanyama", "team_id": 2}]
    return Resolver([game], players)


def parse(text, resolver):
    return parse_text(text, resolver, now="2026-12-19T22:00:00Z")


@pytest.mark.parametrize("text,platform,stake,unit,kind,price,market,op,line", [
    ("FanDuel $10 Tatum over 25.5 points @ +115", "fanduel", "10", None, "american", "+115", "pts", ">", "25.5"),
    ("Tatum o25.5 pts@−110 for $7 on DraftKings", "draftkings", "7", None, "american", "-110", "pts", ">", "25.5"),
    ("Bet 365: Wemby 12+ rebounds 1.5u decimal odds 1.87", "bet365", None, "1.5", "decimal", "1.87", "reb", ">=", "12"),
    ("Chalkboard $5 Wemby 2+ Q1 points 2.5× payout", "chalkboard", "5", None, "multiplier", "2.5", "pts", ">=", "2"),
    ("$1,250.00 FanDuel Celtics -4.5 (-110)", "fanduel", "1250.00", None, "american", "-110", "spread", ">", "-4.5"),
    ("DraftKings Celtics ML $5 -130", "draftkings", "5", None, "american", "-130", "moneyline", ">", "0"),
    ("Celtics vs Spurs under 224.5 points", None, None, None, None, None, "game_total", "<", "224.5"),
])
def test_quick_add_single_line(resolver, text, platform, stake, unit, kind, price, market, op, line):
    ticket = parse(text, resolver)
    assert (ticket["platform"], ticket["stake"], ticket["stake_units"]) == (platform, stake, unit)
    assert (ticket["price_format"], ticket["multiplier"] or ticket["odds"]) == (kind, price)
    entry, = ticket["entries"]
    leg = entry["leg"]
    assert (leg["market"], leg["operator"], leg["threshold"], leg["game_id"]) == (market, op, line, "g1")
    assert not entry["issues"]


def test_one_line_parlay_keeps_period_market_and_manual_returns_separate(resolver):
    ticket = parse("Prize Picks $5 Wemby 2+ Q1 points and Tatum 20+ pts | 2.5x payout; "
                   "potential total payout $12.50; potential net profit $7.50; paid $11.50", resolver)
    assert ticket["platform"] == "prizepicks" and ticket["kind"] == "pickem"
    assert (ticket["potential_total"], ticket["potential_profit"], ticket["actual_return"]) == ("12.50", "7.50", "11.50")
    assert [(entry["leg"]["player_id"], entry["leg"]["period"]) for entry in ticket["entries"]] == [(22, "q1"), (11, "full_game")]


def test_named_pra_does_not_split_the_selection(resolver):
    entry, = parse("Tatum over 32.5 points + rebounds + assists", resolver)["entries"]
    assert entry["leg"]["market"] == "pts_reb_ast"


def test_conflicting_single_line_receipt_requires_confirmation(resolver):
    ticket = parse("FanDuel $10 Tatum over 25.5 points on DraftKings | 2 units | +110 | decimal odds 1.75", resolver)
    assert ticket["platform"] is ticket["stake"] is ticket["odds"] is None
    assert len(ticket["warnings"]) == 3
    assert ticket["entries"][0]["leg"]["player_id"] == 11


@pytest.mark.parametrize("stake,kind,price,total,profit,american,exact", [
    ("10", "american", "-110", "19.09", "9.09", -110, True),
    ("10", "american", "150", "25.00", "15.00", 150, True),
    ("10", "auto", "American 150", "25.00", "15.00", 150, True),
    ("3", "decimal", "1.91", "5.73", "2.73", -110, False),
    ("2.50", "multiplier", "2.75x", "6.88", "4.38", 175, True),
    ("0.03", "auto", "-600", "0.04", "0.01", -600, True),
    ("10", "auto", "0.5×", "5.00", "-5.00", None, None),
    ("5", "decimal", "2.00", "10.00", "5.00", 100, True),
])
def test_payout_estimates_include_stake_and_round_half_up(stake, kind, price, total, profit, american, exact):
    quote = quote_potential(stake, price=price, price_format=kind)
    assert (quote["potential_total"], quote["potential_profit"]) == (Decimal(total), Decimal(profit))
    assert (quote["american"], quote["american_exact"]) == (american, exact)
    assert not quote["manual_payout"]


def test_manual_total_and_no_price_preserve_original_contract():
    adjusted = quote_potential("10", price="+150", potential_total="24.51")
    assert adjusted["american"] == 150 and adjusted["decimal"] == Decimal("2.50")
    assert adjusted["potential_profit"] == Decimal("14.51") and adjusted["manual_payout"]
    assert quote_potential("5", potential_total="0")["potential_profit"] == Decimal("-5.00")
    assert quote_potential("5")["potential_total"] is None
    assert quote_potential(None, price="+150")["american"] == 150


@pytest.mark.parametrize("price,kind", [("-95", "american"), ("-110.1", "american"), ("1", "decimal"),
                                        ("0", "multiplier"), ("n/a", "auto"), ("Infinity", "decimal")])
def test_invalid_prices_do_not_produce_potential_returns(price, kind):
    with pytest.raises(ValueError):
        quote_potential("10", price=price, price_format=kind)


def test_dollars_and_units_match_the_ledger_stake_after_decimal_rounding():
    assert quote_stake("1.25", unit_size="10", stake_format="units") == {"dollars": Decimal("12.50"), "units": Decimal("1.25")}
    assert quote_stake(" ", unit_size="10") == {"dollars": None, "units": None}
    value = quote_stake(".5", unit_size="5.55", stake_format="units")
    assert value["dollars"] == Decimal("2.78")
    assert value["units"] == Decimal("2.78") / Decimal("5.55")
    with pytest.raises(ValueError):
        quote_stake("0.001", unit_size="10")
    with pytest.raises(ValueError):
        quote_potential("10", potential_total="-0.001")
