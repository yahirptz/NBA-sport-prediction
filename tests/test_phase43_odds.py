from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from src.court.full_slate import slate_feed
from src.phase2.scheduler import Job
from src.phase42.config import IntelligenceSettings
from src.phase42.ledger import SlateLedger
from src.phase42.markets import SlateOddsStore
from src.phase42.service import IntelligenceEngine, _Context
from src.phase42.slate import GameScenarios, SlateAnalysis, SlateLeg
from src.phase42.slate_benchmark import chronological_calibration
from src.phase43.odds import assess_price, estimate_cross_game_price, in_target_range, player_market_quote


NOW = datetime(2026, 12, 11, 23, tzinfo=timezone.utc)
GAMES = tuple({"game_id": str(i), "home_team_id": i * 2, "away_team_id": i * 2 + 1,
               "status": "scheduled", "tipoff_at": (NOW + timedelta(hours=i)).isoformat()}
              for i in range(1, 6))
LEGS = tuple(SlateLeg(game["game_id"], "moneyline", team_id=game["home_team_id"]).to_dict() |
             {"tipoff_at": game["tipoff_at"]} for game in GAMES)
REFUND = {"rule_id": "test-policy", "push_policy": "refund", "void_policy": "refund",
          "combination_push_policy": "refund_all", "losing_leg_controls": True}


def quote(legs=LEGS, **overrides):
    return {"legs": legs, "source_kind": "provider", "sportsbook": "test book", "provider": "test transport",
            "verified_actual": True, "retrieved_at": NOW.isoformat(), "published_at": NOW.isoformat(),
            "tipoffs": {leg["game_id"]: leg["tipoff_at"] for leg in legs}, "american_odds": 150} | overrides


@pytest.mark.parametrize(("price", "decimal", "break_even"), [(150, 2.5, .4), (-150, 5 / 3, .6), (100, 2, .5)])
def test_verified_odds_fair_prices_and_unvalidated_value(price, decimal, break_even):
    forecast = {"legs": [LEGS[0]], "probability": .55, "validation_status": "shadow"}
    market = assess_price(forecast, quote(forecast["legs"], american_odds=price), at=NOW)
    assert market["price_kind"] == "verified_quote"
    assert market["decimal_odds"] == pytest.approx(decimal)
    assert market["american_odds"] == price
    assert market["break_even_probability"] == pytest.approx(break_even)
    assert market["probability_difference"] == pytest.approx(.55 - break_even)
    assert market["model_fair_decimal"] == pytest.approx(1 / .55)
    assert market["expected_unit_return"] is None


def test_target_and_price_status_require_a_fresh_exact_quote():
    forecast = {"legs": LEGS, "probability": .4}
    available = assess_price(forecast, quote(), at=NOW)
    assert in_target_range(available) and in_target_range(available, 150, 150)
    assert not in_target_range(available, 160, 200)
    manual = assess_price(forecast, quote(source_kind="manual"), at=NOW)
    assert manual["price_kind"] == "reported_quote" and manual["expected_unit_return"] is None
    assert not in_target_range(manual)
    assert assess_price(forecast, quote(), at=NOW + timedelta(minutes=21))["quote_state"] == "stale"
    assert assess_price(forecast, quote(expires_at=NOW.isoformat()), at=NOW)["quote_state"] == "closed"
    assert assess_price(forecast, quote(LEGS[:-1]), at=NOW)["quote_state"] == "different_conditions"
    assert assess_price(forecast, quote(decimal_odds=1.5), at=NOW)["quote_state"] == "invalid"
    assert assess_price(forecast, quote(tipoffs={}), at=NOW)["quote_state"] == "different_game_occurrence"
    assert assess_price(forecast, at=NOW)["price_kind"] == "unpriced"


def test_return_requires_validation_and_refund_rules_for_pushes_and_voids():
    forecast = {"legs": LEGS, "probability": .45, "push_probability": .1, "void_probability": .05,
                "validation_status": "champion", "probability_calibrated": True}
    documented = quote(settlement_terms_verified=True, settlement_rules=REFUND)
    result = assess_price(forecast, documented, at=NOW)
    assert result["model_fair_decimal"] == pytest.approx(.85 / .45)
    assert result["expected_unit_return"] == pytest.approx(.45 * 2.5 + .15 - 1)
    unsupported = documented | {"settlement_rules": REFUND | {"combination_push_policy": "reduce"}}
    assert assess_price(forecast, unsupported, at=NOW)["expected_unit_return"] is None
    assert assess_price(forecast, quote(), at=NOW)["expected_unit_return"] is None
    player = {"game_id": "1", "market_type": "player_prop", "player_id": 20, "team_id": 2,
              "stat": "pts", "threshold": 19.5, "operator": ">", "tipoff_at": LEGS[0]["tipoff_at"]}
    record = player_market_quote(quote([player], game_id="1", player_id=20, team_id=2))
    no_participation_model = {"legs": [player], "probability": .6, "validation_status": "champion", "probability_calibrated": True}
    result = assess_price(no_participation_model, record, at=NOW)
    assert result["conditional_on_participation"] and result["expected_unit_return"] is None


def test_cross_game_estimate_is_neither_a_quote_nor_same_game_price():
    legs = LEGS[:2]
    prices = [quote([leg], american_odds=-150) for leg in legs]
    estimate = estimate_cross_game_price(legs, prices, at=NOW)
    assert estimate["price_kind"] == "estimated_cross_game_price"
    assert estimate["decimal_odds"] == pytest.approx((5 / 3) ** 2)
    assert not in_target_range(estimate)
    assert estimate_cross_game_price([legs[0], legs[0]], prices, at=NOW) is None
    assert estimate_cross_game_price(legs, [prices[0], prices[1] | {"sportsbook": "other book"}], at=NOW) is None


def markets(tmp_path, now=lambda: NOW):
    store = SlateOddsStore(tmp_path, now=now)
    assert store.save_provider_quotes([quote()], GAMES, NOW) == 1
    return store


def test_five_condition_quote_and_newer_inactive_price(tmp_path):
    store = markets(tmp_path)
    accepted = store.available(GAMES, NOW, lengths=(5,))
    assert len(accepted) == 1 and accepted[0]["verified_actual"] and accepted[0]["american_odds"] == 150
    assert store.available(GAMES[:-1], NOW, lengths=(5,)) == []
    assert store.available(GAMES, NOW + timedelta(minutes=21), lengths=(5,)) == []
    assert store.save_provider_quotes([quote(status="suspended")], GAMES, NOW + timedelta(minutes=1)) == 1
    assert store.available(GAMES, NOW + timedelta(minutes=1), lengths=(5,)) == []


def banks():
    return [GameScenarios(game["game_id"], game["home_team_id"], game["away_team_id"], NOW.isoformat(),
                          np.array([110] * 8 + [85] * 2), np.array([100] * 10), {},
                          team_support=80, scheduled_tipoff_at=game["tipoff_at"]) for game in GAMES]


def test_five_condition_priced_feed_and_partial_settlement(tmp_path, monkeypatch):
    clock = [NOW]
    now = lambda: clock[0]
    opts = replace(IntelligenceSettings(), combination_lengths=(2, 3, 4, 5))
    intelligence = IntelligenceEngine(tmp_path, opts, now=now)
    stored = markets(tmp_path, now=now)
    bank_by_id = {bank.game_id: bank for bank in banks()}
    monkeypatch.setattr(intelligence, "_context", lambda _view, game: _Context(
        {"game": game, "snapshot_id": int(game["game_id"]), "team_summary": {}, "cutoff_at": NOW.isoformat()},
        {"game": game, "snapshot_id": -1}))
    monkeypatch.setattr(intelligence, "_bank", lambda _view, context: bank_by_id[context.team["game"]["game_id"]])
    service = SimpleNamespace(phase1=SimpleNamespace(timezone=timezone.utc))
    # Hold all five games in the same local slate for this isolated test.
    tonight = [game | {"tipoff_at": (NOW + timedelta(minutes=5 * int(game["game_id"]))).isoformat()} for game in GAMES]
    lineup_legs = [leg | {"tipoff_at": game["tipoff_at"]} for leg, game in zip(LEGS, tonight, strict=True)]
    assert stored.save_provider_quotes([quote(lineup_legs, settlement_rules=REFUND, settlement_terms_verified=True)], tonight, NOW) == 1
    for game in tonight:
        gid = game["game_id"]
        bank_by_id[gid] = replace(bank_by_id[gid], scheduled_tipoff_at=game["tipoff_at"])
    feed = intelligence.run_slate(None, {game["game_id"]: game for game in tonight}, service)
    assert len(feed["priced_candidates"]) == 1
    candidate = feed["priced_candidates"][0]
    assert candidate["paper_testing"] and len(candidate["legs"]) == 5
    assert candidate["probability"] == pytest.approx(.8 ** 5)
    assert candidate["market_assessment"]["expected_unit_return"] is None

    ledger = SlateLedger(tmp_path, now=now)
    saved = ledger.save(tonight, candidate, mode="shadow")
    clock[0] += timedelta(hours=2)
    for index, game in enumerate(tonight):
        final = game | {"status": "final", "home_score": 112, "away_score": 101}
        ledger.settle(final, "verified", observed_at=clock[0])
        row = ledger.records(mode="shadow")[0]
        assert row["status"] == ("partial" if index < 4 else "won")
        assert row["probability"] == saved["probability"]
    assert row["paper_unit_return"] == pytest.approx(1.5)
    assert ledger.summary(mode="shadow")["verified_paper_returns"] == 1


def test_custom_quotes_are_discoverable_without_changing_default_capture(tmp_path, monkeypatch):
    intelligence = IntelligenceEngine(tmp_path, IntelligenceSettings(), now=lambda: NOW)
    bank_by_id = {bank.game_id: bank for bank in banks()}
    monkeypatch.setattr(intelligence, "_context", lambda _view, game: _Context(
        {"game": game, "snapshot_id": int(game["game_id"]), "team_summary": {}, "cutoff_at": NOW.isoformat()},
        {"game": game, "snapshot_id": -1}))
    monkeypatch.setattr(intelligence, "_bank", lambda _view, context: bank_by_id[context.team["game"]["game_id"]])
    offers = [quote(LEGS[:2]), quote(LEGS[:2], american_odds=250, sportsbook="other book"),
              quote((LEGS[0], LEGS[2]), american_odds=250), quote(LEGS, american_odds=250)]
    assert intelligence.odds.save_provider_quotes(offers, GAMES, NOW) == len(offers)
    service = SimpleNamespace(phase1=SimpleNamespace(timezone=timezone.utc), final_grace_seconds=60,
                              environment="production", intelligence_config="phase42.toml")
    job = Job("1", GAMES[0]["tipoff_at"], "final", NOW.isoformat())
    feed = intelligence.run_slate(None, {game["game_id"]: game for game in GAMES}, service, final_jobs=(job,))
    assert [row["market_assessment"]["american_odds"] for row in feed["priced_candidates"]] == [150]
    data = SimpleNamespace(root=tmp_path, service=service, now=NOW, slate=lambda: GAMES)
    discovery = slate_feed(data, priced=True)
    custom = [row for row in discovery if in_target_range(row["market_assessment"], 200, 300)]
    assert len(custom) == 3 and any(len(row["legs"]) == 5 for row in custom)
    saved = [row["market_assessment"]["american_odds"] for row in intelligence.ledger.records(mode="shadow")
             if row["market_assessment"]["price_kind"] == "verified_quote"]
    assert saved == [150]


def test_automatic_search_accepts_five_distinct_conditions():
    forecasts = SlateAnalysis(banks()).generate(LEGS, lengths=(5,), min_probability=.1)
    assert len(forecasts) == 1 and len(forecasts[0]["legs"]) == 5


def test_selected_slate_calibration_scores_only_strictly_later_dates():
    events = [(f"2026-03-{day:02}", int(index < observed), raw, 0., .8)
              for day in range(1, 21) for raw, observed in ((.20, 5), (.40, 7)) for index in range(10)]
    strata = [tuple(["scope:cross_game", "scope:sparse"] if i == len(events) - 1 else ["scope:cross_game"])
              for i in range(len(events))]
    report = chronological_calibration(events, strata=strata)
    assert report["calibration_window"] == ["2026-03-01", "2026-03-12"]
    assert report["holdout_window"] == ["2026-03-13", "2026-03-20"]
    assert report["holdout_rows"] == 160
    assert report["paired_brier_delta"] < 0
    assert report["live_promotion"] is False
    assert report["subgroups"]["scope:cross_game"]["raw"]["n"] == report["holdout_rows"]
    assert report["subgroups"]["scope:sparse"]["status"] == "insufficient_subgroup_evidence"
    assert chronological_calibration(events[:20])["status"] == "insufficient_evidence"
