from datetime import datetime, timedelta, timezone
import json
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from src.phase1.http import Collector
from src.phase2.usage import UsageManager
from src.phase4.analysis import describe_price
from src.phase4.markets import (
    EVENTS_ENDPOINT, PROVIDER, MarketCollector, MarketStore, american_to_decimal, canonical_legs,
    decimal_to_american, fair_decimal_odds, implied_probability, market_no_vig, match_event,
    parse_event_odds, quote_availability, quote_freshness, theoretical_ev,
)

NOW = datetime(2026, 12, 4, 23, 55, tzinfo=timezone.utc)
GAME = dict(game_id="0022600314", home_team="DEN", away_team="DAL", home_team_id=10, away_team_id=20,
            tipoff_at=NOW + timedelta(minutes=5), status="scheduled")
ROSTER = [dict(player_id=1, team_id=10, player_name="Nikola Jokić"),
          dict(player_id=2, team_id=20, player_name="Anthony Davis")]
EVENT = dict(id="game-provider-1", sport_key="basketball_nba", home_team="Denver Nuggets",
             away_team="Dallas Mavericks", commence_time=GAME["tipoff_at"].isoformat())
MARKETS = ("player_points", "player_assists_alternate", "player_double_double")


def outcome(name, description="Nikola Jokic", price=1.91, point=24.5, **fields):
    return dict(name=name, description=description, price=price, point=point, **fields)


def market(key, outcomes, *, updated=NOW - timedelta(minutes=2), **fields):
    return dict(key=key, last_update=updated.isoformat(), outcomes=outcomes, **fields)


def payload(*markets, event=EVENT):
    return event | {"bookmakers": [dict(key="fanduel", markets=list(markets))]}


def quote_input(**fields):
    return dict(game_id=GAME["game_id"], player_id=1, team_id=10, opponent_id=20, sportsbook="fanduel",
                provider=PROVIDER, source_kind="provider", verified_actual=True, tipoff_at=GAME["tipoff_at"],
                published_at=NOW - timedelta(minutes=1), retrieved_at=NOW, decimal_odds=1.91,
                legs=[dict(stat="points", operator="over", threshold=24.5)]) | fields


class Clock:
    now = NOW

    def __call__(self):
        return self.now


class Transport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []
        self.request_headers = []

    def get(self, url, *, headers, timeout):
        self.urls.append(url)
        self.request_headers.append(headers)
        payload, status, response_headers = self.responses.pop(0)
        response = requests.Response()
        response.url, response.status_code = url, status
        response.headers.update(response_headers)
        response._content = json.dumps(payload).encode()
        return response

    def close(self):
        pass


def transport_stack(tmp_path, responses, clock, *, daily_credits=40):
    transport = Transport(responses)
    usage = UsageManager(tmp_path / "usage.sqlite3", {PROVIDER: dict(hosts=["api.the-odds-api.com"],
                         daily_credits=daily_credits, monthly_credits=500, daily_requests=20,
                         actual_credits_header="x-requests-last", remaining_header="x-requests-remaining",
                         remaining_unit="credits", respect_reported_credits=True)}, now=clock)
    collector = Collector(tmp_path, session=transport, now=clock, usage=usage, interval=0, retries=0,
                          cache_ttl={EVENTS_ENDPOINT: 900, f"{EVENTS_ENDPOINT}/": 90})
    return transport, usage, collector


@pytest.mark.parametrize("american,decimal", [(150, 2.5), (-200, 1.5), (-110, 1 + 100/110), (100, 2)])
def test_pricing_conversions(american, decimal):
    assert american_to_decimal(american) == pytest.approx(decimal)
    assert decimal_to_american(decimal) == american
    assert implied_probability(decimal) == pytest.approx(1 / decimal)
    assert theoretical_ev(decimal, .55, .1, .05) == pytest.approx(.55 * decimal + .15 - 1)
    assert fair_decimal_odds(.55, .1, .05) == pytest.approx(.85 / .55)
    assert fair_decimal_odds(0) is None


@pytest.mark.parametrize("invalid", (None, True, 0, 99, -99, -100.1, float("inf"), float("nan")))
def test_invalid_american_prices(invalid):
    with pytest.raises(ValueError):
        american_to_decimal(invalid)


def test_invalid_decimal_prices_and_probabilities():
    for invalid in (0, 1, None, True, float("nan")):
        with pytest.raises(ValueError):
            implied_probability(invalid)
    with pytest.raises(ValueError):
        theoretical_ev(2, .9, .2)


def test_joint_ev_requires_a_fresh_exact_verified_offer_with_applicable_rule(tmp_path):
    store = MarketStore(tmp_path, now=lambda: NOW)
    legs = canonical_legs([{"stat": "pts", "operator": ">", "threshold": 25},
                           {"stat": "reb", "operator": ">", "threshold": 5}])
    result = {"legs": legs, "probability": .4, "settlement_any_push": .2,
              "settlement": {"win": .4, "lose": .5, "reduced": .1, "all_void": 0},
              "mc_interval": [.38, .42], "donor_interval": [.29, .53]}
    rules = {"rule_id": "fixture-rule", "push_policy": "refund"}
    first = store.save(quote_input(legs=legs[:1]))
    second = store.save(quote_input(legs=legs[1:]))
    assert describe_price(result, [first, second], store, NOW, 20)["price_issue"] == "no_exact_combination_quote"
    exact = quote_input(legs=legs, decimal_odds=3, settlement_rules=rules)
    manual = store.save(exact | {"source_kind": "manual"})
    assert describe_price(result, [manual], store, NOW, 20)["theoretical_ev"] is None
    unknown_reduction = store.save(exact)
    assert describe_price(result, [unknown_reduction], store, NOW, 20)["price_issue"] == "partial_settlement_unsupported"
    supported = store.save(exact | {"settlement_rules": rules | {"combination_push_policy": "refund"}})
    estimate = describe_price(result, [supported], store, NOW, 20)
    assert estimate["theoretical_ev"] == pytest.approx(.4 * 3 + .2 - 1)
    assert estimate["conservative_ev_sensitivity"] == pytest.approx(.29 * 3 + .2 - 1)
    assert describe_price(result, [supported], store, NOW, .5)["theoretical_ev"] is None


def test_provider_parses_full_supported_outcomes_and_matches_exact_identity():
    data = payload(
        market("player_points", [outcome("Over", point=25), outcome("Under"), outcome("Over", "A Davis")]),
        market("player_assists_alternate", [outcome("5+", point=None), outcome("Under", point=4.5)]),
        market("player_double_double", [outcome("Yes", point=None), outcome("No", point=None)]),
        market("player_blocks", [outcome("Over", price=None)], status="suspended"),
        market("player_rebounds", [outcome("Over", price=0)]),
        market("player_steals", [outcome("Over")], updated=NOW + timedelta(minutes=1)),
        market("player_points_alternate", [outcome("Over", "Anthony Davis", point=13.5)]),
    )
    records = parse_event_odds(data, GAME, ROSTER, NOW)
    assert len(records) == 10
    assert {row["player_id"] for row in records} == {1, 2}
    away = next(row for row in records if row["player_id"] == 2)
    assert (away["team"], away["opponent"], away["team_id"], away["opponent_id"]) == ("DAL", "DEN", 20, 10)
    by_market = {key: [row for row in records if row["market_category"] == key] for key in MARKETS}
    assert [row["legs"][0]["threshold"] for row in by_market["player_points"]] == [25, 24.5]
    assert by_market["player_assists_alternate"][0]["legs"][0] == dict(stat="ast", operator=">=", threshold=5)
    assert by_market["player_double_double"][0]["legs"][0] == dict(stat="double_double", operator=">", threshold=.5)
    assert by_market["player_double_double"][1]["legs"][0]["operator"] == "<"
    statuses = {row["market_category"]: row["status"] for row in records}
    assert statuses["player_blocks"] == "suspended"
    assert statuses["player_rebounds"] == statuses["player_steals"] == "unavailable"
    assert all(row["verified_actual"] and not row["settlement_rules"] for row in records)


def test_wrong_event_and_ambiguous_player_are_excluded():
    assert match_event(GAME, [EVENT]) == EVENT
    assert match_event(GAME, [EVENT, EVENT | {"id": "competing"}]) is None
    assert match_event(GAME, [EVENT | {"commence_time": (NOW + timedelta(hours=2)).isoformat()}]) is None
    assert match_event(GAME, [EVENT | {"away_team": "Miami Heat"}]) is None
    event = payload(market("player_points", [outcome("Over")]))
    duplicate = dict(player_id=3, team_id=20, player_name="Nikola Jokic")
    assert parse_event_odds(event, GAME, [*ROSTER, duplicate], NOW) == []
    assert parse_event_odds(event, GAME, [*ROSTER, duplicate | {"team_id": 99}], NOW)


def test_snapshots_are_append_only_exact_and_available_as_of(tmp_path):
    store = MarketStore(tmp_path, now=lambda: NOW)
    first = store.save(quote_input())
    duplicate = store.save(quote_input())
    assert first["quote_id"] == duplicate["quote_id"]
    later = NOW + timedelta(minutes=2)
    suspension = store.save(quote_input(status="suspended", decimal_odds=None, retrieved_at=later))
    assert len(store.quotes(latest_only=False)) == 2
    assert store.quotes()[0]["quote_id"] == suspension["quote_id"]
    assert store.quotes(cutoff=NOW) == [first]
    assert store.usable_quote(GAME["game_id"], 1, first["legs"], cutoff=NOW) == first
    assert store.usable_quote(GAME["game_id"], 1, first["legs"], cutoff=later) is None
    assert quote_freshness(suspension, later) == "suspended"
    assert store.usable_quote(GAME["game_id"], 1, [dict(stat="pts", operator=">=", threshold=25)]) is None
    with pytest.raises(ValueError, match="later than retrieval"):
        store.save(quote_input(published_at=later))
    with pytest.raises(ValueError, match="timezone-aware"):
        store.save(quote_input(retrieved_at="2026-12-04 23:55:00"))


def test_freshness_provenance_isolation_and_exact_combined_prices(tmp_path):
    store = MarketStore(tmp_path, now=lambda: NOW)
    first = store.save(quote_input())
    assert quote_freshness(first, NOW) == "current"
    assert quote_freshness(first, NOW, max_age_minutes=.5) == "stale"
    cached = store.save(quote_input(retrieved_at=NOW - timedelta(minutes=6),
                                    published_at=NOW - timedelta(minutes=7)))
    assert quote_freshness(cached, NOW) == "recently_cached"
    assert quote_freshness(first, GAME["tipoff_at"]) == "closed"
    assert quote_freshness(first | {"provider_tipoff_at": NOW}, NOW) == "closed"
    manual = store.save(quote_input(source_kind="manual"))
    assert manual["verified_actual"] is False
    assert quote_availability(manual, NOW) == "manual"
    historical = store.save(quote_input(source_kind="historical", source_retrieved_at=NOW - timedelta(seconds=30)))
    assert historical["source_retrieved_at"] == (NOW - timedelta(seconds=30)).isoformat()
    assert quote_availability(historical, NOW) == "historical"
    simulated = MarketStore(tmp_path, now=lambda: NOW, environment="simulation")
    assert quote_freshness(simulated.save(quote_input(source_kind="simulation")), NOW) == "simulated"
    with pytest.raises(ValueError, match="simulation market store"):
        store.save(quote_input(source_kind="simulation"))
    combo_legs = [*first["legs"], dict(stat="ast", operator=">", threshold=5.5)]
    assert store.usable_quote(GAME["game_id"], 1, combo_legs) is None
    exact = store.save(quote_input(legs=combo_legs, decimal_odds=4.2,
                                   settlement_rules=dict(rule_id="documented-rules-v1", push_policy="all_or_nothing")))
    assert exact["legs"] == canonical_legs(combo_legs)
    assert store.usable_quote(GAME["game_id"], 1, combo_legs[::-1], require_settlement=True) == exact
    assert quote_availability(first, NOW, require_settlement=True) == "market_settlement_rules_unavailable"
    assert quote_availability(exact | {"settlement_rules": {"rule_id": " ", "push_policy": "refund"}}, NOW,
                              require_settlement=True) == "market_settlement_rules_unavailable"
    store.record_collection(GAME["game_id"], PROVIDER, "budget_exhausted", NOW)
    assert store.quote_issue(exact, NOW) == "budget_exhausted"


def test_no_vig_requires_two_comparable_sides(tmp_path):
    store = MarketStore(tmp_path, now=lambda: NOW)
    over = store.save(quote_input())
    under = store.save(quote_input(legs=[dict(stat="pts", operator="under", threshold=24.5)]))
    values = market_no_vig(over, under, at=NOW)
    assert values["first_no_vig"] == values["second_no_vig"] == .5
    assert values["overround"] == pytest.approx(2 / 1.91 - 1)
    assert market_no_vig(over, under | {"sportsbook": "draftkings"}, at=NOW) is None
    assert market_no_vig(over, under | {"retrieved_at": NOW - timedelta(seconds=1)}, at=NOW) is None
    assert market_no_vig(over, under | {"legs": [dict(stat="pts", operator="<", threshold=25)]}, at=NOW) is None


def test_optional_collector_reuses_original_retrieval_and_removes_missing_lines(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "fixture-key-for-redaction")
    clock = Clock()
    active = payload(market("player_points", [outcome("Over"), outcome("Under")]))
    transport, usage, http = transport_stack(tmp_path, [([EVENT], 200, {"x-requests-last": "0"}),
        (active, 200, {"x-requests-last": "1"}), (payload(), 200, {"x-requests-last": "0"})], clock)
    store = MarketStore(tmp_path, now=clock)
    market_data = MarketCollector(http, store, dict(enabled=True, markets=MARKETS), now=clock)
    assert market_data.refresh([GAME], {GAME["game_id"]: ROSTER})["status"] == "ok"
    assert len(transport.urls) == 2
    assert parse_qs(urlsplit(transport.urls[1]).query)["markets"] == [",".join(MARKETS)]
    assert all("fixture-key" not in url for url in transport.urls)
    assert all(headers["x-api-key"] == "fixture-key-for-redaction" for headers in transport.request_headers)
    prior = store.quotes()[0]
    clock.now += timedelta(seconds=30)
    assert market_data.refresh([GAME], ROSTER)["status"] == "ok"
    assert len(transport.urls) == 2
    assert store.quotes()[0]["retrieved_at"] == prior["retrieved_at"]
    assert len(store.quotes(latest_only=False)) == 2
    clock.now += timedelta(minutes=2)
    assert market_data.refresh([GAME], ROSTER)["status"] == "ok"
    assert len(transport.urls) == 3
    assert {row["status"] for row in store.quotes()} == {"removed"}
    assert len(store.quotes(latest_only=False)) == 4
    assert all(row["published_at"] is None for row in store.quotes())
    recorded = next(row for row in usage.summary()["providers"] if row["provider"] == PROVIDER)
    assert recorded["today"]["budgeted_credits"] == 1
    assert recorded["today"]["estimated_credits"] == 6
    assert all("fixture-key-for-redaction" not in path.read_text() for path in (tmp_path / "raw").rglob("*.json"))


def test_unconfigured_budget_and_transport_failure_degrade_to_local(tmp_path, monkeypatch):
    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    clock = Clock()
    transport, _, http = transport_stack(tmp_path, [([EVENT], 200, {})], clock, daily_credits=2)
    store = MarketStore(tmp_path, now=clock)
    assert MarketCollector(http, store, now=clock).refresh([GAME], ROSTER)["status"] == "disabled"
    market_data = MarketCollector(http, store, dict(enabled=True, markets=MARKETS), now=clock)
    assert market_data.refresh([GAME], ROSTER)["status"] == "credentials_missing"
    assert transport.urls == []
    monkeypatch.setenv("ODDS_API_KEY", "fixture-key")
    assert market_data.refresh([GAME], ROSTER)["status"] == "budget_exhausted"
    assert len(transport.urls) == 1
    assert store.quotes() == []
    assert store.collection_status(GAME["game_id"]) == "budget_exhausted"

    other = tmp_path / "failed"
    response, _, collector = transport_stack(other, [([EVENT], 200, {}), ({"message": "failed"}, 503, {})], clock)
    store = MarketStore(other, now=clock)
    market_data = MarketCollector(collector, store, dict(enabled=True, markets=MARKETS), now=clock)
    assert market_data.refresh([GAME], ROSTER)["status"] == "provider_error"
    assert len(response.urls) == 2
    assert store.quotes() == []


def test_one_discovery_and_one_multi_market_request_per_game(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "fixture-key")
    clock = Clock()
    other = GAME | dict(game_id="0022600315", home_team="LAC", away_team="MIA", home_team_id=30, away_team_id=40)
    other_event = EVENT | dict(id="game-provider-2", home_team="Los Angeles Clippers", away_team="Miami Heat")
    transport, usage, http = transport_stack(tmp_path, [([EVENT, other_event], 200, {}),
        (payload(), 200, {}), (payload(event=other_event), 200, {})], clock)
    store = MarketStore(tmp_path, now=clock)
    result = MarketCollector(http, store, dict(enabled=True, markets=MARKETS), now=clock).refresh([GAME, other], ROSTER)
    assert result["games"] == {GAME["game_id"]: "ok", other["game_id"]: "ok"}
    assert len(transport.urls) == 3
    assert usage.summary()["today"]["requests_avoided_by_batch"] == 1


def test_refresh_deadline_preserves_cached_price_and_skips_transport(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "fixture-key")
    clock = Clock()
    transport, _, http = transport_stack(tmp_path, [], clock)
    store = MarketStore(tmp_path, now=clock)
    quote = store.save(quote_input())
    result = MarketCollector(http, store, dict(enabled=True, markets=MARKETS), now=clock).refresh(
        [GAME], ROSTER, stop_before=NOW,
    )
    assert result["status"] == "refresh_deadline"
    assert transport.urls == []
    assert store.quote_issue(quote, NOW) is None


def test_transport_retries_respect_optional_deadline(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "fixture-key")
    clock = Clock()
    transport, _, http = transport_stack(tmp_path, [([EVENT], 200, {}), ({}, 503, {})], clock)
    http.retries = 2
    store = MarketStore(tmp_path, now=clock)
    result = MarketCollector(http, store, dict(enabled=True, markets=MARKETS), now=clock).refresh(
        [GAME], ROSTER, stop_before=NOW + timedelta(seconds=.5),
    )
    assert result["status"] == "refresh_deadline"
    assert len(transport.urls) == 2


def test_reported_vendor_balance_prevents_paid_request_after_cache_reuse(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "fixture-key")
    clock = Clock()
    transport, usage, http = transport_stack(tmp_path, [([EVENT], 200, {"x-requests-remaining": "2"})], clock)
    store = MarketStore(tmp_path, now=clock)
    market_data = MarketCollector(http, store, dict(enabled=True, markets=MARKETS), now=clock)
    assert market_data.refresh([GAME], ROSTER)["status"] == "budget_exhausted"
    clock.now += timedelta(seconds=30)
    assert market_data.refresh([GAME], ROSTER)["status"] == "budget_exhausted"
    assert len(transport.urls) == 1
    assert usage.summary()["today"]["blocked"] == 2


def test_key_is_never_forwarded_to_a_provider_redirect(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "fixture-key")
    clock = Clock()

    class RedirectSession(requests.Session):
        def get(self, url, **kwargs):
            response = requests.Response()
            response.url, response.status_code = url, 302
            response._next = requests.Request("GET", "https://example.com/redirected").prepare()
            return response

        def send(self, request, **kwargs):
            pytest.fail("The authorized market request must not follow redirects")

    http = Collector(tmp_path, session=RedirectSession(), now=clock, interval=0)
    store = MarketStore(tmp_path, now=clock)
    result = MarketCollector(http, store, dict(enabled=True, markets=MARKETS), now=clock).refresh([GAME], ROSTER)
    assert result["status"] == "provider_error"
