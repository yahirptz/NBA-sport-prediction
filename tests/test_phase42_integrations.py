from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
import requests

from src.court import portraits
from src.court.data import DashboardSettings
from src.phase42.markets import SlateOddsStore
from src.phase42.slate import SlateLeg


NOW = datetime(2026, 12, 5, 17, tzinfo=timezone.utc)
GAME = {"game_id": "1", "home_team": "BOS", "home_team_id": 1610612738, "away_team": "DET",
        "away_team_id": 1610612765, "status": "scheduled", "tipoff_at": (NOW + timedelta(hours=5)).isoformat()}


def test_optional_team_prices_preserve_source_and_exact_cutoff(tmp_path):
    home, away = "Boston Celtics", "Detroit Pistons"

    def outcome(name, point=0, **fields):
        return {"name": name, "price": 1.94, "point": point} | fields

    event = {"id": "source-event", "bookmakers": [{"key": "sample-book", "last_update": NOW.isoformat(), "markets": [
        {"key": "h2h", "outcomes": [outcome(home), outcome(away)]},
        {"key": "spreads", "outcomes": [outcome(home, -5.5), outcome(away, 5.5)]},
        {"key": "totals", "outcomes": [outcome("Over", 227.5), outcome("Under", 227.5)]},
        {"key": "team_totals", "outcomes": [outcome("Over", 112.5, description=away),
                                          outcome("Under", 112.5, description=away, status="suspended")]},
    ]}]}
    store = SlateOddsStore(tmp_path, now=lambda: NOW)
    assert store.save_event(event, GAME, NOW) == 7
    spread = SlateLeg("1", "spread", threshold=-5.5, team_id=GAME["home_team_id"])
    quote = store.exact([spread], NOW, tipoffs={"1": GAME["tipoff_at"]})
    assert quote["decimal_odds"] == 1.94 and quote["verified_actual"] and quote["provider_event_id"] == "source-event"
    assert quote["expected_value"] is None and not quote["settlement_terms_verified"]
    assert store.exact([spread], NOW - timedelta(seconds=1)) is None
    assert store.exact([spread], NOW, tipoffs={"1": NOW + timedelta(hours=4)}) is None


def test_manual_joint_price_requires_exact_package_and_preserves_unverified_status(tmp_path):
    other = GAME | {"game_id": "2", "tipoff_at": (NOW + timedelta(hours=6)).isoformat()}
    legs = [SlateLeg("1", "moneyline", team_id=GAME["home_team_id"]), SlateLeg("2", "game_total", threshold=210.5)]
    row = {"legs": [leg.to_dict() for leg in legs], "sportsbook": "reported example", "american_odds": "+300"}
    store = SlateOddsStore(tmp_path, now=lambda: NOW)
    assert store.save_manual([row], [GAME, other]) == 1
    quote = store.exact(list(reversed(legs)), NOW)
    assert quote["decimal_odds"] == 4 and quote["implied_probability"] == .25
    assert not quote["verified_actual"] and quote["expected_value"] is None
    assert store.exact(legs[:1], NOW) is None
    with pytest.raises(ValueError, match="scheduled pregame"):
        store.save_manual([row], [GAME, other | {"tipoff_at": NOW.isoformat()}])


def test_portrait_lookup_requires_consistent_nba_id_and_open_license(monkeypatch):
    def claim(value):
        return {"mainsnak": {"datavalue": {"value": value}}}

    def entity(identifier, files):
        return {"id": f"Q{identifier}", "claims": {"P3647": [claim(identifier)], "P18": [claim(file) for file in files]}}

    def lookup(_session, origin, **params):
        if origin == "www.wikidata.org":
            info = [entity("10", ["First.jpg"]), entity("999", ["Wrong.jpg"]), entity("30", ["Third.jpg", "Alt.jpg"]),
                    entity("40", ["Other.jpg"]), entity("50", ["Other.jpg"])]
            return {"entities": {row["id"]: row for row in info}}
        assert params["titles"] == "File:First.jpg"
        return {"query": {"pages": [{"title": "File:First.jpg", "imageinfo": [{"mime": "image/jpeg",
            "url": "https://upload.wikimedia.org/First.jpg", "descriptionurl": "https://commons.wikimedia.org/wiki/File:First.jpg",
            "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"}, "Artist": {"value": "<b>A. Author</b>"}}}]}]}}

    monkeypatch.setattr(portraits, "_request", lookup)
    result = portraits._verified_sources(None, {str(pid): str(pid) for pid in (10, 20, 30, 40, 50)})
    assert set(result) == {"player-10"}
    assert result["player-10"]["author"] == "A. Author"


def test_portrait_discovery_waits_after_wikimedia_rate_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(portraits, "current_rosters", lambda _frame: pd.DataFrame([{"player_id": 100, "player_name": "Test Player"}]))
    calls = []

    def limited(*args):
        calls.append(args)
        response = requests.Response()
        response.status_code = 429
        response.headers["Retry-After"] = "1800"
        response.raise_for_status()

    monkeypatch.setattr(portraits, "_verified_sources", limited)
    from dataclasses import replace

    settings = replace(DashboardSettings.load(), media_cache=tmp_path / "media")
    first = portraits.discover_and_cache(tmp_path, settings, None, now=NOW)
    resumed = portraits.discover_and_cache(tmp_path, settings, None, now=NOW + timedelta(minutes=2), force=True)
    assert first["retry_at"] == resumed["retry_at"] == (NOW + timedelta(minutes=30)).isoformat()
    assert len(calls) == 1 and resumed["cached"] == 0
