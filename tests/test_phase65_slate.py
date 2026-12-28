"""Exercise the daily worker from a saved official snapshot to a durable paper forecast."""

import pandas as pd

from src.phase1.storage import ParquetStore, timestamp
from src.phase2.config import ServiceSettings
from src.phase2.ledger import Ledger
from src.phase42.slate import SlateLeg
from src.phase65.archive import DailyArchive
from src.phase65.publish import refresh
from src.phase65.slate import scan


AT = timestamp("2026-12-27T20:00:00Z")
GAME = {"game_id": "0022600446", "game_date": "2026-12-27", "season": "2026-27", "status": "scheduled",
        "tipoff_at": "2026-12-27T21:00:00Z", "retrieved_at": "2026-12-27T19:50:00Z",
        "home_team_id": 1, "away_team_id": 2, "home_team": "BOS", "away_team": "POR"}


def test_saved_binary_forecast_preserves_exact_under_event_without_any_price(tmp_path):
    store = ParquetStore(tmp_path)
    settings = ServiceSettings.load(root=tmp_path)
    store.append({"games": pd.DataFrame([GAME])})
    ledger = Ledger(tmp_path, now=lambda: AT)
    ledger.save_snapshot(GAME, "initial", [{"player_id": 10, "player_name": "Practice Player", "team_id": 1,
        "opponent_id": 2, "historical_appearances": 30, "availability": "missing", "predictions": [
            {"target": "pts", "threshold": 20, "comparison": ">=", "kind": "model", "probability": .3,
             "model_name": "test", "model_version": "test-model-v1"}]}], freshness={"data_cutoff_at": AT.isoformat()})
    result = scan(settings, "2026-12-27", view=store.view(), now=AT)
    assert result["coverage"]["eligible_players"] == 1 and result["external_requests"] == 0
    forecast, = result["candidates"]
    leg, = forecast["legs"]
    assert (leg["operator"], leg["threshold"], forecast["probability"]) == ("<=", 19., .7)
    assert SlateLeg.parse(leg).masks(20) == (False, False)
    assert forecast["market_quote"] is None
    assert not DailyArchive(tmp_path).path.is_file()
    assert not (tmp_path / "phase4-markets.sqlite3").exists()
    assert refresh(settings, store.view(), AT, clock=lambda: AT)["published"] == 1
    assert refresh(settings, store.view(), AT, clock=lambda: AT)["published"] == 0
    saved, = DailyArchive(tmp_path).history(start="2026-12-27", now=AT)
    assert saved["status"] == "pending"
    assert saved["research"]["conditions"][0]["risks"]


def test_a_late_scan_keeps_the_schedule_and_does_not_generate_a_forecast(tmp_path):
    settings = ServiceSettings.load(root=tmp_path)
    store = ParquetStore(tmp_path)
    store.append({"games": pd.DataFrame([GAME])})
    result = scan(settings, "2026-12-27", view=store.view(), now="2026-12-27T21:10:00Z")
    assert result["coverage"]["scheduled"] == 1
    assert not result["candidates"]
