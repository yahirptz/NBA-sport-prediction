"""Daily research publication, verified settlement, and paper performance."""

from types import SimpleNamespace

import pandas as pd
import pytest

from src.phase1.storage import ParquetStore
from src.phase42.advanced import TABLES
from src.phase42.markets import SlateOddsStore
from src.phase5.store import AnalysisStore
from src.phase65.archive import DailyArchive, _match_quote, refresh_settlements
from src.phase65.memory import lessons, sync


GAME = "0022600991"
BEFORE = "2026-12-19T23:55:00Z"
TIP = "2026-12-20T00:00:00Z"
FINAL = "2026-12-20T03:00:00Z"


def _game(status="scheduled"):
    return {"game_id": GAME, "game_date": "2026-12-19", "status": status, "home_team_id": 1,
            "away_team_id": 2, "tipoff_at": TIP, "retrieved_at": BEFORE if status == "scheduled" else FINAL,
            "completed_at": FINAL if status == "final" else None, "overtime_periods": 0}


def _leg(**changes):
    return {"game_id": GAME, "player_id": 9, "team_id": 1, "market_type": "player_prop", "stat": "pts",
            "operator": ">=", "threshold": 4, "period": "full_game"} | changes


def _forecast(*legs, **changes):
    return {"legs": list(legs), "probability": .7, "model_version": "fixture-v1", "cutoff_at": BEFORE,
            "analyst": "Fixture", "research": {"headline": "Saved analysis"}} | changes


def _quote(leg, *, observed=BEFORE, decimal=2.5, kind="provider"):
    return {"legs": [leg], "decimal_odds": decimal, "sportsbook": "Fixture book", "provider": "fixture",
            "published_at": observed, "retrieved_at": observed, "source_kind": kind, "verified_actual": kind == "provider",
            "tipoffs": {GAME: TIP}, "status": "active"}


def _final_box(store, *, points=4, revision="official", receipt=FINAL):
    store.append({"games": pd.DataFrame([_game("final") | {"retrieved_at": receipt}]),
                  "box_versions": pd.DataFrame([{"game_id": GAME, "revision": revision, "retrieved_at": receipt}]),
                  "teams": pd.DataFrame([{"game_id": GAME, "revision": revision, "team_id": team, "pts": score}
                                         for team, score in ((1, points), (2, 3))]),
                  "players": pd.DataFrame([{"game_id": GAME, "revision": revision, "team_id": team, "player_id": pid,
                                            "played": played, "pts": score, "minutes": minutes, "reb": 0, "ast": 0,
                                            "fg3m": threes}
                                           for team, pid, played, score, minutes, threes in ((1, 9, True, points, 17, 0),
                                               (1, 10, False, 0, 0, 0), (2, 20, True, 3, 30, 1))])})


def _events():
    scoring = [(1, {"player_id": 9, "team_id": 1, "is_field_goal": True, "made": True, "shot_value": 2}),
               (2, {"player_id": 20, "team_id": 2, "is_field_goal": True, "made": True, "shot_value": 3}),
               (4, {"player_id": 9, "team_id": 1, "is_field_goal": True, "made": True, "shot_value": 2})]
    plays = scoring + [(i, {"action_type": "period", "sub_type": "end", "clock_seconds": 0}) for i in range(1, 5)]
    return [dict(event_id=i, game_id=GAME, game_date="2026-12-19", period=period, retrieved_at=FINAL, completed_at=FINAL,
                 source_kind="fixture", revision="events")
            | payload for i, (period, payload) in enumerate(sorted(plays, key=lambda item: (item[0], "action_type" in item[1])), 1)]


def _settings(root):
    return SimpleNamespace(phase1=SimpleNamespace(root=root), environment="production")


def test_publication_is_pre_game_period_exact_and_immutable(tmp_path):
    archive = DailyArchive(tmp_path, now=lambda: BEFORE)
    leg = _leg()
    normal = _forecast(leg, market_quote=_quote(leg))
    future = _forecast(_leg(threshold=8), cutoff_at=TIP)
    combined = _forecast(leg, _leg(period="q1"))
    first = archive.publish([_game()], [normal, future, combined])
    assert first["published"] == 2 and len(first["excluded"]) == 1
    assert archive.publish([_game()], [normal | {"probability": .9, "analysis_run_id": "another"}])["duplicates"] == 1
    assert archive.publish([_game()], [normal], now=TIP)["published"] == 0
    full, combo = sorted(archive.history(), key=lambda row: len(row["legs"]))
    assert full["probability"] == .7 and full["odds"]["original"]["decimal_odds"] == 2.5
    assert full["slate_date"] == "2026-12-19" and combo["odds"]["original"] is None
    assert _match_quote(_quote(leg), [_leg(period="q1")], {GAME: _game()}, pd.Timestamp(BEFORE)) is None
    assert archive.history(start="2026-12-20", end="2026-12-20") == []


def test_cached_manual_and_reported_prices_remain_separate_from_closing(tmp_path):
    archive = DailyArchive(tmp_path, now=lambda: BEFORE)
    leg = _leg()
    identity, = archive.publish([_game()], [_forecast(leg, market_quote=_quote(leg))])["ids"]
    after = "2026-12-19T23:56:00Z"
    manual = archive.save_manual_odds(identity, sportsbook="Observed sportsbook", american_odds=185, now=after)
    assert manual["price_kind"] == "reported_quote"
    before_close = "2026-12-19T23:58:00Z"
    market = SlateOddsStore(tmp_path)
    market.save_provider_quotes([_quote(leg, observed=before_close, decimal=2.0)], [_game()], before_close)
    storage = ParquetStore(tmp_path)
    assert refresh_settlements(_settings(tmp_path), storage.view(), before_close)["prices"] == 1
    assert archive.history(now=before_close)[0]["odds"]["current"]["decimal_odds"] == 2.0
    past = archive.history(now=FINAL)[0]["odds"]
    assert past["closing"] is None and past["clv"] is None
    assert past["last_verified_pregame"]["decimal_odds"] == 2.0
    exact = _match_quote(_quote(leg, observed=before_close, decimal=2.0) | {"is_closing": True},
                         [leg], {GAME: _game()}, pd.Timestamp(before_close))
    with archive._write() as database:
        archive._write_price(database, identity, exact)
    assert archive.history(now=FINAL)[0]["odds"]["clv"] == pytest.approx(.25)
    with pytest.raises(ValueError, match="before the forecast locks"):
        archive.save_manual_odds(identity, sportsbook="Observed sportsbook", american_odds=185, now=TIP)


def test_live_grading_waits_for_complete_periods_preserves_revisions_and_counts_paper(tmp_path):
    archive = DailyArchive(tmp_path, now=lambda: BEFORE)
    main = _leg()
    full = _forecast(main, market_quote=_quote(main), research={"conditions": [{"leg": main,
                     "context": {"recent_minutes_mean_10": 21}}]})
    quarter = _forecast(_leg(period="q1", threshold=2, operator=">"))
    void = _forecast(_leg(player_id=10))
    loss = _forecast(_leg(threshold=9))
    combo = _forecast(main, _leg(period="q1", threshold=2))
    output = archive.publish([_game()], [full, quarter, void, loss, combo])
    assert output["published"] == 5
    storage = ParquetStore(tmp_path)
    _final_box(storage)
    assert refresh_settlements(_settings(tmp_path), storage.view(), FINAL)["updated"] == 5
    assert sum(row["status"] == "pending" for row in archive.history(now=FINAL)) == 2
    assert refresh_settlements(_settings(tmp_path), storage.view(), FINAL)["updated"] == 0
    storage.append({TABLES["events"]: pd.DataFrame(_events())})
    later = "2026-12-20T03:01:00Z"
    assert refresh_settlements(_settings(tmp_path), storage.view(), later)["updated"] == 2
    report = archive.performance(now=later)
    assert {key: report["overall"][key] for key in ("won", "lost", "push", "void", "pending")} == {
        "won": 2, "lost": 1, "push": 1, "void": 1, "pending": 0}
    assert report["overall"]["units"] == 1.5 and report["overall"]["priced_settled"] == 1
    assert report["by_period"]["q1"]["push"] == 1
    assert report["calendar"]["2026-12-19"]["forecasts"] == 5
    old = next(row for row in archive.history(now=later) if row["market_quote"])
    assert old["settlement"]["review"]["measurements"][0]["actual_minus_expected"] == -4
    assert {lesson["result"]["status"] for lesson in archive.lessons([main], now=later)} == {"won"}
    correction = "2026-12-20T03:02:00Z"
    _final_box(storage, points=2, revision="corrected", receipt=correction)
    refresh_settlements(_settings(tmp_path), storage.view(), correction)
    revised = next(row for row in archive.history(now=correction) if row["market_quote"])
    assert revised["status"] == "lost" and revised["probability"] == old["probability"]
    assert next(row for row in archive.history(now=later) if row["market_quote"])["status"] == "won"


def test_team_spread_moneyline_and_period_total_use_their_exact_score(tmp_path):
    archive = DailyArchive(tmp_path, now=lambda: BEFORE)
    spread = _leg(player_id=None, market_type="spread", stat="margin", threshold=-1, operator=">")
    money = _leg(player_id=None, market_type="moneyline", stat="win", threshold=0, operator=">")
    h1 = _leg(player_id=None, team_id=None, market_type="game_total", stat="points", period="h1", threshold=4, operator=">")
    assert archive.publish([_game()], [_forecast(leg) for leg in (spread, money, h1)])["published"] == 3
    storage = ParquetStore(tmp_path)
    _final_box(storage)
    storage.append({TABLES["events"]: pd.DataFrame(_events())})
    assert refresh_settlements(_settings(tmp_path), storage.view(), FINAL)["updated"] == 3
    results = {row["legs"][0]["market_type"]: row["settlement"]["legs"][0] for row in archive.history(now=FINAL)}
    assert results["spread"]["status"] == "push" and results["spread"]["actual_value"] == 1
    assert results["moneyline"]["status"] == "won"
    assert results["game_total"]["status"] == "won" and results["game_total"]["actual_value"] == 5


def test_daily_review_is_incremental_analyst_memory_and_respects_as_of(tmp_path):
    archive = DailyArchive(tmp_path, now=lambda: BEFORE)
    analyst = AnalysisStore(tmp_path)
    leg = _leg()
    candidate = _forecast(leg, research={"conditions": [{"leg": leg,
        "expected": {"minutes": {"mean": 20., "p10": 15., "p90": 23.}}}]})
    assert archive.publish([_game()], [candidate])["published"] == 1
    storage = ParquetStore(tmp_path)
    _final_box(storage)
    refresh_settlements(_settings(tmp_path), storage.view(), FINAL)
    assert sync(archive, analyst, BEFORE)["scanned"] == 0
    assert sync(archive, analyst, FINAL) == {"scanned": 1, "saved": 1}
    assert sync(archive, analyst, FINAL) == {"scanned": 0, "saved": 0}
    saved, = lessons(analyst, [leg], FINAL)
    assert saved["result"]["status"] == "won"
    assert saved["review"]["measurements"][0]["source"] == "published_daily_opportunity_estimate"
    assert not lessons(analyst, [leg], BEFORE)
    assert not analyst.history()
