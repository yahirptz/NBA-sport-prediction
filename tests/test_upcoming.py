from datetime import date, datetime, timezone
import json

import pandas as pd
import pytest
import requests

from src import nba_data
from src.nba_data import CACHE, SEASON, merge_history, parse_game, parse_team, snapshots, team_players, upcoming
from src.preprocess import KEY, PROCESSED, STATS, clean
from src.upcoming import forecasts, load_options, matchup_features, save_forecast, saved_forecasts, team_forecasts

NOW = datetime(2026, 11, 29, 22, tzinfo=timezone.utc)


@pytest.fixture
def record():
    return {
        "gameId": "0022600315", "gameDateTimeUTC": "2026-12-01T00:30:00Z", "gameStatus": 1,
        "gameStatusText": "7:30 pm ET", "postponedStatus": "N", "arenaName": "Toyota Center",
        "homeTeam": {"teamId": 1610612745, "teamName": "Rockets", "teamCity": "Houston", "teamTricode": "HOU"},
        "awayTeam": {"teamId": 1610612747, "teamName": "Lakers", "teamCity": "Los Angeles", "teamTricode": "LAL"},
    }


def test_parse_official_team_page_and_match_by_player_id(record):
    team_id = record["awayTeam"]["teamId"]
    embedded = {"props": {"pageProps": {"team": {
        "id": str(team_id), "scheduleSeason": SEASON, "schedule": [record],
        "roster": [{"TeamID": team_id, "SEASON": "2026", "PLAYER_ID": 17, "PLAYER": "Roster Name"},
                   {"TeamID": 6, "SEASON": "2026", "PLAYER_ID": 20, "PLAYER": "Other Team"}]}}}}
    html = f'<script id="__NEXT_DATA__" type="application/json">{json.dumps(embedded)}</script>'.encode()
    team = parse_team(html, team_id)
    history = pd.DataFrame([{"player_id": 17, "team": "DAL", "player_name": "Old Name"}])
    players, origin = team_players(team, team["games"][0]["away"], history)
    assert players == [{"player_id": 17, "player": "Roster Name"}]
    assert "NBA.com" in origin
    assert team_players(None, team["games"][0]["away"], history) == ([], "Last-known team affiliations")
    assert team_players(None, {"code": "DAL"}, history)[0][0]["player_id"] == 17


def test_central_time_filter_and_status(record):
    game = parse_game(record)
    day = date(2026, 11, 30)
    assert game["date"] == day.isoformat()
    assert "06:30 PM CST" in nba_data.local_time(game["tipoff"])
    summer = parse_game(record | {"gameDateTimeUTC": "2027-04-02T00:30:00Z"})
    assert "07:30 PM CDT" in nba_data.local_time(summer["tipoff"])
    assert upcoming([game], day, day, NOW) == [game]
    assert not upcoming([game], date(2026, 12, 1), date(2026, 12, 1), NOW)
    assert not upcoming([game], day, day, pd.Timestamp(game["tipoff"]))
    assert not upcoming([parse_game(record | {"gameStatus": 2})], day, day, NOW)
    assert not upcoming([parse_game(record | {"postponedStatus": "Y"})], day, day, NOW)
    assert not upcoming([parse_game(record | {"gameStatusText": "Cancelled"})], day, day, NOW)
    assert parse_game(record | {"gameId": "0012600315"}) is None


def row(player, game, day, season):
    return dict.fromkeys(STATS, 2) | dict(player_id=player, player_name=f"Player {player}", game_id=game,
        game_date=day, season=season, team="LAL", opponent="HOU", home=False, source="fixture")


def test_merge_keeps_first_source_and_requires_final_games(record):
    base, _ = clean(pd.DataFrame([row(1, "0022500100", "2026-03-01", "2025-26")]))
    final = parse_game(record | {"gameId": "0022600100", "gameDateTimeUTC": "2026-10-21T00:00:00Z", "gameStatus": 3})
    second = final | {"game_id": "0022600101", "tipoff": "2026-10-25T00:00:00Z", "date": "2026-10-24",
                      "home": final["home"] | {"score": 2}, "away": final["away"] | {"score": 2}}
    primary = row(1, final["game_id"], final["date"], SEASON)
    season_rows = pd.DataFrame([primary, primary, row(20, record["gameId"], "2026-11-30", SEASON)])
    archive = pd.DataFrame([dict.fromkeys([stat for stat in STATS if stat != "minutes"], 2) | {
        "game_id": game["game_id"], "player_id": str(pid), "team_id": str(game[side]["id"]),
        "opp_team_id": str(game[other]["id"]), "home": side == "home", "min": 2}
        for game in (final, second) for pid, side, other in ((1, "away", "home"), (2, "home", "away"))])
    combined = merge_history(base, season_rows, archive, [final, second, parse_game(record)], {}, NOW)
    assert not combined.duplicated(KEY).any()
    assert combined.game_id.tolist() == ["0022500100", final["game_id"], second["game_id"], second["game_id"]]
    assert combined.loc[combined.game_id.eq(final["game_id"]), "source"].item() == "fixture"
    assert combined.source.eq("nba_stats_public_archive").sum() == 2
    archive.loc[archive.game_id.eq(second["game_id"]), "pts"] = 5
    assert len(merge_history(base, season_rows, archive, [final, second], {}, NOW)) == 2


def test_cache_kept_when_network_fails(record, tmp_path, monkeypatch):
    game = parse_game(record)
    team_id = game["away"]["id"]
    monkeypatch.setattr(nba_data, "TEAM_SLUGS", {team_id: "lakers"})
    path = tmp_path / "teams" / f"{team_id}.json"
    payload = json.dumps(dict(team_id=team_id, fetched_at=NOW.isoformat(), games=[game], roster=[])).encode()
    nba_data.atomic_write(path, payload)

    def offline(url):
        raise requests.ConnectionError("offline")

    assert len(nba_data.refresh(tmp_path, fetch=offline)) == 3
    assert path.read_bytes() == payload
    schedule, _ = snapshots(tmp_path)
    assert upcoming(schedule, date(2026, 11, 30), date(2026, 11, 30), NOW)[0]["game_id"] == game["game_id"]


def test_matchup_does_not_use_intervening_or_same_day_outcomes(record):
    game = parse_game(record | {"gameDateTimeUTC": "2026-12-02T00:30:00Z"})
    raw = pd.DataFrame([row(1, f"002260000{i}", day, SEASON) | {"pts": score}
                        for i, (day, score) in enumerate([("2026-11-28", 11), ("2026-11-29", 50),
                                                           ("2026-11-30", 70), ("2026-12-01", 100)])])
    history, _ = clean(raw)
    roster = [{"player_id": 1, "player": "Verified Player"}, {"player_id": 8, "player": "Rookie"}]
    features, past = matchup_features(history, game, "away", roster, NOW)
    assert len(past) == 1
    assert features.player_id.tolist() == [1]
    assert features.mean_pts_10.item() == 11
    assert features.opponent_points_allowed_10.item() == 11
    assert features.days_rest.item() == 2
    assert features.opponent.item() == "HOU" and features.home.item() == 0
    assert pd.isna(features.pts.item())
    assert forecasts(features.iloc[:0], {}).empty
    with pytest.raises(ValueError, match="no longer eligible"):
        matchup_features(history, game, "away", roster, pd.Timestamp(game["tipoff"]))


def test_saved_forecasts_keep_timestamps_and_join_actuals(record, tmp_path):
    game = parse_game(record)
    player = {"player_id": 8, "player": "Verified Player"}
    data, _ = clean(pd.DataFrame([row(8, game["game_id"], game["date"], SEASON)]))
    path = tmp_path / "history.sqlite3"
    tipoff = pd.Timestamp(game["tipoff"])
    bundles = {stat: {"version": stat * 3} for stat in ("pts", "reb", "ast")}
    kwargs = dict(game=game, side="away", player=player, model_name="selected", bundles=bundles,
                  probabilities={"pts": .3, "reb": .5, "ast": .8}, cutoff="2026-11-28", generated_at=NOW, path=path)
    assert save_forecast(now=NOW, **kwargs) != save_forecast(now=NOW, **kwargs)
    for invalid in (tipoff, NOW.replace(hour=21)):
        with pytest.raises(ValueError, match="before scheduled tipoff"):
            save_forecast(now=invalid, **kwargs)
    saved = saved_forecasts(data, path)
    assert len(saved) == 2
    assert saved.generated_at.tolist() == [NOW.isoformat()] * 2
    assert saved.actual_pts.tolist() == [2, 2]
    assert saved.hit_pts.tolist() == [0, 0]
    assert saved.p_ast.tolist() == [.8, .8]


@pytest.mark.skipif(not (CACHE / "huggingface.parquet").exists(), reason="Operational data cache unavailable")
def test_real_cache_works_with_every_frozen_algorithm():
    schedule, rosters = snapshots()
    history = nba_data.operational_history(pd.read_parquet(PROCESSED), schedule, rosters, NOW)
    game = next(g for g in schedule if g["game_id"] == "0022600315") | {"status": 1}
    roster = rosters[game["away"]["id"]]["roster"]
    eligible = set(history.loc[history.game_date.lt("2026-11-29"), "player_id"])
    players = [player for player in roster if player["player_id"] in eligible][:2]
    features, _ = matchup_features(history, game, "away", players, NOW)
    options, unavailable = load_options()
    assert set(options) == {"selected", "logistic", "tree", "forest", "boosting", "mlp"} and not unavailable
    for bundles in options.values():
        result = forecasts(features, bundles)
        assert result.shape == (2, 3)
        assert ((result >= 0) & (result <= 1)).all().all()
        assert not result.iloc[0].equals(result.iloc[1])
    team = team_forecasts(history, game, "away", roster + [{"player_id": -1, "player": "Fixture Rookie"}],
                          options["selected"], NOW)
    assert len(team) == len(roster) + 1 and team.iloc[-1]["History flag"] == "No NBA history"
    assert pd.isna(team.iloc[-1]["P(20+ pts)"])
