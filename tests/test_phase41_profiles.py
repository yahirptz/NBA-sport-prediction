"""Local-only player, opponent and injury analytics."""
from datetime import datetime, timezone

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.court.data import hit_splits, teammate_splits
from src.phase1.storage import ParquetStore
from src.phase1.validation import TEAM_IDS
from src.phase3.distribution import OutcomeDistribution
from src.phase4.analysis import AnalysisStore, _donors
from test_phase4_joint import _history

NOW = datetime(2026, 3, 1, 18, tzinfo=timezone.utc)
TIPOFF = "2026-03-01T23:30:00Z"


def _dataset(root):
    game = {"game_id": "profile-game", "tipoff_at": TIPOFF, "status": "scheduled", "home_team": "BOS", "away_team": "NYK",
            "home_team_id": TEAM_IDS["BOS"], "away_team_id": TEAM_IDS["NYK"], "season": "2025-26"}
    history = _history().assign(revision="seed", player_name="Fixture Player", team="BOS", team_id=TEAM_IDS["BOS"],
                                opponent="NYK", opponent_id=TEAM_IDS["NYK"], season="2025-26", usage_pct=.2)
    roster = pd.DataFrame([{"player_id": 1, "player_name": "Fixture Player", "team": "BOS", "team_id": TEAM_IDS["BOS"],
                            "season": "2025-26", "retrieved_at": NOW.isoformat(), "snapshot_id": "roster-1",
                            "position": "Guard", "jersey_number": "7"}])
    injury = {"game_id": game["game_id"], "report_id": "injury-1", "player_id": 2, "player_name": "Fixture Teammate",
              "status": "questionable", "availability": "uncertain", "description": "Recorded fixture designation",
              "retrieved_at": NOW.isoformat(), "published_at": NOW.isoformat(), "team_id": TEAM_IDS["BOS"]}
    teams = []
    for code, other in (("BOS", "NYK"), ("NYK", "BOS")):
        teams.append({"team": code, "opponent": other, "team_id": TEAM_IDS[code], "opponent_id": TEAM_IDS[other],
                      "game_id": "g0", "game_date": "2026-01-01", "season": "2025-26", "revision": "seed",
                      "pts": 112 if code == "BOS" else 109, "reb": 43, "ast": 24, "fg3m": 11, "pace": 98.1,
                      "off_rating": 113.7, "def_rating": 111.3})
    ParquetStore(root).append({"players": history, "games": pd.DataFrame([game]), "rosters": roster,
                               "injuries": pd.DataFrame([injury]), "teams": pd.DataFrame(teams),
                               "box_versions": pd.DataFrame({"game_id": history.game_id.unique(), "revision": "seed",
                                                             "retrieved_at": NOW.isoformat()})})
    forecast = OutcomeDistribution.fit(history, cutoff=NOW).forecast(1)
    player = {"player_id": 1, "player_name": "Fixture Player", "team": "BOS", "availability": "confirmed_available",
              "donors": _donors(forecast), "projections": forecast.summary(), "context": {}, "seed": 42,
              "validated_projections": {"pts": {"expected": 14.5, "lower": 8.0, "upper": 24.0}}}
    AnalysisStore(root).save({"snapshot_id": 1, "game": game, "stage": "initial", "cutoff_at": NOW.isoformat(),
                              "players": [player], "simulations": 10_000, "method": "phase4_regularized_joint"})


def _app(root, expression):
    return AppTest.from_string(
        "from src.court.data import DashboardData\n"
        "from src.court.profiles import render_injuries, render_players, render_teams\n"
        "from src.phase2.config import ServiceSettings\n"
        f"d = DashboardData(ServiceSettings.load(root={str(root)!r}), now={NOW.isoformat()!r})\n"
        f"{expression}\n",
        default_timeout=15,
    ).run()


def test_hit_rates_count_observed_values_and_exclude_strict_pushes():
    history = pd.DataFrame({"pts": [22, 25, 28, float("nan")], "season": ["2025-26"] * 4,
                            "home": [False, True, True, False], "opponent": ["BOS", "ATL", "BOS", "BOS"]})
    strict = {row["Period"]: row for row in hit_splits(history, "pts", ">", 25, season="2025-26", opponent="BOS")}
    assert strict["Current season"]["Hits"] == "1/3"
    assert strict["Home"]["Hits"] == "1/2"
    assert strict["vs BOS"]["Hits"] == "1/2"
    inclusive = hit_splits(history, "pts", ">=", 25)[0]
    assert inclusive["Hits"] == "2/3"


def test_teammate_splits_require_verified_explicit_dnp_samples():
    played = pd.DataFrame({"game_id": ["a", "b", "c", "d", "e"], "team_id": [1] * 5, "minutes": [30, 28, 35, 32, 40]})
    boxes = pd.DataFrame({"game_id": ["a", "b", "c", "d"], "team_id": [1] * 4, "player_id": [8] * 4,
                          "played": [True, True, False, False]})
    assert teammate_splits(played, boxes, 8, minimum=3) is None
    split = teammate_splits(played, boxes, 8, minimum=2)
    assert [row["Appearances"] for row in split] == [2, 2]
    assert [row["minutes"] for row in split] == [29, 33.5]


def test_profile_threshold_and_team_navigation_do_not_access_network(tmp_path, monkeypatch):
    def unexpected_request(*args, **kwargs):
        raise AssertionError("Dashboard requested an external endpoint")

    monkeypatch.setattr("requests.sessions.Session.request", unexpected_request)
    _dataset(tmp_path)
    player = _app(tmp_path, "render_players(d, player_id=1, game_id='profile-game', statistic='pts', threshold=22, operator='>=')")
    assert not player.exception
    assert player.number_input[0].value == 22
    assert any("Validated model projection" in item.value for item in player.caption)
    rates = next(item.value for item in player.dataframe if "Historical rate" in item.value)
    assert "2/5" in rates.Hits.tolist()
    player.number_input[0].set_value(26).run()
    assert not player.exception
    rates = next(item.value for item in player.dataframe if "Historical rate" in item.value)
    assert "0/5" in rates.Hits.tolist()
    teams = _app(tmp_path, "render_teams(d, team='BOS')")
    assert not teams.exception
    allowed = next(item.value for item in teams.dataframe if "Statistic" in item.value)
    assert allowed.loc[allowed.Statistic.eq("Points allowed"), "Last 10 average"].iloc[0] == 109
    injuries = _app(tmp_path, "render_injuries(d)")
    assert not injuries.exception
    assert any("Fixture Teammate" in item.value.Player.tolist() for item in injuries.dataframe)
