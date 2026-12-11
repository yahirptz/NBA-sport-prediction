from datetime import date, timedelta
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.phase2.targets import target_value
from src.phase3.dataset import _labels
from src.phase3.distribution import OutcomeDistribution
from src.phase42.models import TeamForecast, TeamScoreModel, team_design, team_history, team_threshold, train_team_candidate


class _View:
    def __init__(self, tables):
        self.tables = tables

    def read(self, name):
        return self.tables.get(name, pd.DataFrame())


def _team_boxes(days=70):
    start = date(2024, 10, 25)
    boxes, versions = [], []
    for offset in range(days):
        day = (start + timedelta(days=offset)).isoformat()
        game_id = str(offset + 1)
        versions.append({"game_id": game_id, "revision": "seed", "retrieved_at": "2026-01-01T00:00:00Z"})
        for team, other, home in ((101, 202, True), (202, 101, False)):
            boxes.append({"game_id": game_id, "game_date": day, "revision": "seed", "team_id": team,
                          "opponent_id": other, "home": home, "pts": (102 if home else 93) + offset % 13,
                          "fga": 90, "fgm": 40, "fg3a": 26, "fg3m": 9, "fta": 17, "oreb": 7,
                          "tov": 18, "neutral_site": False})
    return _View({"teams": pd.DataFrame(boxes), "box_versions": pd.DataFrame(versions)})


def test_time_aware_team_fit_and_saved_draws(tmp_path):
    view = _team_boxes()
    clock = "2025-01-06T20:00:00Z"
    history = team_history(view, clock)
    assert len(history) == 70
    assert team_history(view, "2024-10-26T09:00:00Z").empty  # Seed game enters at 6 a.m. Eastern.
    assert len(team_history(view, "2024-10-26T10:30:00Z")) == 1
    design = team_design(history)
    first = design.iloc[0]
    assert first.minimum_team_games == 5
    assert first.home_points_for == np.mean([102, 103, 104, 105, 106])
    model = TeamScoreModel.fit(history, cutoff=clock, design=design)
    game = {"game_id": "upcoming", "game_date": "2025-01-06", "tipoff_at": "2025-01-07T00:00:00Z",
            "home_team_id": 101, "away_team_id": 202}
    forecast = model.predict(game, cutoff=clock)
    scores = forecast.simulate(2_000, seed=17)
    assert scores.shape == (2_000, 2)
    assert np.issubdtype(scores.dtype, np.integer) and (scores >= 0).all()
    assert np.all(scores[:, 0] != scores[:, 1])
    payload = json.loads(json.dumps(forecast.snapshot(), allow_nan=False))
    assert np.array_equal(TeamForecast.from_snapshot(payload).simulate(2_000, seed=17), scores)
    report = forecast.summary(samples=2_000, seed=17)
    assert report["home_win"] + report["away_win"] == 1
    assert report["total"] == pytest.approx(report["home_score"] + report["away_score"])
    assert report["margin"] == pytest.approx(report["home_score"] - report["away_score"])
    assert report["validation_status"] == "experimental"
    with pytest.raises(ValueError, match="pregame cutoff"):
        model.predict(game, cutoff="2025-01-05T20:00:00Z")
    metadata = train_team_candidate(view, clock, tmp_path)
    artifact = tmp_path / f"{metadata['version']}.joblib"
    assert metadata["status"] == "fit" and artifact.is_file()
    assert joblib.load(artifact).predict(game, cutoff=clock).version == model.version


def test_team_thresholds_share_score_vectors_and_signed_spreads():
    scores = np.array([[100, 97], [110, 114], [120, 115], [101, 106]])
    assert team_threshold(scores, "moneyline")["win"] == .5
    assert team_threshold(scores, "moneyline", team="away")["win"] == .5
    assert team_threshold(scores, "spread", -3) == {"win": .25, "loss": .5, "push": .25}
    assert team_threshold(scores, "spread", 3, team="away") == {"win": .5, "loss": .25, "push": .25}
    assert team_threshold(scores, "total", 224) == {"win": .25, "loss": .5, "push": .25}
    assert team_threshold(scores, "total", 224, operator="<") == {"win": .5, "loss": .25, "push": .25}
    assert team_threshold(scores, "team_total", 106, team="away") == {"win": .5, "loss": .25, "push": .25}


def test_free_throw_targets_and_optional_rebound_components():
    box = {"ftm": 3, "fta": 4, "fgm": 5, "fga": 11, "fg3m": 2, "fg3a": 6, "pts": 15,
           "oreb": 2, "dreb": 5, "reb": 7, "ast": 5, "stl": 1, "blk": 0, "tov": 2, "minutes": 33}
    for name in ("fgm", "fg3a", "ftm", "fta", "oreb", "dreb"):
        assert target_value(name, box) == box[name]
    assert target_value("ft_pct", box) == .75
    assert target_value("ft_pct", {"ftm": 0, "fta": 0}) is None
    assert target_value("ft_pct", {"ftm": 4, "fta": 3}) is None
    assert float(_labels(pd.DataFrame([box])).loc[0, "ft_pct"]) == .75
    histories = pd.DataFrame([box | {"player_id": 1, "game_id": str(index), "game_date": f"2025-01-{index:02d}"}
                              for index in range(1, 8)])
    cutoff = "2025-01-09T17:00:00Z"
    forecast = OutcomeDistribution.fit(histories, cutoff=cutoff).forecast(1)
    samples = forecast.simulate(50, 91)
    assert (samples.ftm <= samples.fta).all()
    assert (samples.pts == 2 * samples.fgm + samples.fg3m + samples.ftm).all()
    assert (samples.oreb + samples.dreb == samples.reb).all()
    old = OutcomeDistribution.fit(histories.drop(columns=["oreb", "dreb"]), cutoff=cutoff).forecast(1)
    assert "oreb" not in old.available_targets
    with pytest.raises(ValueError, match="unavailable"):
        old.threshold("oreb", 2)
