import pandas as pd
import pytest

from src.phase44.team import ADJUSTED_FEATURES, adjusted_team_features


def _box(game_id, day, available, score=(116, 104), *, neutral=False):
    return {"game_id": game_id, "game_date": pd.Timestamp(day), "available_at": pd.Timestamp(available),
            "home_team_id": 1, "away_team_id": 2, "home_pts": score[0], "away_pts": score[1], "neutral_site": neutral,
            **{f"{side}_{field}": value for side in ("home", "away")
               for field, value in {"fga": 86, "fta": 25, "oreb": 10, "tov": 13, "fgm": 38, "fg3m": 9}.items()}}


def _fixture(key, date, cutoff):
    return {"game_id": key, "game_date": pd.Timestamp(date), "feature_cutoff": pd.Timestamp(cutoff),
            "home_team_id": 1, "away_team_id": 2}


def test_ratings_exclude_late_results_and_current_game_at_cutoff():
    history = pd.DataFrame([
        _box("late", "2026-11-01", "2026-11-04T15:00:00Z"),
        _box("known", "2026-11-02", "2026-11-03T10:00:00Z"),
        _box("current", "2026-11-04", "2026-11-04T10:00:00Z", (170, 90)),
    ])
    queries = pd.DataFrame([
        _fixture("current", "2026-11-04", "2026-11-04T13:00:00Z"),
        _fixture("next", "2026-11-05", "2026-11-05T13:00:00Z"),
    ])
    only_known = adjusted_team_features(history.loc[history.game_id.eq("known")], queries)
    all_boxes = adjusted_team_features(history, queries)
    pd.testing.assert_series_equal(all_boxes.iloc[0], only_known.iloc[0])
    assert all_boxes.loc[1, "home_adjusted_offense"] > only_known.loc[1, "home_adjusted_offense"]
    assert set(all_boxes.columns) == {"game_id", *ADJUSTED_FEATURES}


def test_adjustments_are_paired_and_neutral_site_has_no_home_advantage():
    query = pd.DataFrame([_fixture("next", "2026-11-03", "2026-11-03T13:00:00Z")])
    home = _box("known", "2026-11-02", "2026-11-03T10:00:00Z")
    standard = adjusted_team_features(pd.DataFrame([home]), query).iloc[0]
    neutral = adjusted_team_features(pd.DataFrame([home | {"neutral_site": True}]), query).iloc[0]
    assert neutral.home_adjusted_offense > standard.home_adjusted_offense
    assert neutral.away_adjusted_offense < standard.away_adjusted_offense
    assert neutral.home_adjusted_offense == pytest.approx(neutral.away_adjusted_defense)
    assert neutral.home_adjusted_defense == pytest.approx(neutral.away_adjusted_offense)


def test_teams_without_published_results_use_neutral_strengths():
    query = pd.DataFrame([_fixture("new", "2026-11-03", "2026-11-03T13:00:00Z")])
    features = adjusted_team_features(pd.DataFrame(), query).iloc[0]
    assert features.home_adjusted_offense == features.away_adjusted_offense == 0
    assert features.home_adjusted_defense == features.away_adjusted_defense == 0
