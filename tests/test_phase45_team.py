import numpy as np
import pandas as pd
import pytest

from src.phase45.team import _score_draws, score_components, team_replay


def test_pace_and_both_scoring_efficiencies_are_drawn_together():
    center = np.log([100., 1.1, 1.1])
    # Each row's pace marker determines its own two efficiency values.
    noise = np.log([[.93, 1.1, .9], [1.08, .92, 1.2]])
    actual, pace = score_components(center, noise, 100, 53)
    replay, pace_replay = score_components(center, noise, 100, 53)
    assert np.array_equal(actual, replay) and np.array_equal(pace, pace_replay)
    assert np.all(actual >= 0) and np.issubdtype(actual.dtype, np.integer)
    assert np.all(actual[:, 0] != actual[:, 1])
    assert set(np.round(pace)) == {93, 108}
    assert np.all(actual[pace < 100, 0] > actual[pace < 100, 1])
    assert np.all(actual[pace > 100, 0] < actual[pace > 100, 1])
    with pytest.raises(ValueError, match="finite"):
        score_components(center, np.array([[0., np.nan, 0.]]), 100, 53)


def test_signed_spreads_and_integer_totals_use_the_same_score_draws():
    held = pd.DataFrame([{"home_pts": 112, "away_pts": 108}])
    scores = np.array([[114, 105], [111, 112], [112, 108], [105, 108]])
    metrics, forecast, summary, actual, labels = _score_draws(held, [(scores, None)])
    assert forecast["home_minus_4.5"][0] == .25
    assert forecast["away_plus_4.5"][0] == .75
    assert forecast["home_plus_3"][0] == .75
    assert metrics["conditions"]["home_plus_3"]["mean_push_probability"] == .25
    over = metrics["conditions"]["game_over_220"]
    under = metrics["conditions"]["game_under_220"]
    assert over["mean_push_probability"] == under["mean_push_probability"] == .25
    assert np.isclose(forecast["game_over_220"] + forecast["game_under_220"] + .25, 1).all()
    assert actual["total"][0] == 220
    assert summary["total"][0] == pytest.approx(summary["home_score"][0] + summary["away_score"][0])
    assert bool(labels["game_over_220"][0]) is False


def _history():
    values = []
    for i, day in enumerate(pd.date_range("2026-01-01", periods=130)):
        values.append({"game_id": str(i), "game_date": day,
                       "available_at": (day + pd.Timedelta(days=1, hours=9)).tz_localize("UTC"),
                       "home_team_id": 1, "away_team_id": 2, "home_pts": 108 + (i % 7),
                       "away_pts": 103 + (i % 6), "neutral_site": False,
                       **{f"{side}_{field}": value for side in ("home", "away")
                          for field, value in {"fga": 88 + (i % 5), "fta": 22, "oreb": 10, "tov": 11,
                                               "fgm": 38, "fg3m": 10}.items()}})
    return pd.DataFrame(values)


def test_replay_never_uses_a_correction_published_after_holdout():
    boxes = _history()
    boxes.loc[20, "available_at"] = pd.Timestamp("2026-08-01", tz="UTC")
    before = team_replay(boxes, start="2026-05-01", end="2026-05-06", samples=100)
    changed = boxes.assign(home_pts=boxes.home_pts.mask(boxes.game_id.eq("20"), 180))
    after = team_replay(changed, start="2026-05-01", end="2026-05-06", samples=100)
    assert before["models"] == after["models"]
    assert before["fit_through"] < before["residual_period"][0] < before["holdout"][0]
