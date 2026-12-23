import math

import pandas as pd
import pytest

from src.phase1.storage import timestamp
from src.phase63.defense import (
    COURT_ZONES, _adjusted_shot_observations, _annotate_position, _defender_pairs, _listed_positions,
    _prior, _role_sample, _shot_observations, _team_observations, _team_summary, _zone_rows, _zone_summary,
)


def test_strength_context_never_uses_target_day_or_future_outcome():
    records = pd.DataFrame({"team_id": [1, 1, 1, 1], "game_date": pd.to_datetime(
        ["2026-11-01", "2026-11-02", "2026-11-02", "2026-11-03"]), "points": [100, 70, 80, 95]})
    values = _prior(records, ["team_id"], ["points"], window=10, minimum=1)
    assert math.isnan(values.points.iloc[0])
    assert values.points.tolist()[1:] == [100, 100, 125]
    changed = records.assign(points=[100, 990, 920, 95])
    pd.testing.assert_series_equal(values.points.iloc[:3],
                                   _prior(changed, ["team_id"], ["points"], window=10, minimum=1).points.iloc[:3])


def test_box_rates_keep_overtime_pace_and_small_sample_limit():
    days = pd.date_range("2026-11-01", periods=8)
    rows = []
    for i, day in enumerate(days):
        game = {"game_id": str(i), "game_date": day, "neutral_site": False, "revision": "verified"}
        for side, team_id in (("home", 1), ("away", 2)):
            values = {"team_id": team_id, "pts": 110, "reb": 43, "ast": 23, "fgm": 39, "fga": 88,
                      "fg3m": 11, "fta": 24, "oreb": 10, "dreb": 33, "tov": 13, "pf": 19}
            game.update({f"{side}_{field}": value for field, value in values.items()})
        rows.append(game)
    pairs = pd.DataFrame(rows)
    minutes = pairs[["game_id", "revision"]].assign(game_minutes=[48] * 7 + [53])
    observations = _team_observations(pairs, minutes)
    home = observations.loc[observations.team_id.eq(1)]
    assert home.pace_per48.iloc[-1] == pytest.approx(home.box_possessions.iloc[-1] * 48 / 53)
    assert _team_summary(home.head(4), observations)["metrics"] == {}
    supported = _team_summary(home, observations)["metrics"]
    assert supported["points_per100"]["games"] == 8
    assert supported["points_per100"]["adjusted_games"] == 3
    assert supported["points_per100"]["adjusted"] is None
    assert supported["defensive_rebound_pct"]["observed"] == pytest.approx(33 / 43)


def test_position_attribution_keeps_unreported_future_and_same_day_positions_missing():
    roster = pd.DataFrame([
        {"player_id": 1, "team_id": 2, "position": "F", "position_source": "verified_profile",
         "retrieved_at": "2026-12-01T12:00:00Z", "available_at": "2026-12-02T00:00:00Z"},
        {"player_id": 1, "team_id": 2, "position": "G", "position_source": "verified_profile",
         "retrieved_at": "2026-12-05T12:00:00Z", "available_at": "2026-12-05T13:00:00Z"},
    ])
    at = timestamp("2026-12-04T20:00:00Z")
    positions = _listed_positions(roster, at)
    assert positions.position.tolist() == ["forward"]
    boxes = pd.DataFrame({"player_id": [1, 1, 3], "team_id": [2, 2, 2],
                          "game_id": ["early", "known", "unlisted"],
                          "game_date": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-02"])})
    assert _annotate_position(boxes, positions).position.fillna("missing").tolist() == ["missing", "forward", "missing"]


def test_inferred_role_rejects_duplicate_games_and_shrinks_adjusted_rates():
    rows = {"game_id": [f"game{i}" for i in range(5)], "minutes": [30] * 5}
    for field in ("pts", "reb", "ast", "fg3m", "fta"):
        rows[field] = [10] * 5
        rows[f"adjusted_{field}"] = [3] * 5
    frame = pd.DataFrame(rows)
    assert _role_sample(pd.concat([frame.head(2)] * 4))["metrics"] == {}
    points = _role_sample(frame)["metrics"]["pts"]
    assert points["observed_per36"] == 12
    assert points["opponent_adjusted_delta_per36"] == pytest.approx(36 * 15 / 390)


def test_shot_zone_groups_volume_adjustment_and_coverage():
    offense = {(1, "corner_three"): {"attempts": 60, "makes": 24, "games": 5, "points": 72},
               (1, "above_break_three"): {"attempts": 10, "makes": 4, "games": 3, "points": 12}}
    allowed = {(2, "corner_three"): {"attempts": 50, "makes": 20, "games": 5, "points": 60,
                                     "matched_attempts": 45, "delta_points": 9},
               (2, "above_break_three"): {"attempts": 50, "makes": 20, "games": 5, "points": 60,
                                          "matched_attempts": 29, "delta_points": 9}}
    zones = list(_zone_rows(1, 2, offense, allowed))
    assert [row["zone"] for row in zones] == list(COURT_ZONES)
    corner = zones[3]
    assert corner["player_fg_pct"] == pytest.approx(.4)
    assert corner["player_frequency"] == pytest.approx(60 / 70)
    assert corner["opponent_adjusted_delta_pps"] == pytest.approx(.1)
    assert zones[4]["opponent_adjusted_delta_pps"] is None
    assert _zone_summary(zones)["three_point_compatibility_pps"] == pytest.approx(.1)
    offense[(1, "above_break_three")]["attempts"] = 100
    assert _zone_summary(list(_zone_rows(1, 2, offense, allowed)))["compatibility_pps"] is None


def test_shooter_adjustment_ignores_target_day_and_bulk_receipt_is_late():
    shot_rows = []
    zones = ("left_corner_three", "right_corner_three")
    for i in range(6):
        for attempt in range(20):
            shot_rows.append({"game_date": f"2026-11-0{i+1}", "game_id": str(i), "player_id": 1, "opponent_id": 2,
                              "made": attempt < 10, "points": 3 if attempt < 10 else 0, "zone": zones[attempt % 2],
                              "retrieved_at": "2026-12-01T00:00:00Z"})
    source = pd.DataFrame(shot_rows)
    historical = _shot_observations(source)
    expected = _adjusted_shot_observations(historical)
    assert expected.loc[expected.game_id.eq("5"), "expected_points"].iat[0] == pytest.approx(30)
    assert expected.loc[expected.game_id.eq("5"), "delta_points"].iat[0] == pytest.approx(0)
    modified = historical.assign(points=historical.points.where(historical.game_id.ne("5"), 0))
    changed = _adjusted_shot_observations(modified)
    assert changed.loc[changed.game_id.eq("5"), "expected_points"].iat[0] == pytest.approx(30)
    assert _adjusted_shot_observations(_shot_observations(source, receipt_day=True)).expected_points.isna().all()


def test_verified_historical_defender_never_claims_a_future_assignment():
    rows = pd.DataFrame([
        {"defender_id": 3, "game_date": "2026-10-23", "game_id": "a", "pairing_type": "provider_observed",
         "opponent_id": 2, "possessions": 15, "attempts": 10, "makes": 4, "switches_on": 3},
        {"defender_id": 3, "game_date": "2026-11-05", "game_id": "b", "pairing_type": "provider_observed",
         "opponent_id": 2, "possessions": 15, "attempts": 10, "makes": 4, "switches_on": 3},
        {"defender_id": 4, "game_date": "2026-11-05", "game_id": "b", "pairing_type": "inferred",
         "opponent_id": 2, "possessions": 30, "attempts": 10, "makes": 4, "switches_on": 3},
    ])
    result = _defender_pairs(rows, (3, 4), 2)
    assert result["confirmed_defender_id"] is None
    assert result["inferred_primary_candidate_id"] == 3
    assert result["future_assignment"] == "unverified"
    assert [item["defender_id"] for item in result["historical_pairs"]] == [3]
    assert result["historical_pairs"][0]["switches_per100_partial_possessions"] == pytest.approx(20)
    assert _defender_pairs(rows, (), 2)["inferred_primary_candidate_id"] is None
