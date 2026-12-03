import pandas as pd
import pytest

from src.phase1.features import FeatureBuilder, derive_player_statistics


def query(**changes):
    return {
        "game_id": "target", "game_date": "2026-11-07", "season": "2026-27", "player_id": 1,
        "team_id": 11, "opponent_id": 12, "home": True,
        "tipoff_at": "2026-11-08T00:30:00Z", "cutoff_at": "2026-11-07T23:30:00Z", **changes,
    }


def player(game_id, day, pts=12, **changes):
    return {
        "game_id": game_id, "game_date": day, "season": "2026-27", "player_id": 1,
        "team_id": 11, "opponent_id": 12, "home": True, "minutes": 30,
        "played": True, "pts": pts, "reb": 5, "ast": 4, **changes,
    }


def teams(game_id, day, score=100, opponent_score=90, **changes):
    own = {
        "game_id": game_id, "game_date": day, "season": "2026-27", "team_id": 11,
        "opponent_id": 12, "home": True, "pts": score, "reb": 40, "ast": 23, "fg3m": 10,
        "fga": 80, "fgm": 38, "fg3a": 30, "oreb": 11, "dreb": 29, "tov": 15,
        "stl": 7, "blk": 6, "pace": 98, "off_rating": 105.2, "def_rating": 102.5, **changes,
    }
    return [own, {**own, "team_id": 12, "opponent_id": 11, "home": not own["home"],
                  "pts": opponent_score, "fgm": 34, "oreb": 8, "dreb": 32}]


def injury(game_id, player_id, status, published_at, **changes):
    return {"game_id": game_id, "team_id": 11, "player_id": player_id, "availability": status,
            "published_at": published_at, "retrieved_at": "2026-12-01T00:00:00Z", **changes}


def features(players=(), team_rows=(), request=None, **options):
    return FeatureBuilder(players, team_rows, **options).build([request or query()]).iloc[0]


def test_only_prior_known_games_and_same_day_requires_observed_final():
    available = player("precise", "2026-11-07", 15, completed_at="2026-11-07T23:20:00Z",
                       tipoff_at="2026-11-07T21:00:00Z")
    players = [
        player("legacy", "2026-11-06", 11, retrieved_at="2026-12-02T01:00:00Z"),
        available,
        player("undated-final", "2026-11-07", 80),
        player("unfinished", "2026-11-07", 80, completed_at="2026-11-07T23:31:00Z"),
        player("later-published", "2026-11-06", 80, completed_at="2026-11-07T00:00:00Z",
               published_at="2026-11-07T23:31:00Z"),
        player("on-cutoff", "2026-11-07", 80, observed_at="2026-11-07T23:30:00Z"),
        player("future", "2026-11-08", 80),
        player("future-season", "2026-11-06", 80, season="2027-28"),
        player("target", "2026-11-07", 80, completed_at="2026-11-07T22:00:00Z"),
        player("invalid-time", "2026-11-06", 80, completed_at="2026-11-07T23:15:00"),
    ]
    row = features(players)
    assert row["player_games_prior"] == 2
    assert row["mean_pts_3"] == 13
    assert row["mean_pts_season"] == 13
    assert row["std_pts_3"] == pytest.approx(2**0.5 * 2)
    assert row["trend_pts_3"] == 4
    assert row["player_days_since_previous_game"] == 0


def test_earlier_cutoff_excludes_outcomes_before_game_day_but_after_cutoff():
    players = [player("through-midnight", "2026-11-06", 11),
               player("later-than-query", "2026-11-06", 99, observed_at="2026-11-07T03:59:00Z")]
    row = features(players, request=query(cutoff_at="2026-11-07T03:58:00Z"))
    assert row["player_games_prior"] == 0
    assert pd.isna(row["mean_pts_career"])


def test_previous_date_alone_does_not_prove_a_late_game_finished_by_midnight():
    players = [player("late-west", "2026-11-06", 41, tipoff_at="2026-11-07T03:30:00Z"),
               player("verified", "2026-11-06", 16, observed_at="2026-11-07T04:40:00Z")]
    builder = FeatureBuilder(players, [])
    cutoffs = [query(cutoff_at="2026-11-07T05:05:00Z"), query(cutoff_at="2026-11-07T11:00:00Z")]
    early, morning = builder.build(cutoffs).to_dict("records")
    assert early["player_games_prior"] == 1
    assert early["mean_pts_career"] == 16
    assert morning["player_games_prior"] == 2


def test_revisions_and_tombstones_are_applied_at_their_own_observation_times():
    data = [
        player("corrected", "2026-11-05", 30, observed_at="2026-11-06T02:00:00Z"),
        player("corrected", "2026-11-05", 34, observed_at="2026-11-07T11:00:00Z"),
        player("removed", "2026-11-05", 6, observed_at="2026-11-06T02:00:00Z"),
        player("removed", "2026-11-05", 6, observed_at="2026-11-07T11:00:00Z", deleted=True),
        player("changed-to-dnp", "2026-11-05", 9, observed_at="2026-11-06T02:00:00Z"),
        player("changed-to-dnp", "2026-11-05", 9, observed_at="2026-11-07T11:00:00Z", played=False),
    ]
    builder = FeatureBuilder(data, [])
    early, late = builder.build([query(cutoff_at="2026-11-07T10:00:00Z"), query()]).to_dict("records")
    assert early["mean_pts_career"] == 15
    assert early["player_games_prior"] == 3
    assert late["mean_pts_career"] == 34
    assert late["player_games_prior"] == 1


def test_summaries_zero_missing_hit_rates_and_joint_outcomes():
    players = [
        player("prior-season", "2026-04-01", 24, season="2025-26", home=False, started=False),
        player("a", "2026-11-04", 0, ast=0, started=True, fga=0, fgm=0, fg3a=0, fg3m=0, fta=0, ftm=0),
        player("b", "2026-11-05", 15, ast=10, reb=12, started=True, fga=10, fgm=6, fg3a=3, fg3m=2, fta=2, ftm=1),
        player("c", "2026-11-06", 21, ast=None, reb=2, started=None),
    ]
    row = features(players, thresholds={"ast": [1, 4.5], "pts_reb": [25]})
    assert row["mean_pts_3"] == 12
    assert row["median_pts_3"] == 15
    assert row["min_pts_3"] == 0
    assert row["max_pts_3"] == 21
    assert row["n_ast_3"] == 2
    assert row["hit_ast_1_3"] == 0.5
    assert row["hit_ast_4p5_3"] == 0.5
    assert row["hit_pts_reb_25_3"] == pytest.approx(1 / 3)
    assert row["mean_pts_previous_season"] == 24
    assert row["mean_pts_away"] == 24
    assert row["mean_pts_starter"] == 7.5
    assert row["mean_pts_bench"] == 24
    assert row["mean_pts_vs_opponent"] == 15
    assert row["n_fg_pct_3"] == 1
    assert row["mean_efg_pct_3"] == 0.7
    joint = derive_player_statistics(players).set_index("game_id")
    assert joint.loc["b", "pts_reb_ast"] == 37
    assert joint.loc["b", "triple_double"] == 1
    assert pd.isna(joint.loc["c", "pts_reb_ast"])
    assert pd.isna(joint.loc["a", "fg_pct"])


def test_roster_snapshot_replaces_membership_and_report_scope_replaces_old_injuries():
    players = [
        player("prior-1", "2026-11-01", 12, player_id=2, started=True, fga=10, fta=3, tov=1, usage_pct=.2),
        player("prior-2", "2026-11-03", 18, player_id=2, started=True, fga=10, fta=3, tov=1, usage_pct=.2),
        player("prior-3", "2026-11-06", 15, player_id=2, started=False, fga=10, fta=3, tov=1, usage_pct=.2),
        player("prior-team", "2026-10-25", 60, player_id=2, team_id=21, opponent_id=22, started=True),
    ]
    old, latest, future = ("2026-11-05T12:00:00Z", "2026-11-07T11:00:00Z", "2026-11-08T01:00:00Z")
    rosters = [{"snapshot_id": stamp, "retrieved_at": stamp, "team_id": 11, "player_id": pid}
               for stamp, ids in ((old, [2, 8]), (latest, [1, 2, 3, 4]), (future, [1, 8])) for pid in ids]
    early, late = "2026-11-07T12:00:00Z", "2026-11-07T14:00:00Z"
    report_one = {"report_id": "early"}
    report_two = {"report_id": "later"}
    reports = [
        injury("target", None, None, early, submission_status="submitted", **report_one),
        injury("target", 4, "confirmed_unavailable", early, **report_one),
        injury("target", None, None, late, submission_status="submitted", **report_two),
        injury("target", 1, "uncertain", late, **report_two),
        injury("target", 2, "confirmed_unavailable", late, **report_two),
        injury("target", 8, "confirmed_unavailable", late, **report_two),
        injury("target", None, None, future, submission_status="no_players_to_report", report_id="after-tip"),
        injury("target", 3, "confirmed_available", late, report_id="unmatched"),
    ]
    row = features(players, rosters=rosters, injuries=reports)
    assert row["player_availability"] == "uncertain"
    assert row["teammate_roster_count"] == 3
    assert row["teammates_with_reported_availability"] == 1
    assert row["teammates_with_missing_availability"] == 2
    assert row["confirmed_unavailable_teammates_observed"] == 1
    assert row["missing_teammate_regular_starter_observed"] == 1
    assert row["missing_teammate_pts_observed"] == 15
    assert row["missing_teammate_offensive_involvement_observed"] == pytest.approx(12.32)
    assert row["team_games_since_roster_join_observed"] == 0


def test_latest_non_submission_leaves_availability_missing():
    early, late = "2026-11-07T12:00:00Z", "2026-11-07T14:00:00Z"
    reports = [
        injury("target", 1, "confirmed_available", early, report_id="first"),
        injury("target", None, None, early, report_id="first", submission_status="submitted"),
        injury("target", None, None, late, report_id="second", submission_status="not_yet_submitted"),
    ]
    row = features(injuries=reports)
    assert row["player_availability"] == "missing"
    assert pd.isna(row["confirmed_unavailable_teammates_observed"])
    assert pd.isna(row["missing_teammate_minutes_observed"])


def test_actual_and_unpublished_confirmed_lineups_are_not_pregame_information():
    base = {"game_id": "target", "team_id": 11, "player_id": 1, "started": True}
    rows = [
        base | {"status": "actual", "published_at": "2026-11-07T22:00:00Z"},
        base | {"status": "confirmed", "published_at": "2026-11-08T00:10:00Z"},
        base | {"status": "confirmed", "observed_at": "2026-11-07T21:00:00Z"},
    ]
    assert features(lineups=rows)["pregame_lineup_status"] == "unknown"
    rows.append(base | {"status": "projected", "published_at": "2026-11-07T21:01:00Z"})
    assert features(lineups=rows)["pregame_lineup_status"] == "projected"
    rows.append(base | {"status": "confirmed", "published_at": "2026-11-07T21:30:00Z"})
    row = features(lineups=rows)
    assert row["pregame_expected_starter"]
    assert row["pregame_lineup_status"] == "confirmed"


def test_opponent_context_and_workload_only_use_eligible_team_finals():
    older = teams("a", "2026-11-03", score=102, opponent_score=105, home=False, overtime_periods=0)
    latest = teams("b", "2026-11-06", score=94, opponent_score=109, home=False, fgm=45, fga=100,
                   venue_timezone="America/Los_Angeles", venue_latitude=34.043, venue_longitude=-118.267,
                   game_minutes=53, overtime_periods=1)
    not_yet = teams("c", "2026-11-07", score=170, opponent_score=172, completed_at="2026-11-08T00:15:00Z")
    request = query(venue_timezone="America/New_York", venue_latitude=40.750, venue_longitude=-73.993)
    row = features([player("a", "2026-11-03", minutes=42)], older + latest + not_yet, request=request)
    assert row["opponent_game_samples_3"] == 2
    assert row["opponent_points_allowed_3"] == 98
    assert row["opponent_rebounds_allowed_3"] == 40
    assert row["opponent_field_goal_pct_allowed_3"] == pytest.approx(83 / 180)
    assert row["opponent_win_3"] == 1
    assert row["opponent_points_allowed_season_home"] == 98
    assert pd.isna(row["opponent_points_allowed_same_venue_season"])
    assert row["player_days_since_previous_game"] == 4
    assert row["team_days_since_previous_game"] == 1
    assert row["team_back_to_back"]
    assert not row["player_back_to_back"]
    assert row["player_previous_minutes"] == 42
    assert row["team_previous_overtime_minutes"] == 5
    assert row["team_overtime_minutes_previous_3_games"] == 5
    assert row["team_consecutive_away_games_prior"] == 2
    assert row["team_games_past_3d"] == 1
    assert row["player_games_past_3d"] == 0
    assert row["venue_time_zone_change_hours"] == 3
    assert 3900 < row["estimated_venue_distance_km"] < 4000


def test_teammate_absence_history_uses_each_games_original_cutoff():
    played = [
        player("a", "2026-11-03", 13, tipoff_at="2026-11-04T00:00:00Z"),
        player("b", "2026-11-04", 14, tipoff_at="2026-11-05T00:00:00Z"),
        player("c", "2026-11-05", 15, tipoff_at="2026-11-06T00:00:00Z"),
        player("d", "2026-11-06", 16),
    ]
    reports = [
        injury("a", 2, "confirmed_unavailable", "2026-11-03T22:00:00Z"),
        injury("b", 2, "confirmed_unavailable", "2026-11-05T01:00:00Z"),
        injury("c", 2, "confirmed_available", "2026-11-05T21:00:00Z"),
        injury("d", 2, "confirmed_unavailable", "2026-11-06T21:00:00Z"),
    ]
    result = FeatureBuilder(played, [], injuries=reports).teammate_absence_history(query(), [2])
    assert result["game_id"].tolist() == ["a", "c"]
    assert result["pts"].tolist() == [13, 15]
    assert result["teammate_availability"].tolist() == ["confirmed_unavailable", "confirmed_available"]


def test_neutral_games_preserve_appearance_outcomes_without_assigning_home_advantage():
    history = [player("neutral", "2026-11-06", 17, neutral_site=True)]
    row = features(history, teams("neutral", "2026-11-06", neutral_site=True), request=query(neutral_site=True))
    assert row["player_games_prior"] == 1
    assert row["mean_pts_career"] == 17
    assert pd.isna(row["mean_pts_home"])
    assert row["player_consecutive_home_games_prior"] == 0
    assert row["opponent_game_samples_season_away"] == 0
    assert pd.isna(row["opponent_points_allowed_same_venue_season"])


@pytest.mark.parametrize("cutoff", ["2026-11-07T23:30:00", "2026-11-08T00:30:00Z", "2026-11-09T00:00:00Z"])
def test_reject_invalid_or_post_tipoff_prediction_cutoff(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        features(request=query(cutoff_at=cutoff))
