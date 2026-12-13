import pandas as pd
import pytest

from src.phase45.opportunities import opportunity_profiles, reconstruct_game


GAME = "0022500042"
DATE = "2025-11-01"
SEASON = "2025-26"
RECEIPT = "2025-11-02T09:00:00Z"
DERIVED = "2025-11-02T12:00:00Z"
BOX = "box-known"
TEAM = 100
OPPONENT = 200


def _action(event_id, period, seconds, team, player, action, **fields):
    return {
        "event_id": event_id, "period": period, "elapsed_seconds": seconds,
        "team_id": team, "player_id": player, "action_type": action, "sub_type": None,
        "is_field_goal": False, "free_throw": False, "shot_value": None, "made": None,
        "game_id": GAME, "game_date": DATE, "season": SEASON, "revision": "event-current",
        "source": "verified-pbp", "retrieved_at": RECEIPT,
    } | fields


def _events():
    return pd.DataFrame([
        _action(1, 1, 100, OPPONENT, 11, "Missed Shot", is_field_goal=True, shot_value=2, made=False),
        _action(2, 1, 102, TEAM, 1, "Rebound"),
        _action(3, 1, 359.999999999, TEAM, 5, "Made Shot", is_field_goal=True, shot_value=2, made=True),
        _action(4, 1, 400, TEAM, 6, "Made Shot", is_field_goal=True, shot_value=3, made=True),
        _action(5, 2, 805, OPPONENT, 12, "Free Throw", free_throw=True, shot_value=1, made=True),
        _action(6, 3, 1470, TEAM, 1, "Foul", sub_type="Shooting"),
        _action(7, 4, 2200, OPPONENT, 13, "Turnover"),
    ])


def _lineups():
    return pd.DataFrame([
        {"start_seconds": left, "end_seconds": right, "home_players": players,
         "away_players": (11, 12, 13, 14, 15), "home_team_id": TEAM, "away_team_id": OPPONENT,
         "game_id": GAME, "game_date": DATE, "season": SEASON, "event_revision": "event-current",
         "box_revision": BOX, "method": "verified_starts_and_final", "source": "verified-lineups", "derived_at": DERIVED,
         "evidence_available_at": RECEIPT, "box_retrieved_at": RECEIPT}
        for left, right, players in [(0, 360, (1, 2, 3, 4, 5)), (360, 2880, (1, 2, 3, 4, 6))]
    ])


def test_opportunities_attribute_only_proven_players_at_same_clock():
    records, audit = reconstruct_game(_events(), _lineups(), method="reconstructed", box_revision=BOX, box_received_at=RECEIPT)
    players = pd.DataFrame(records).set_index("player_id")
    assert players.loc[5, "player_points"] == 0
    assert players.loc[6, "player_points"] == 3
    assert players.loc[6, "player_fg3a"] == 1
    assert players.loc[1, "opponent_missed_fga"] == 1
    assert players.loc[1, "team_defensive_rebounds_after_missed_fg"] == 1
    assert players.loc[1, "teammate_fgm"] == 2
    assert players.loc[1, "on_court_scoring_margin"] == 4
    assert players.loc[1, "available_at"] == pd.Timestamp(DERIVED)
    assert players.loc[players.team_id.eq(TEAM), "on_court_minutes"].sum() == 240
    assert players["player_explicit_assists"].isna().all()
    assert audit["ambiguous_boundary_actions"] == 1 and audit["field_goals"] == 3


def test_wrong_box_or_impossible_floor_time_is_rejected():
    with pytest.raises(ValueError, match="revisions"):
        reconstruct_game(_events(), _lineups(), method="reconstructed", box_revision="other", box_received_at=RECEIPT)
    events = _events()
    events.loc[3, "player_id"] = 5
    with pytest.raises(ValueError, match="interior"):
        reconstruct_game(events, _lineups(), method="reconstructed", box_revision=BOX, box_received_at=RECEIPT)
    lineups = _lineups()
    lineups.loc[1, "start_seconds"] = 361
    with pytest.raises(ValueError, match="missing"):
        reconstruct_game(_events(), lineups, method="reconstructed", box_revision=BOX, box_received_at=RECEIPT)


def test_action_counts_cannot_exceed_the_matching_box():
    observations, _ = reconstruct_game(_events(), _lineups(), method="reconstructed", box_revision=BOX, box_received_at=RECEIPT)
    box = pd.DataFrame(observations).rename(columns={"on_court_minutes": "minutes", "player_fga": "fga"})
    box = box[["player_id", "team_id", "minutes", "fga"]].assign(played=True)
    reconstruct_game(_events(), _lineups(), method="reconstructed", box_revision=BOX, box_received_at=RECEIPT,
                     player_box=box)
    box.loc[box.player_id.eq(6), "fga"] = 0
    with pytest.raises(ValueError, match="exceeds"):
        reconstruct_game(_events(), _lineups(), method="reconstructed", box_revision=BOX, box_received_at=RECEIPT,
                         player_box=box)


def test_published_rotations_and_overtime_use_the_full_clock():
    events = pd.concat([_events(), pd.DataFrame([
        _action(8, 5, 3000, TEAM, 1, "Made Shot", is_field_goal=True, shot_value=2, made=True)
    ])], ignore_index=True)
    minutes = [
        {"team_id": team, "player_id": pid, "in_time": start, "out_time": stop}
        for team, group in ((TEAM, (1, 2, 3, 4, 6)), (OPPONENT, (11, 12, 13, 14, 15)))
        for pid in group for start, stop in [(0 if pid != 6 else 360, 3180)]
    ] + [{"team_id": TEAM, "player_id": 5, "in_time": 0, "out_time": 360}]
    rotations = pd.DataFrame(minutes).assign(game_id=GAME, game_date=DATE, season=SEASON, box_revision=BOX,
                                             revision="published-current", source="verified-stints",
                                             retrieved_at=DERIVED, box_retrieved_at=RECEIPT)
    rows, _ = reconstruct_game(events, rotations, method="published", box_revision=BOX, box_received_at=RECEIPT)
    result = pd.DataFrame(rows).set_index("player_id")
    assert result.loc[1, "on_court_minutes"] == 53
    assert result.loc[result.team_id.eq(TEAM), "on_court_minutes"].sum() == 265
    assert result.loc[1, "player_points"] == 2


def test_profiles_enforce_real_receipts_strictly_earlier_days_and_team():
    records, _ = reconstruct_game(_events(), _lineups(), method="reconstructed", box_revision=BOX, box_received_at=RECEIPT)
    frame = pd.DataFrame(records)
    queries = pd.DataFrame({"player_id": [1, 1, 1, 1], "team_id": [TEAM, TEAM, TEAM, OPPONENT],
                            "game_date": [DATE, "2025-11-02", "2025-11-02", "2025-11-02"],
                            "cutoff_at": [DERIVED, "2025-11-02T10:00:00Z", DERIVED, DERIVED]}, index=[9, 4, 7, 2])
    strict = opportunity_profiles(frame, queries, min_games=1)
    retrospective = opportunity_profiles(frame, queries.drop(columns="cutoff_at"), min_games=1, strict=False)
    assert strict.index.equals(queries.index)
    assert strict.opportunity_games.tolist() == [0, 0, 1, 0]
    assert retrospective.opportunity_games.tolist() == [0, 1, 1, 0]
    assert strict.loc[7, "opportunity_opponent_missed_fga_per_minute"] == pytest.approx(1 / 48)


def test_profiles_select_each_games_latest_known_revision_without_backfill_leakage():
    records, _ = reconstruct_game(_events(), _lineups(), method="reconstructed", box_revision=BOX, box_received_at=RECEIPT)
    early = pd.DataFrame(records)
    corrected = early.assign(opponent_missed_fga=30, available_at="2025-11-03T05:00:00Z")
    appearances = pd.concat([early, corrected], ignore_index=True)
    query = pd.DataFrame({"player_id": [1, 1], "team_id": [TEAM, TEAM],
                          "game_date": ["2025-11-03", "2025-11-03"],
                          "cutoff_at": ["2025-11-02T22:00:00Z", "2025-11-03T09:00:00Z"]})
    result = opportunity_profiles(appearances, query, min_games=1)
    assert result.opportunity_games.tolist() == [1, 1]
    assert result.opportunity_opponent_missed_fga_per_minute.tolist() == pytest.approx([1 / 48, 30 / 48])
