"""Validate exact conditions and chronological comparators for joint forecasts."""
from datetime import timedelta

from src.phase1.storage import timestamp
from src.phase62.joint import _case, _prior, compare


ZONE = "America/Chicago"
BASE = timestamp("2026-12-01T20:00:00Z")


def _row(day, game, *, winner=True, lag=1, state="official"):
    opened = BASE + timedelta(days=day)
    tipoff = opened + timedelta(hours=1)
    observed = tipoff + timedelta(days=lag)
    status = "won" if winner else "lost"
    return {"created_at": opened.isoformat(), "cutoff_at": opened.isoformat(), "probability": .56,
            "joint_hit": int(winner), "legs": [
                {"leg_id": f"{game}-pts", "game_id": game, "player_id": 1, "team_id": 2, "probability": .66,
                 "status": status, "source": state, "tipoff_at": tipoff.isoformat(), "observed_at": observed.isoformat()},
                {"leg_id": f"{game}-reb", "game_id": game, "player_id": 1, "team_id": 2, "probability": .77,
                 "status": "won", "source": state, "tipoff_at": tipoff.isoformat(), "observed_at": observed.isoformat()}]}


def test_only_pregame_verified_binary_legs_can_enter_joint_comparison():
    limit = BASE + timedelta(days=20)
    win = _row(0, "one")
    case = _case(win, ZONE, limit)
    assert case["scope"] == "same_player"
    assert case["independent"] == .66 * .77
    assert _case(win | {"created_at": win["legs"][0]["tipoff_at"]}, ZONE, limit) is None
    assert _case(_row(0, "two", state="schedule"), ZONE, limit) is None
    assert _case(win | {"joint_hit": 0}, ZONE, limit) is None
    win["legs"][0]["status"] = "push"
    assert _case(win, ZONE, limit) is None


def test_chronology_excludes_future_outcomes_and_reused_games():
    limit = BASE + timedelta(days=20)
    cases = [_case(_row(day, identity, lag=lag, winner=won), ZONE, limit)
             for day, identity, lag, won in [(0, "future_receipt", 8, True), (1, "other", 0, False),
                                              (2, "same", 0, False), (3, "same", 0, True)]]
    assert [prior["games"] for prior in _prior(cases, cases[-1], ZONE)] == [{"other"}]
    result = compare([*cases, cases[0]], ZONE, minimum=1, groups=1)
    assert result["saved_scoreable_rows"] == 5
    assert result["original"]["n"] == result["independence"]["n"] == 4
    shadow = result["chronological_shrinkage"]
    assert shadow["original"]["n"] == shadow["shrunk"]["n"] == 2
