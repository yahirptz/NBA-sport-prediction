import json

import numpy as np
import pandas as pd

from src.phase63.minutes import BOX_FIELDS, DEFAULT_GROUPS, RECIPE, _bank, minutes_context


def _record(i, *, started=True, minutes=24):
    return {"game_id": f"g{i:02}", "game_date": f"2026-12-{i:02}", "season": "2026-27", "team_id": 1,
            "started": started, "rest": 1, "margin": 12, "pf": 3, "minutes": minutes, "usage_pct": 23,
            "fga": 10 + int(minutes / 10), "pts": minutes, "ast": 7, "reb": 6, "fta": 4}


def _bank_fixture():
    def records(rows):
        return [list(row.values()) for row in rows]

    focal = [_record(i, minutes=34 if i in {4, 7, 9, 12} else 23 + i % 4) for i in range(1, 16)]
    teammate = [_record(i) for i in range(1, 16) if i not in {4, 7, 9, 12}]
    return {"recipe": RECIPE, "cutoff": "2026-12-16T18:00:00+00:00", "players": {
        "5": {"season_minutes": 28, "season_games": 15, "rows": records(focal)},
        "6": {"season_minutes": 24, "season_games": 11, "rows": records(teammate)}},
        "columns": list(focal[0]), "absence": {"1:6": ["g04", "g07", "g09", "g12"]},
        "absence_days": {f"g{i:02}": f"2026-12-{i:02}" for i in (4, 7, 9, 12)}, "teams": {},
        "last_team_games": {"1": "2026-12-15"}, "league_blowout_rate": None}


def _context(bank, *, player=5, team=1, availability="missing", lineup="unknown", starter=None, absent=(), groups=None):
    game = {"tipoff_at": "2026-12-17T00:00:00+00:00"}
    row = {"player_id": player, "team_id": team, "opponent_id": 2, "availability": availability,
           "context_features": {"lineup_status": lineup, "expected_starter": starter,
                                "confirmed_unavailable_teammate_ids": list(absent)}}
    return minutes_context(bank, game, [row, row], cutoff="2026-12-16T20:00:00+00:00", groups=groups)


def test_injury_driven_minutes_and_shot_redistribution_uses_observed_games():
    bank = _bank_fixture()
    neutral = _context(bank)[5]
    scenario = _context(bank, absent=[6])[5]
    injury_adjusted = _context(bank, absent=[6], groups=(*DEFAULT_GROUPS, "injury"))[5]
    comparable = scenario["injury_impacts"][0]
    assert comparable["matched_absence_games"] == 4
    assert comparable["matched_control_games"] == 11
    assert comparable["metrics"]["minutes"]["observed_difference"] > 8
    assert comparable["metrics"]["fga"]["observed_difference"] > 0
    assert comparable["metrics"]["minutes"]["shrunk_difference"] < comparable["metrics"]["minutes"]["observed_difference"]
    assert scenario["minutes"]["mean"] == neutral["minutes"]["mean"]
    assert scenario["minutes"]["absence_scenario_minutes"] > 0
    assert injury_adjusted["minutes"]["mean"] > neutral["minutes"]["mean"]
    assert scenario["minutes"]["adjustment_teammate_id"] == 6
    # A thin comparison stays visible without changing the expectation.
    bank["absence"]["1:6"] = ["g04"]
    limited = _context(bank, absent=[6])[5]
    assert limited["injury_impacts"][0]["status"] == "limited_history"
    assert limited["minutes"]["mean"] == neutral["minutes"]["mean"]


def test_uncertainty_and_missing_lineups_remain_explicit():
    bank = json.loads(json.dumps(_bank_fixture()))
    result = _context(bank, starter=True)[5]
    assert result["lineup"] == {"status": "unknown", "expected_starter": None}
    assert result["availability"] == "missing"
    assert result["back_to_back"] is True
    forecast = result["minutes"]
    assert forecast["p10"] < forecast["p90"]
    assert forecast["p10"] <= forecast["p50"] <= forecast["p90"]
    assert np.isclose(sum(forecast["weights"]), 1.)
    assert np.isclose(np.dot(forecast["support"], forecast["weights"]), forecast["mean"])
    assert forecast["conditional_on_participation"]
    assert _context(bank, availability="uncertain", lineup="projected", starter=True)[5]["lineup"]["status"] == "projected"
    assert _context(bank, availability="confirmed_unavailable")[5]["minutes"] is None


def test_time_order_excludes_same_day_boxes_and_late_revisions():
    early = pd.Timestamp("2026-12-15T15:00:00+00:00")
    cutoff = pd.Timestamp("2026-12-16T18:00:00+00:00")
    late = pd.Timestamp("2026-12-16T19:00:00+00:00")
    raw = pd.DataFrame([{"game_id": game, "revision": revision, "game_date": pd.Timestamp(date), "player_id": 5,
                         "team_id": 1, "season": "2026-27", "played": True, "started": True, "pf": 2,
                         **dict.fromkeys(BOX_FIELDS, 1.), "minutes": minutes, "available_at": at}
                        for game, revision, date, at, minutes in (
                            ("old", "orig", "2026-12-14", early, 21), ("old", "correction", "2026-12-14", late, 48),
                            ("same", "orig", "2026-12-16", early, 55))])
    receipt = raw[["game_id", "revision", "available_at"]].rename(columns={"available_at": "known"})
    bank = _bank((raw, receipt, pd.DataFrame(), {}), cutoff)
    assert _context(bank)[5]["minutes"]["mean"] == 21
    bank["cutoff"] = "2026-12-16T21:00:00+00:00"
    assert _context(bank) == {}


def test_rotation_context_requires_known_matching_box_and_no_coach_inference():
    cutoff = pd.Timestamp("2026-12-16T20:00:00+00:00")
    early = cutoff - pd.Timedelta(days=1)
    rows = pd.DataFrame([_record(i) | {"player_id": 5, "revision": "final", "played": True, "available_at": early}
                         for i in range(1, 8)]).drop(columns=["rest", "margin"])
    rows["game_date"] = pd.to_datetime(rows.game_date)
    receipts = rows[["game_id", "revision", "available_at"]].rename(columns={"available_at": "known"})
    rotations = pd.DataFrame([{"game_id": f"g{i:02}", "game_date": f"2026-12-{i:02}",
                               "player_id": 5, "team_id": 1, "stints": 3, "first_entry_minutes": 0.,
                               "first_shift_minutes": 8. if i < 5 else 30., "box_revision": "other" if i in (5, 6) else "final",
                               "available_at": early if i < 7 else cutoff + pd.Timedelta(seconds=1)} for i in range(1, 8)])
    context = _context(_bank((rows, receipts, pd.DataFrame(), {}, rotations), cutoff))[5]
    assert context["coach_substitution_patterns"]["games"] == 4
    assert context["coach_substitution_patterns"]["median_first_shift_minutes"] == 8.
    assert context["coach_substitution_patterns"]["coach_identity"] is None
