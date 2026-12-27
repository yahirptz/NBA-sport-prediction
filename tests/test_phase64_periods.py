"""Causal staging and exact research-only first-period forecasts."""

import pandas as pd
import pytest

from src.phase64.periods import LINES, VARIANT, _assemble, _before, forecast_rows


CUT = pd.Timestamp("2026-12-16T23:55:00Z")


def _history():
    rows = []
    for day in range(1, 15):
        for period, markets in LINES.items():
            for market, line in markets.items():
                for player in range(1, 19):
                    rows.append({"game_id": f"earlier-{day:02d}", "game_date": f"2026-12-{day:02d}", "period": period,
                                 "market": market, "subject_id": player, "team_id": 1, "opponent_id": 2, "started": player <= 9,
                                 "box_revision": "final", "available_at": f"2026-12-{day+1:02d}T05:00:00Z",
                                 "actual": line if player <= 9 and day % 4 else 0,
                                 "opportunity_fga": 4 if player <= 9 else 1, "opportunity_fta": 0})
    return pd.DataFrame(rows)


def _game():
    return {"game_id": "upcoming", "game_date": "2026-12-16", "tipoff_at": "2026-12-17T00:00:00Z"}


def _players():
    return [{"player_id": 3, "team_id": 1, "opponent_id": 2, "availability": "missing", "context_features": {
        "lineup_status": "projected", "expected_starter": True}, "data_warnings": ["stale_lineup"]}]


def test_same_day_and_late_receipts_never_enter_the_frozen_bank():
    earlier = _history()
    unsafe = earlier.iloc[:2].copy()
    unsafe.iloc[0, unsafe.columns.get_loc("available_at")] = "2026-12-17T05:00:00Z"
    unsafe.iloc[1, unsafe.columns.get_loc("game_date")] = "2026-12-16"
    unsafe["actual"] = 999
    candidate = pd.concat([earlier, unsafe], ignore_index=True)
    assert len(_before(candidate, CUT)) == len(earlier)
    build = lambda frame: _assemble(frame, pd.DataFrame(), CUT, lambda: CUT)
    assert build(candidate) == build(earlier)


def test_exact_scopes_use_real_period_history_and_preserve_unverified_lineups():
    staged = _assemble(_history(), pd.DataFrame(), CUT, lambda: CUT)
    rows = forecast_rows(staged, _game(), _players(), cutoff=CUT)
    assert len(rows) == 10
    assert {index["threshold"] for index in rows if index["market"] == "pts_reb_ast"} == {8, 15}
    assert {row["key"] for row in rows if row["market"] == "fg3m"} == {"q1:fg3m:3", "h1:fg3m:3"}
    assert all(row["variants"][VARIANT]["evidence"]["lineup_evidence"] == "historical_role" for row in rows)
    assert all(row["variants"][VARIANT]["version"] == staged["version"] for row in rows)
    assert {row["reference"]["kind"] for row in rows} == {"prior_period_empirical"}
    late = staged | {"ready_at": "2026-12-17T00:00:00Z"}
    assert forecast_rows(late, _game(), _players(), cutoff=CUT) == []
    assert forecast_rows(staged, _game(), _players(), cutoff="2026-12-17T00:00:00Z") == []
    assert forecast_rows(staged, _game(), _players(), cutoff=CUT, subjects={100}) == []


def test_rotation_requires_matching_final_box_and_pregame_receipt():
    earlier = _history()
    rotation = pd.DataFrame([
        {"game_id": f"earlier-{day:02d}", "period": "q1", "player_id": 3, "box_revision": "final" if day < 7 else "obsolete",
         "rotation_available_at": f"2026-12-{day+1:02d}T05:00:00Z" if day < 6 else "2026-12-17T05:00:00Z",
         "period_minutes": 7., "first_entry_minutes": 0., "first_shift_minutes": 7.}
        for day in range(1, 10)
    ])
    staged = _assemble(earlier, rotation, CUT, lambda: CUT)
    rows = forecast_rows(staged, _game(), _players(), cutoff=CUT)
    estimates = [row["information"] for row in rows if row["period"] == "q1"]
    assert estimates
    assert [row["estimated_period_minutes"] for row in estimates] == pytest.approx([7.] * len(estimates), abs=1e-9)
    earlier_wrong = rotation.assign(box_revision="other")
    wrong_bank = _assemble(earlier, earlier_wrong, CUT, lambda: CUT)
    wrong_rows = forecast_rows(wrong_bank, _game(), _players(), cutoff=CUT)
    assert all(row["information"]["estimated_period_minutes"] is None for row in wrong_rows)
