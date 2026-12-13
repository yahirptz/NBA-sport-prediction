"""Phase 4.5 time boundaries, archive semantics and probability compatibility."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.phase45.claims import capture_claims, grade_claims, opportunity_claims
from src.phase45.marginals import discrete_probability, empirical_survival
from src.phase45.opportunities import RECIPE
from src.phase45.sources import inventory
from src.phase45.store import CHECKS, EXPOSURES, read_saved


class View:
    def __init__(self, **tables):
        self.tables = {key: pd.DataFrame(value) for key, value in tables.items()}

    def read(self, table):
        return self.tables.get(table, pd.DataFrame())


def test_discrete_thresholds_share_one_distribution_and_account_for_pushes():
    survival = empirical_survival(np.array([5., 12.]), np.array([-4., -1., 0., 2., 6.]))
    chance = lambda line, op: discrete_probability(survival, line, op)
    assert (chance(10, ">=") <= chance(5, ">=")).all()
    np.testing.assert_allclose(chance(5, ">") + chance(5, "<") + chance(5, "="), [1., 1.])
    np.testing.assert_allclose(chance(4.5, ">") + chance(4.5, "<"), [1., 1.])
    np.testing.assert_array_equal(chance(4.5, "="), [0., 0.])
    np.testing.assert_array_equal(chance(-1, "<="), [0., 0.])


def test_strict_revisions_and_recipe_preserve_original_evidence():
    date = "2026-12-10"
    data = [{"game_id": "a", "batch_id": ident, "available_at": f"{date}T{hour}:00:00Z", "value": value}
            for ident, hour, value in (("early", "14", 4), ("old", "15", 200), ("late", "16", 7))]
    checks = [row | {"state": "available", "derived_at": row["available_at"], "recipe": RECIPE if row["batch_id"] != "old" else "old"}
              for row in data]
    view = View(**{CHECKS: checks, EXPOSURES: data})
    assert read_saved(view, cutoff=f"{date}T15:30:00Z")[0].value.tolist() == [4]
    assert read_saved(view, cutoff=f"{date}T17:00:00Z")[0].value.tolist() == [7]


def test_named_opportunity_claims_use_earlier_same_team_appearances():
    history = []
    for i, day in enumerate(pd.date_range("2026-11-01", periods=6)):
        history.append({"game_id": str(i), "game_date": day.date().isoformat(), "player_id": 12,
                        "team_id": 8 if i < 5 else 9, "on_court_minutes": 20.,
                        "opponent_missed_fga": 15, "team_missed_fga": 10,
                        "event_revision": "events", "box_revision": "box",
                        "available_at": "2026-11-10T00:00:00Z"})
    claims = []

    def add(key, title, statement, **kwargs):
        claims.append(kwargs)
        return {"id": key}

    result = opportunity_claims(pd.DataFrame(history), {"game_id": "g", "game_date": "2026-11-20"},
                                {"player_id": 12, "team_id": 8}, {"stat": "reb"}, SimpleNamespace(add=add), 24.)
    assert result["appearances"] == 5
    assert result["projections"]["opponent_missed_fga"]["expected"] == 18
    assert claims[0]["status"] == "play_by_play_derived"
    assert claims[1]["status"] == "experimental_model_estimate"
    assert all(len(claim["observations"]) == 5 for claim in claims)


def test_report_claims_only_freeze_pregame_and_append_revised_grades(tmp_path, monkeypatch):
    start = "2026-12-12T23:00:00Z"
    cutoff = "2026-12-12T22:00:00Z"
    published = "2026-12-12T22:10:00Z"
    end = "2026-12-13T03:00:00Z"
    game = {"id": "test", "tipoff": start, "team_forecast": {"cutoff_at": cutoff, "total": 211}}
    candidates = [{"research": {"game_id": "test", "player_id": pid, "cutoff_at": cutoff,
                                "condition": {"stat": "reb"}, "condition_id": str(pid),
                                "model": {"minutes": {"expected": 24, "lower": 20, "upper": 28}}}}
                  for pid in (1, 2)]
    report = {"games": [game], "single_candidates": candidates}
    assert capture_claims(tmp_path, "simulation", report, "late", checkpoint=end) == 0
    assert capture_claims(tmp_path, "simulation", report, "before", checkpoint=published) == 3
    result = [{"game_id": "test", "box_revision": "final"}]
    monkeypatch.setattr("src.phase45.claims.Ledger", lambda *a, **kw: SimpleNamespace(
        official_evaluation_revisions=lambda: result))
    view = View(games=[{"game_id": "test", "actual_tipoff_at": start, "retrieved_at": end}],
                box_versions=[{"game_id": "test", "revision": "final", "retrieved_at": end}],
                players=[{"game_id": "test", "revision": "final", "player_id": 1, "played": True, "minutes": 27.},
                         {"game_id": "test", "revision": "final", "player_id": 2, "played": False, "minutes": 0.}],
                teams=[{"game_id": "test", "revision": "final", "home": True, "pts": 105},
                       {"game_id": "test", "revision": "final", "home": False, "pts": 108}])
    settings = SimpleNamespace(phase1=SimpleNamespace(root=tmp_path), environment="simulation")
    summary = grade_claims(settings, view, now=end)
    assert summary["graded_claims"] == 2 and summary["unavailable_claims"] == 1
    assert len(list(tmp_path.glob("phase45/simulation/claims/evaluated/test/*"))) == 1
    assert grade_claims(settings, view, now=end) == summary


def test_inventory_distinguishes_provider_documentation_from_measured_rows():
    summary = inventory(View(), at="2026-12-12T22:00:00Z",
                        probes={"nba_playertrack": {"status": "timeout", "attempts": 1, "successful": 0}})
    assert summary["direct_current_optical_tracking_rows"] == 0
    assert summary["unavailable_tracking"]["potential_assists"]["state"] == "unavailable"
    assert summary["providers"]["nba_playertrack"]["coverage"] == {}
    assert summary["probes"]["nba_playertrack"]["attempts"] == 1
