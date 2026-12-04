"""Exercise the six Phase 2 windows, Phase 4 settlement, and Phase 3 training together."""
from dataclasses import replace
from datetime import timedelta

import pytest

from src.phase1.pipeline import Pipeline
from src.phase1.storage import timestamp
from src.phase2.backup import backup, restore
from src.phase2.config import ServiceSettings
from src.phase2.ledger import Ledger
from src.phase2.prediction import Predictor
from src.phase2.service import Service
from src.phase4.analysis import PropEngine
from src.phase4.config import PropSettings, SelectionPolicy
from src.phase4.markets import MarketStore
from src.phase4.paper import PaperLedger
from src.phase4.simulation import GAME_ID, TIPOFF, _Clock, _SyntheticInjuries, _SyntheticNBA, _history, simulate_phase4


def test_offline_service_replay(tmp_path):
    result = simulate_phase4(tmp_path)
    assert result["environment"] == "simulation"
    assert result["captured_before_tipoff"] and result["selections_immutable"]
    assert result["only_simulated_results"]
    assert [slot["saved"] for slot in result["pregame_windows"]] == [1] * 6
    assert result["availability_by_window"]["initial"] == "confirmed_available"
    assert result["availability_by_window"]["final"] == "uncertain"
    assert result["market_calls"] == result["market_snapshots"] == result["pregame_market_calls"] == 4
    assert result["missed_game"] == "missed"
    assert result["phase2_evaluations"] > 0
    assert result["first_box_revision"] and result["corrected_box_revision"]
    assert result["first_box_revision"] != result["corrected_box_revision"]
    assert result["outcome_versions"] == result["selections_frozen"] * 2
    assert result["paper"]["total_selections"] > 0
    assert result["paper"]["priced_evaluations"] == 0
    assert result["shadow"]["successful_combinations"] > 0
    assert result["shadow"]["unsuccessful_combinations"] > 0
    assert result["shadow"]["void_selections"] > 0
    assert result["shadow"]["priced_evaluations"] == 0
    assert any(run["status"] == "completed" and run["new_games"] == 1 for run in result["training_runs"])

    root = result["simulation_directory"]
    assert PaperLedger(root).records() == []
    records = PaperLedger(root, environment="simulation").records(GAME_ID)
    assert all(row["environment"] == "simulation" and 2 <= len(row["legs"]) <= 4 for row in records)
    assert any(row.get("actual", {}).get("game_minutes") == 53 for row in records if row.get("actual"))

    restored = restore(backup(root, tmp_path / "backups"), tmp_path / "restored")
    assert PaperLedger(restored).records() == []
    assert PaperLedger(restored, environment="simulation").records(GAME_ID) == records
    quotes = MarketStore(restored, environment="simulation").quotes(latest_only=False)
    assert len(quotes) == 4
    assert all(quote["source_kind"] == "simulation" and not quote["verified_actual"] for quote in quotes)


@pytest.mark.parametrize("failure", ["analysis", "commit", "expired"])
def test_recovery_freezes_the_original_prediction_before_deadline(tmp_path, monkeypatch, failure):
    clock = _Clock()
    settings = replace(ServiceSettings.load(root=tmp_path), environment="simulation")
    prop_settings = PropSettings(
        simulations=5_000, thresholds={"pts": (14.5,), "reb": (4.5,), "ast": (3.5,), "minutes": (34.5,)},
        selection=SelectionPolicy(max_candidates=8, max_combinations=2, max_shadow_per_player=1,
                                  min_history=5, min_effective_n=1, max_interval_width=1),
    )
    pipeline = Pipeline(settings.phase1, _SyntheticNBA(clock), _SyntheticInjuries(clock), now=clock, bootstrap=_history)
    ledger = Ledger(tmp_path, now=clock, environment="simulation")
    predictor = Predictor()
    initial = PropEngine(tmp_path, prop_settings, environment="simulation", now=clock)
    service = Service(settings, pipeline, ledger, predictor, props=initial)
    service.tick()
    clock.at(-180)
    assert service.tick()["saved"] == 1

    def failed(*_args, **_kwargs):
        raise OSError("simulated transient write error")

    if failure == "analysis":
        monkeypatch.setattr(initial, "analyze", failed)
    else:
        monkeypatch.setattr(initial.paper, "save_final", failed)
    clock.at(-5)
    assert service.tick(network=False)["saved"] == 1
    before = next(row for row in ledger.snapshots(GAME_ID) if row["official"])
    assert initial.paper.records(GAME_ID) == []
    assert (initial.analyses.get(before["id"]) is None) == (failure == "analysis")

    restored = PropEngine(tmp_path, prop_settings, environment="simulation", now=clock)
    service = Service(settings, pipeline, ledger, predictor, props=restored)
    clock.at(-4 if failure == "expired" else -4.75)
    recovered_at = clock()
    service.tick(network=False)
    assert [row for row in ledger.snapshots(GAME_ID) if row["official"]] == [before]
    recovered = restored.paper.records(GAME_ID)
    if failure == "expired":
        assert not recovered
        assert restored.paper.games(GAME_ID)[0]["lifecycle"] == "missed"
    else:
        assert recovered
        assert len({row["snapshot_id"] for row in recovered}) == 1
        assert all(timestamp(row["cutoff_at"]) == TIPOFF - timedelta(minutes=5) for row in recovered)
        assert all(timestamp(row["created_at"]) == recovered_at for row in recovered)
        assert restored.analyses.get(before["id"])["phase2_input_hash"] == before["input_hash"]
    clock.at(0)
    service.tick(network=False)
    assert [row["id"] for row in restored.paper.records(GAME_ID)] == [row["id"] for row in recovered]
