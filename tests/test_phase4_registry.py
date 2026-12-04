"""Exercise validation gates with explicitly synthetic evidence in temporary stores."""
import sqlite3

from src.phase4.analysis import AnalysisStore
from src.phase4.config import PromotionPolicy
from src.phase4.joint import PHASE3_METHOD, PHASE4_METHOD
from src.phase4.registry import CANDIDATE, REFERENCE, JointRegistry


def _backtest():
    metrics = {"n": 10, "ece": .01, "log_loss": .1}
    return {"evaluation_scope": "chronological_historical_player_games", "donor_revision_policy": "separate_as_of_snapshot",
            "start": "2025-01-01", "end": "2025-12-31",
            "model_versions": {PHASE4_METHOD: CANDIDATE, PHASE3_METHOD: REFERENCE},
            "by_leg_count": {str(n): {"phase4_simulated": metrics, PHASE3_METHOD: metrics} for n in (2, 3, 4)},
            "joint_brier_differences": {str(n): {PHASE3_METHOD: {"estimate": -.02, "high": -.01, "clusters": 5}}
                                        for n in (2, 3, 4)}}


class _SyntheticPairs:
    def __init__(self, lengths=(2, 3, 4), year=2026):
        self.lengths, self.year = lengths, year

    def paired_evidence(self, candidate, reference, *, mode):
        assert (candidate, reference, mode) == (CANDIDATE, REFERENCE, "shadow")
        return [{"scheduled_tipoff_at": f"{self.year}-01-0{day}T23:00:00Z", "game_id": str(day), "player_id": 11,
                 "legs": [None] * count, "outcome": outcome, "candidate_probability": .995 if outcome else .005,
                 "champion_probability": .5} for count in self.lengths for day, outcome in enumerate((0, 1, 0, 1), 1)]


def test_joint_promotion_requires_gates_and_rollback_holds(tmp_path):
    policy = PromotionPolicy(min_historical_per_length=4, min_prospective_per_length=4, min_game_days=4)
    registry = JointRegistry(tmp_path, policy=policy)
    assert registry.review(_SyntheticPairs(), promote=True)["ready"] is False
    registry.save_benchmark(_backtest())
    assert not registry.review(_SyntheticPairs(year=2025))["ready"]
    assert not registry.review(_SyntheticPairs(lengths=(2, 3)))["ready"]
    assert registry.active() is None
    assert registry.review(_SyntheticPairs())["ready"]
    assert registry.active() == CANDIDATE
    registry.rollback("Synthetic rollback check", CANDIDATE)
    assert registry.review(_SyntheticPairs())["ready"]
    assert registry.active() is None
    assert registry.status()["hold"]
    assert len(registry.status()["history"]) == 2
    assert registry.review(_SyntheticPairs(), promote=True)["ready"]
    assert registry.active() == CANDIDATE


def test_simulated_evidence_never_promotes(tmp_path):
    policy = PromotionPolicy(min_historical_per_length=4, min_prospective_per_length=4, min_game_days=4)
    registry = JointRegistry(tmp_path, environment="simulation", policy=policy)
    registry.save_benchmark(_backtest())
    assert not registry.review(_SyntheticPairs(), promote=True)["ready"]
    assert registry.active() is None
    assert JointRegistry(tmp_path).benchmark() == {}


def test_analysis_first_write_can_recover_from_empty_database(tmp_path):
    store = AnalysisStore(tmp_path)
    store.path.parent.mkdir()
    sqlite3.connect(store.path).close()
    assert store.get(1) is None
    assert store.listing() == []
    record = {"snapshot_id": 1, "game": {"game_id": "1", "tipoff_at": "2026-01-01T23:00:00Z"},
              "stage": "initial", "cutoff_at": "2026-01-01T20:00:00Z"}
    store.save(record)
    store.save(record | {"stage": "updated"})
    assert store.get(1) == store.game("1") == record
