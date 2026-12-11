"""Verify chronological deployment evidence and atomic champion state."""
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.phase3.deployment import DriftPolicy, ModelError, ModelStore, PromotionPolicy, drift_report


UTC = timezone.utc
DATE = datetime(2026, 12, 20, 17, tzinfo=UTC)
SLOT = "classification:pts:20"
POLICY = PromotionPolicy(min_rows=24, min_dates=4, min_shadow_rows=20, min_shadow_dates=3, bootstrap_samples=99)


class Clock:
    value = DATE

    def __call__(self):
        return self.value


@pytest.fixture
def registered(tmp_path):
    return ModelStore(tmp_path, now=Clock())


def fit(task, variant=1):
    frame = pd.DataFrame({"mean_pts": [8., 14., 16., 21., 22., 28.], "rest": [2, 1, 2, 3, 1, 2]})
    if task == "classification":
        estimator = LogisticRegression(C=variant).fit(frame, [0, 0, 0, 1, 1, 1])
        metadata = {"target": "pts", "task": task, "threshold": 20}
    else:
        estimator = LinearRegression().fit(frame, [7, 14, 16, 20, 22, 29 + variant])
        metadata = {"target": "pts", "task": task}
    metadata.update(feature_schema="test-3", feature_columns=list(frame))
    return (metadata | {"estimator": estimator, "calibrator": None},
            metadata | {"algorithm": "fixture", "training_dataset_version": "fixture-v1",
                        "trained_through": "2026-11-30", "validation_start": "2026-12-01",
                        "validation_end": "2026-12-15", "training_seconds": .1}, frame)


def model(store, task="classification", variant=1):
    return store.register(*fit(task, variant))


def historical(start="2026-12-02", periods=6, *, better=True, task="classification"):
    days = pd.date_range(start, periods=periods)
    actual = np.tile([0., 1., 0., 1.], len(days))
    if task == "classification":
        preferred = np.where(actual == 1, .99, .01)
        weak = np.repeat(.5, len(actual))
    else:
        preferred = actual + .3
        weak = actual + 1.5
    candidate, champion = (preferred, weak) if better else (weak, preferred)
    return pd.DataFrame({"date": days.repeat(4), "actual": actual, "candidate": candidate, "champion": champion})


def shadow(store, version, *, environment="production", after=False):
    evidence = historical("2026-12-20")
    tips = pd.to_datetime(evidence.date, utc=True) + pd.Timedelta(hours=23)
    evidence = evidence.assign(
        created_at=tips + (pd.Timedelta(minutes=2) if after else -pd.Timedelta(minutes=4)),
        tipoff_at=tips, evaluated_at=tips + pd.Timedelta(hours=3), environment=environment,
        candidate_version=version,
    )
    store.now.value = datetime(2026, 12, 26, 17, tzinfo=UTC)
    return evidence


def test_classifier_cannot_promote_before_prospective_evidence(registered):
    store = registered
    entry = model(store)
    duplicate = model(store)
    assert entry["version"] == duplicate["version"]
    assert len(store.challengers()) == 1
    version = entry["version"]
    pending = store.evaluate_candidate(version, historical(), POLICY, champion_version="academic-pts")
    assert pending["historical_qualified"]
    assert not pending["qualified"]
    assert "No paired shadow" in " ".join(pending["shadow_reasons"])
    with pytest.raises(ModelError, match="eligible"):
        store.promote(version, pending | {"qualified": True})
    assert not store.champions()

    paired = shadow(store, version).assign(champion_version="academic-pts")
    approved = store.evaluate_candidate(version, historical(), POLICY, paired, champion_version="academic-pts")
    assert approved["qualified"]
    assert approved["historical"]["interval"]["lower"] > 0
    assert approved["shadow"]["n"] == 24
    event = store.promote(version, approved)
    assert event["previous_version"] is None
    assert store.champion(SLOT)["version"] == version
    assert store.challengers() == []
    assert len(store.decisions(SLOT)) == 2


def test_nonregular_games_cannot_satisfy_promotion_sample_requirements(registered):
    version = model(registered)["version"]
    ids = np.repeat([f"002260{number:04d}" for number in range(6)], 4)
    validation = historical().assign(game_id=ids)
    validation.loc[:3, "game_id"] = "0062600001"
    prospective = shadow(registered, version).assign(game_id=ids)
    prospective.loc[:3, "game_id"] = "0062600001"
    prospective.loc[4:7, "game_id"] = "0042600001"

    decision = registered.evaluate_candidate(version, validation, POLICY, prospective)

    assert decision["historical"]["n"] == 20
    assert decision["shadow"]["n"] == 16
    assert not decision["qualified"]


@pytest.mark.parametrize("problem", ("old_date", "invalid_probability", "poor_coverage", "poor_model"))
def test_historical_gate_rejects_bad_evidence(registered, problem):
    item = model(registered)
    evidence = historical(better=problem != "poor_model")
    if problem == "old_date":
        evidence.loc[0, "date"] = pd.Timestamp("2026-11-28")
    if problem == "invalid_probability":
        evidence.loc[0, "candidate"] = 1.1
    if problem == "poor_coverage":
        evidence.loc[:3, "candidate"] = np.nan
    decision = registered.evaluate_candidate(item["version"], evidence, replace(POLICY, require_shadow=False))
    assert not decision["historical_qualified"]
    assert not decision["qualified"]
    assert not registered.champions()


@pytest.mark.parametrize("environment,after", (("simulation", False), ("production", True)))
def test_shadow_must_be_prospective_in_the_store_environment(registered, environment, after):
    version = model(registered)["version"]
    evidence = shadow(registered, version, environment=environment, after=after)
    decision = registered.evaluate_candidate(version, historical(), POLICY, evidence)
    assert decision["historical_qualified"]
    assert not decision["qualified"]
    assert "eligible prospective" in decision["shadow_reasons"][0]


def test_regression_can_replace_reference_and_restores_healthy_predecessor(registered):
    store = registered
    policy = replace(POLICY, require_shadow=False)
    first = model(store, "regression")["version"]
    first_decision = store.evaluate_candidate(first, historical(task="regression"), policy)
    assert first_decision["historical"]["primary"] == "mae"
    store.promote(first, first_decision)
    second = model(store, "regression", 2)["version"]
    store.promote(second, store.evaluate_candidate(second, historical(task="regression"), policy))
    target = "regression:pts"
    assert store.champion(target)["version"] == second

    artifact = store.root / "models" / second / "model.joblib"
    artifact.write_bytes(b"corrupt fixture")
    health = store.health_check(target)
    assert health["status"] == "rolled_back"
    assert health["version"] == first
    assert artifact.exists()
    assert [row["action"] for row in store.history(target)] == ["promotion", "promotion", "rollback"]
    assert store.load(first)["task"] == "regression"


def test_artifact_schema_and_environment_are_enforced(tmp_path):
    production = ModelStore(tmp_path, now=Clock())
    simulation = ModelStore(tmp_path, now=Clock(), environment="simulation")
    bundle, manifest, sample = fit("classification")
    with pytest.raises(ModelError, match="column order"):
        production.register(bundle, manifest, sample[["rest", "mean_pts"]])
    entry = production.register(bundle, manifest, sample)
    with pytest.raises(FileNotFoundError):
        simulation.load(entry["version"])
    assert simulation.challengers() == []


def test_failed_pointer_write_preserves_old_champion(registered, monkeypatch):
    from src.phase3 import deployment

    policy = replace(POLICY, require_shadow=False)
    first = model(registered)["version"]
    registered.promote(first, registered.evaluate_candidate(first, historical(), policy))
    second = model(registered, variant=2)["version"]
    decision = registered.evaluate_candidate(second, historical(), policy)
    write = deployment.atomic_bytes

    def fail_pointer(path, data):
        if path == registered.state_path:
            raise OSError("simulated interruption")
        write(path, data)

    monkeypatch.setattr(deployment, "atomic_bytes", fail_pointer)
    with pytest.raises(OSError, match="interruption"):
        registered.promote(second, decision)
    assert registered.champions()[SLOT] == first
    assert len(registered.history(SLOT)) == 1


def test_stale_decision_cannot_be_replayed_after_rollback(registered):
    policy = replace(POLICY, require_shadow=False)
    first, second, third = [model(registered, variant=seed)["version"] for seed in (1, 2, 3)]
    registered.promote(first, registered.evaluate_candidate(first, historical(), policy))
    old = registered.evaluate_candidate(second, historical(), policy)
    registered.promote(third, registered.evaluate_candidate(third, historical(), policy))
    assert registered.rollback(SLOT, "Fixture rollback")["version"] == first
    with pytest.raises(ModelError, match="changed"):
        registered.promote(second, old)


def test_sustained_disjoint_drift_windows_can_roll_back(registered):
    policy = replace(POLICY, require_shadow=False)
    first = model(registered)["version"]
    registered.promote(first, registered.evaluate_candidate(first, historical(), policy))
    reference = historical().rename(columns={"candidate": "prediction"})
    recent = historical("2026-12-08", better=False).rename(columns={"candidate": "prediction"})
    second_window = historical("2026-12-14", better=False).rename(columns={"candidate": "prediction"})
    options = DriftPolicy(min_rows=24, min_dates=4, brier_increase=.01)
    assert drift_report("classification", reference, reference, policy=options)["status"] == "insufficient_evidence"
    first_check = registered.monitor_drift(SLOT, reference, recent, policy=options)
    assert first_check["status"] == "possible_drift"
    assert first_check["rollback"] is None
    assert registered.monitor_drift(SLOT, reference, recent, policy=options)["rollback"] is None
    final = registered.monitor_drift(SLOT, reference, second_window, policy=options)
    assert final["rollback"]["previous_version"] == first
    assert final["rollback"]["version"] is None
    assert registered.champions() == {}


def test_regression_interval_coverage_can_be_required(registered):
    version = model(registered, "regression")["version"]
    evidence = historical(task="regression")
    options = replace(POLICY, require_shadow=False, min_interval_coverage=.8)
    missing = registered.evaluate_candidate(version, evidence, options)
    assert not missing["qualified"]
    evidence = evidence.assign(candidate_lower=0, candidate_upper=evidence.actual + 1)
    valid = registered.evaluate_candidate(version, evidence, options)
    assert valid["qualified"]
    assert valid["historical"]["candidate"]["interval_coverage"] == 1.0


def test_cutoff_sees_promotion_and_rollback_only_after_their_actual_times(registered):
    from datetime import timedelta

    item = model(registered)
    version = item["version"]
    registered.now.value += timedelta(hours=1)
    approved = registered.evaluate_candidate(version, historical(), replace(POLICY, require_shadow=False))
    registered.promote(version, approved)
    earlier = registered.now.value - timedelta(minutes=1)
    assert registered.champions(earlier) == {}
    assert registered.champion(SLOT, as_of=registered.now.value)["version"] == version
    later = registered.now.value + timedelta(hours=1)
    registered.now.value = later
    registered.rollback(SLOT, "Time-aware rollback fixture")
    assert registered.champions(later) == {}
    assert registered.champions(later - timedelta(minutes=1))[SLOT] == version
