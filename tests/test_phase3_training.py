"""Tests for chronological candidate estimation and its point-in-time input contract."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.phase3.dataset import (FEATURE_SCHEMA, TrainingDataset, build_dataset, build_features, forecast_features,
                                nonregular_game_ids, prepare_history, published_history, select_features)
from src.phase3.distribution import history_from_view
from src.phase3.evidence import prospective_examples
from src.phase3.learning import readiness
from src.phase3.training import (TrainingConfig, TrainingUnavailable, chronological_split, fit_candidate,
                                 model_registry, oof_minutes, predict_bundle, probability_metrics, projection,
                                 reference_regression, walk_forward)


def player(game, date, *, points=20, minutes=28, team="AAA", **extra):
    return dict(game_id=game, player_id=1, game_date=date, season="2026-27", team=team, opponent="BBB", home=True,
                pts=points, minutes=minutes, reb=4, ast=6, fga=6, stl=1, blk=2, **extra)


class View:
    def __init__(self, tables):
        self.tables = tables

    def read(self, name):
        return self.tables.get(name, pd.DataFrame())


def test_strict_prior_date_and_workload_windows_exclude_same_day():
    history = pd.DataFrame([player("g1", "2026-11-01", points=100, minutes=100),
                            player("g2", "2026-11-05", points=10, minutes=15),
                            player("g3a", "2026-11-10", points=30),
                            player("g3b", "2026-11-10", points=40, team="CCC")])
    features = build_features(history).set_index("game_id")
    assert features.loc["g3a", "last_pts"] == features.loc["g3b", "last_pts"] == 10
    assert features.loc["g3a", "prior_games_7d"] == 1
    assert features.loc["g3a", "workload_minutes_7d"] == 15
    assert features.loc["g3b", "changed_team"] == 1
    assert features.loc["g3b", "prior_team_games"] == 0


def test_model_feature_context_requires_timestamp_vetted_roles():
    history = pd.DataFrame([player("g1", "2026-11-01")])
    game = dict(game_id="0062600001", tipoff_at="2026-11-03T01:00:00Z", season="2026-27", regular_season=False,
                home_team="AAA", away_team="BBB")
    roster = [dict(player_id=1, availability="missing", context_features={"lineup_status": "actual",
                                                                        "expected_starter": True})]
    result = forecast_features(history, game, "home", roster, "2026-11-02T22:00:00Z",
                               prepared=prepare_history(history))
    assert result.loc[0, "last_pts"] == 20
    assert pd.isna(result.loc[0, "injury_available"]) and pd.isna(result.loc[0, "expected_starter"])
    with pytest.raises(ValueError, match="before tipoff"):
        forecast_features(history, game, "home", roster, game["tipoff_at"])


def test_published_history_keeps_seed_until_later_correction_is_known():
    seeded = player("g1", "2026-11-01", points=12, revision="seed", played=True,
                    retrieved_at="2026-12-01T00:00:00Z")
    correction = player("g1", "2026-11-01", points=99, revision="v2", played=True,
                        retrieved_at="2026-11-03T15:00:00Z")
    versions = pd.DataFrame([{key: row[key] for key in ("game_id", "revision", "retrieved_at")}
                             for row in (seeded, correction)])
    view = View({"players": pd.DataFrame([seeded, correction]), "box_versions": versions})
    assert published_history(view, "2026-11-02T08:00:00Z").empty
    assert published_history(view, "2026-11-02T12:00:00Z").pts.tolist() == [12]
    assert published_history(view, "2026-11-03T17:00:00Z").pts.tolist() == [99]


def test_current_labels_use_verified_outcomes_and_cutoff(tmp_path):
    prior = player("g1", "2026-11-01", points=16, revision="seed", played=True, retrieved_at="2026-11-02T12:00:00Z")
    completed = player("g2", "2026-11-03", points=26, revision="v2", played=True, retrieved_at="2026-11-04T01:30:00Z")
    unsafe = player("g3", "2026-11-04", points=80, revision="v3", played=True, retrieved_at="2026-11-05T04:00:00Z")
    boxes = (prior, completed, unsafe)
    versions = pd.DataFrame([{key: row[key] for key in ("game_id", "revision", "retrieved_at")} for row in boxes])
    schedule = pd.DataFrame([dict(game_id="g2", status="final", tipoff_at="2026-11-03T22:00:00Z",
                                  retrieved_at="2026-11-04T02:00:00Z"),
                             dict(game_id="g3", status="in_progress", tipoff_at="2026-11-04T22:00:00Z",
                                  retrieved_at="2026-11-05T04:30:00Z")])
    view = View({"players": pd.DataFrame(boxes), "box_versions": versions, "games": schedule})
    captures = [dict(game_id="g2", player_id=1, cutoff_at="2026-11-03T21:00:00Z", evaluated_at="2026-11-04T04:00:00Z",
                     features='{"last_pts": 17}', feature_schema=FEATURE_SCHEMA, outcome=0, actual_value=100,
                     availability="uncertain", environment="simulation")]
    before = build_dataset(view, "2026-11-03T22:05:00Z", prospective=captures)
    assert before.latest_games == 1
    after = build_dataset(view, "2026-11-05T12:00:00Z", prospective=captures)
    row = after.frame.set_index("game_id").loc["g2"]
    assert after.latest_games == 2 and after.prospective_games == 1
    assert row["actual_pts"] == 26 and row["last_pts"] == 17 and row["injury_uncertain"] == 1
    assert "g3" not in set(after.frame.game_id)


def test_nonregular_boxes_and_evaluations_do_not_enter_model_evidence():
    regular = player("0022600001", "2026-12-10", points=17, revision="regular", played=True,
                     retrieved_at="2026-12-11T05:00:00Z")
    cup = player("0062600001", "2026-12-11", points=35, revision="cup", played=True,
                 retrieved_at="2026-12-12T05:00:00Z")
    versions = pd.DataFrame([{key: row[key] for key in ("game_id", "revision", "retrieved_at")}
                             for row in (regular, cup)])
    schedule = pd.DataFrame([dict(game_id=regular["game_id"], status="final", regular_season=True,
                                  tipoff_at="2026-12-11T01:00:00Z", retrieved_at=regular["retrieved_at"]),
                             dict(game_id=cup["game_id"], status="final", regular_season=False,
                                  tipoff_at="2026-12-12T01:00:00Z", retrieved_at=cup["retrieved_at"])])
    view = View({"players": pd.DataFrame([regular, cup]), "box_versions": versions, "games": schedule})
    cutoff = "2026-12-12T12:00:00Z"
    assert published_history(view, cutoff).game_id.tolist() == [regular["game_id"]]
    assert history_from_view(view, cutoff).game_id.tolist() == [regular["game_id"]]
    assert build_dataset(view, cutoff).frame.game_id.tolist() == [regular["game_id"]]
    journal = SimpleNamespace(last_trained=lambda: {"latest_observed": regular["retrieved_at"]})
    settings = SimpleNamespace(minimum_new_games=1, minimum_new_appearances=1)
    check = readiness(view, journal, settings, cutoff)
    assert (check["ready"], check["games"], check["new_games"], check["new_appearances"]) == (False, 1, 0, 0)
    evaluations = [dict(game_id=row["game_id"], player_id=1, evaluation_status="evaluated",
                       kind="model", target="pts", threshold=20) for row in (regular, cup)]
    ledger = SimpleNamespace(evaluations=lambda *, official_only: evaluations)
    assert len(prospective_examples(ledger)) == 2
    examples = prospective_examples(ledger, exclude_games=nonregular_game_ids(view))
    assert [item["row"]["game_id"] for item in examples] == [regular["game_id"]]


def fixture_dataset():
    dates = pd.date_range("2026-01-01", periods=44)
    points = 8 + np.arange(220) % 28
    sample = pd.DataFrame({
        "game_id": ["g" + str(index) for index in range(220)], "player_id": np.tile(np.arange(5), 44),
        "game_date": dates.repeat(5), "season": "2025-26", "actual_pts": points,
        "actual_minutes": 12 + np.arange(220) % 27, "last_pts": points - 1,
        "mean_pts_10": points.astype(float), "mean_minutes_10": (12 + np.arange(220) % 27).astype(float),
        "season_pts": points - 2, "ewm_pts_10": points - .5, "home": 1., "opponent": "BBB",
    })
    return TrainingDataset(sample, "fixture", cutoff="2026-02-15T00:00:00+00:00")


def test_walk_forward_and_fixed_selection_holdout_use_distinct_dates():
    data = fixture_dataset().frame
    config = TrainingConfig(selection_from="2026-02-01", holdout_from="2026-02-08")
    fit, calib, validation, test = [data.game_date.iloc[index] for index in chronological_split(data.game_date, config)]
    assert fit.max() < calib.min() <= calib.max() < validation.min() < test.min()
    assert validation.min() == pd.Timestamp("2026-02-01")
    assert test.min() == pd.Timestamp("2026-02-08")
    for train, predicted in walk_forward(data.game_date):
        assert data.game_date.iloc[train].max() < data.game_date.iloc[predicted].min()


def test_regression_preserves_conditional_intervals_and_artifact_shape():
    data = fixture_dataset()
    cfg = TrainingConfig(min_fit_rows=25, min_eval_rows=10, min_calibration_rows=10)
    result = fit_candidate(data, "minutes", algorithm="ridge", columns=["mean_minutes_10", "opponent"],
                           config=cfg, comparator=reference_regression("minutes"))
    point = projection(result.bundle, result.sample)
    assert np.all((point["lower"] >= 0) & (point["lower"] <= point["median"]) & (point["median"] <= point["upper"]))
    assert result.manifest["target_key"] == "regression:minutes"
    assert result.manifest["test_start"] > result.manifest["validation_end"]
    assert {"candidate", "champion", "candidate_lower", "candidate_upper"}.issubset(result.validation)
    assert result.test["mae"] < 1.
    json.dumps(result.manifest, allow_nan=False)
    with pytest.raises(ValueError, match="schema"):
        predict_bundle(result.bundle, result.sample.drop(columns="opponent"))


def test_classification_keeps_four_chronological_stages_and_calibrated_range():
    cfg = TrainingConfig(min_fit_rows=25, min_eval_rows=10, min_calibration_rows=10, search_trials=2)
    result = fit_candidate(fixture_dataset(), "pts", task="classification", threshold=20, algorithm="logistic",
                           columns=["last_pts", "home"], config=cfg)
    values = predict_bundle(result.bundle, result.sample)
    assert ((values >= 0) & (values <= 1)).all()
    assert len(result.manifest["hyperparameter_trials"]) == 2
    assert "raw" in result.manifest["metrics"]["calibration_comparison"]
    assert result.manifest["calibration_end"] < result.manifest["validation_start"] < result.manifest["test_start"]


def test_projection_features_are_out_of_fold_and_cannot_use_actual_minutes():
    dataset = fixture_dataset()
    config = TrainingConfig(min_fit_rows=20, min_eval_rows=10, min_calibration_rows=10)
    minutes, folds = oof_minutes(dataset.frame, ["mean_minutes_10"], config)
    assert np.isnan(minutes[:50]).all() and np.isfinite(minutes[60:]).any()
    assert folds and all(fold["trained_through"] < fold["forecast_from"] for fold in folds)
    challenger = fit_candidate(dataset, "pts", algorithm="ridge",
                               columns=["home", "mean_minutes_10", "projected_minutes"], config=config)
    assert challenger.bundle["minutes_estimator"] is not None
    assert "projected_minutes" not in challenger.sample
    assert np.isfinite(predict_bundle(challenger.bundle, challenger.sample)).all()
    with pytest.raises(ValueError, match="registered"):
        fit_candidate(dataset, "pts", algorithm="ridge", columns=["actual_minutes"], config=config)


def test_sparse_context_and_optional_dependency_are_reported():
    cfg = TrainingConfig(min_fit_rows=25, min_eval_rows=10, min_calibration_rows=10)
    dataset = fixture_dataset()
    dataset.frame["injury_available"] = np.nan
    with pytest.raises(TrainingUnavailable, match="timestamped"):
        fit_candidate(dataset, "pts", algorithm="ridge", columns=["injury_available"], config=cfg)
    catalog = {model["algorithm"]: model for model in model_registry()}
    assert all(name in catalog for name in ("xgboost", "lightgbm", "catboost", "extra_trees", "hist_gradient", "ensemble"))
    assert set(catalog["ridge"]["tasks"]) == {"regression"}


@pytest.mark.parametrize("family", ["xgboost", "lightgbm", "catboost"])
def test_optional_families_train_when_available(family):
    # In the default environment, unavailable native libraries are supported skips.
    decision = next(row for row in model_registry() if row["algorithm"] == family)
    if not decision["available"]:
        pytest.skip(decision["reason"])
    cfg = TrainingConfig(min_fit_rows=25, min_eval_rows=10, min_calibration_rows=10)
    result = fit_candidate(fixture_dataset(), "pts", task="classification", algorithm=family,
                           threshold=20, columns=["last_pts", "home"], config=cfg)
    assert len(predict_bundle(result.bundle, result.sample))
    regression = fit_candidate(fixture_dataset(), "pts", algorithm=family,
                               columns=["last_pts", "home"], config=cfg)
    assert np.isfinite(predict_bundle(regression.bundle, regression.sample)).all()


def test_exact_brier_and_reliability_bin_counts():
    metrics = probability_metrics([0, 1, 1], [.1, .9, .5])
    assert metrics["brier"] == pytest.approx((.01 + .01 + .25) / 3)
    assert sum(item["n"] for item in metrics["reliability"]) == 3
    assert metrics["ece"] == pytest.approx(.7 / 3)
    assert "mean_pts_30" in select_features("combined", (30,), target="pts")
    assert "std_pts_3" not in select_features("combined", (30,), target="pts")


def test_verified_operational_games_remain_in_training_after_rolling_window(tmp_path):
    prior = player("g-old", "2026-10-21", points=13, revision="seed", played=True,
                   retrieved_at="2026-10-22T11:00:00Z")
    finished = player("g-finish", "2026-10-23", points=26, revision="box-1", played=True,
                      retrieved_at="2026-10-24T05:00:00Z")
    game = dict(game_id="g-finish", status="final", tipoff_at="2026-10-24T00:00:00Z",
                retrieved_at="2026-10-24T05:00:00Z")
    view = View({"players": pd.DataFrame([prior, finished]),
                 "box_versions": pd.DataFrame([{"game_id": row["game_id"], "revision": row["revision"],
                                                "retrieved_at": row["retrieved_at"]} for row in (prior, finished)]),
                 "games": pd.DataFrame([game])})
    cutoff = "2026-12-04T17:00:00Z"
    full = build_dataset(view, cutoff, include_historical=False, feature_cache=tmp_path)
    rolled = build_dataset(view, cutoff, include_historical=False, recent_days=30)
    assert full.frame.actual_pts.tolist() == [26.0]
    assert full.frame.last_pts.tolist() == [13.0]
    assert rolled.frame.empty
    assert len(list(tmp_path.glob("*.parquet"))) == 1
    assert build_dataset(view, cutoff, include_historical=False, feature_cache=tmp_path).version == full.version
