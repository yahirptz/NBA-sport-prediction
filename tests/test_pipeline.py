from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.baseline import baselines
from src.download_data import SEASONS
from src.evaluate import bootstrap
from src.feature_engineering import defense_history, engineer, feature_names
from src.predict import hypothetical, load_models, predict_row
from src.preprocess import PROCESSED, STATS, TARGETS, clean, splits
from src.train_models import pipeline


@pytest.fixture
def raw():
    rows = []
    for index, date in enumerate(["2023-03-01", "2023-03-02", "2023-10-25", "2023-10-26"]):
        for player in [1, 2]:
            rows.append(dict.fromkeys(STATS, 1) | {
                "game_id": f"{index}", "game_date": date, "season": "2022-23" if index < 2 else "2023-24",
                "player_id": player, "player_name": f"Player {player}", "team": "aaa" if player == 1 else "bbb",
                "opponent": "BBB" if player == 1 else "AAA", "home": player == 1, "minutes": 22+index,
                "pts": (10, 20, 30, 10)[index], "reb": 4+index, "ast": 2+index,
            })
    return pd.DataFrame(rows)


def test_schema_duplicate_targets_and_sort(raw):
    with pytest.raises(ValueError, match="Missing columns"):
        clean(raw.drop(columns="game_id"))
    data, summary = clean(pd.concat([raw.iloc[::-1], raw.iloc[:1]]))
    assert summary["duplicates_removed"] == 1
    assert data.game_date.is_monotonic_increasing
    assert data.team.iloc[0] == "AAA"
    assert data.target_pts.tolist() == [0, 0, 1, 1, 1, 1, 0, 0]
    for stat in ("reb", "ast"):
        assert data[f"target_{stat}"].tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
    with pytest.raises(ValueError, match="Conflicting"):
        clean(pd.concat([raw, raw.iloc[:1].assign(pts=42)]))


def test_rolling_and_season_reset(raw):
    data, _ = clean(raw)
    features = engineer(data).query("player_id == 1").reset_index(drop=True)
    assert np.isnan(features.mean_pts_3.iloc[0])
    assert features.mean_pts_3.tolist()[1:] == [10, 15, 20]
    assert features.hit_pts_3.iloc[3] == pytest.approx(2/3)
    assert np.isnan(features.season_pts.iloc[2])
    assert features.season_pts.iloc[3] == 30
    assert features.last_pts.iloc[2] == 20
    assert features.back_to_back.iloc[1] == 1
    assert features.days_rest.iloc[1] == 0


def test_current_future_and_same_day_opponent_leakage(raw):
    data, _ = clean(raw)
    before = engineer(data)
    changed = data.copy()
    date = pd.Timestamp("2023-03-02")
    changed.loc[changed.game_date.ge(date), STATS] = 50
    after = engineer(changed)
    columns = list(set(before) - set(data)) + ["opponent", "home"]
    assert_frame_equal(before.loc[before.game_date.le(date), columns], after.loc[after.game_date.le(date), columns])
    assert before.loc[before.game_date.gt(date), "opponent_points_allowed_10"].iloc[0] != after.loc[
        after.game_date.gt(date), "opponent_points_allowed_10"].iloc[0]
    assert set().union(*(feature_names(stat, 10, "context") for stat in TARGETS)).isdisjoint(STATS)


def test_chronological_splits():
    d = pd.DataFrame({"season": SEASONS, "game_date": pd.to_datetime([f"{s[:4]}-11-01" for s in SEASONS])})
    train, valid, test = splits(d)
    assert list(train.season) == SEASONS[:3]
    assert train.game_date.max() < valid.game_date.min() < test.game_date.min()
    with pytest.raises(ValueError):
        splits(d.iloc[1:])


def test_model_unknown_category_missing_history_and_serialization(raw, tmp_path):
    data, _ = clean(raw)
    features = engineer(data)
    columns = feature_names("pts", 10, "context")
    model = pipeline("logistic", {"C": 1.0}, columns).fit(features[columns], features.target_pts)
    unseen = features.iloc[:2][columns].assign(opponent="ZZZ")
    p = model.predict_proba(unseen)
    assert p.shape == (2, 2)
    assert ((p >= 0) & (p <= 1)).all()
    assert np.allclose(p.sum(axis=1), 1)
    file = tmp_path / "model.joblib"
    joblib.dump(model, file)
    assert np.allclose(joblib.load(file).predict_proba(unseen), p)
    assert baselines(features, features.iloc[:2], "pts")["historical_hit_rate"][1].tolist() == [.5, .5]
    assert baselines(features, features, "pts")["historical_average"][1] is None


def test_hypothetical_matches_historical_feature_row(raw):
    data, _ = clean(raw)
    observed = engineer(data).query("player_id == 1 and game_id == '2'")
    row, past = hypothetical(data, 1, "BBB", True, "2023-10-25")
    columns = feature_names("pts", 10, "context")
    assert_frame_equal(observed[columns].reset_index(drop=True), row[columns].reset_index(drop=True),
                       check_dtype=False)
    assert len(past) == 2
    assert np.isnan(row.pts.iloc[0])
    with pytest.raises(ValueError, match="no recorded appearance"):
        hypothetical(data, 99, "BBB", True, "2023-10-25")


def test_defense_join_normalizes_keys_and_excludes_prediction_date(raw):
    data, _ = clean(raw)
    games = data.astype({"opponent": "string", "game_date": "datetime64[us]"})
    requests = pd.DataFrame({
        "game_date": pd.to_datetime(["2023-10-25", "2023-03-01", "2023-03-02"]).astype("datetime64[ns]"),
        "opponent": pd.Series(["BBB", "BBB", "BBB"], dtype=object),
    })
    np.testing.assert_allclose(defense_history(games, requests), [15, np.nan, 10], equal_nan=True)


def test_grouped_bootstrap_is_paired():
    rows = bootstrap(pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-03"]), np.array([0, 1, 1]),
                     np.array([.1, .9, .9]), np.array([.1, .9, .9]), 100)
    differences = [row for row in rows if row["comparison"] == "model_minus_baseline"]
    assert all(row["estimate"] == row["low"] == row["high"] == 0 and row["clusters"] == 2 for row in differences)


@pytest.mark.skipif(not Path("results/tables/test_results.csv").exists(), reason="Run the full pipeline first")
def test_saved_prediction_and_dashboard():
    from streamlit.testing.v1 import AppTest

    games = pd.read_parquet(PROCESSED)
    test = games.loc[games.season.eq("2025-26")].iloc[0]
    bundles = load_models()
    row, _ = hypothetical(games, test.player_id, test.opponent, bool(test.home), test.game_date)
    p = predict_row(row, bundles)
    for stat in TARGETS:
        output = pd.read_parquet(Path("results/predictions") / f"{stat}.parquet")
        saved = output.loc[output.player_id.eq(test.player_id) & output.game_id.eq(test.game_id), "selected"].iloc[0]
        assert p[stat] == pytest.approx(saved, abs=1e-10)
    with pytest.raises(ValueError, match="after the validation"):
        predict_row(row.assign(game_date=pd.Timestamp("2025-04-13")), bundles)
    app = AppTest.from_file(Path("app.py").resolve(), default_timeout=45)
    app.query_params["view"] = "research"
    app.run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert {metric.label for metric in app.metric} >= {"20+ points", "5+ rebounds", "3+ assists"}
    app.radio[0].set_value("Hypothetical matchup").run()
    labels = {"pts": "20+ points", "reb": "5+ rebounds", "ast": "3+ assists"}
    for player in ("Stephen Curry", "Nikola Jokic", "Jayson Tatum"):
        appearance = games.loc[games.season.eq("2025-26") & games.player_name.eq(player)].iloc[0]
        app.selectbox[0].set_value(appearance.player_id)
        app.selectbox[1].set_value(appearance.opponent)
        app.radio[1].set_value("Home" if appearance.home else "Away")
        app.date_input[0].set_value(appearance.game_date.date())
        app.button[0].click().run()
        assert not app.exception and not app.warning
        displayed = {metric.label: metric.value for metric in app.metric}
        for stat, label in labels.items():
            output = pd.read_parquet(Path("results/predictions") / f"{stat}.parquet")
            same_game = output.player_id.eq(appearance.player_id) & output.game_id.eq(appearance.game_id)
            assert displayed[label] == f"{output.loc[same_game, 'selected'].item():.1%}"
