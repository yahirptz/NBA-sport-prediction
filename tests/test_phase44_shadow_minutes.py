"""The minutes experiment must never change official model eligibility or probabilities."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.phase2.prediction import ForecastBatch
from src.phase3.deployment import ModelStore
from src.phase3.inference import AdaptivePredictor
from src.phase44 import shadow_minutes
from src.phase44.minutes import ROLE_COLUMNS


def test_stage_once_and_capture_only_later_eligible_shadow_projections(tmp_path, monkeypatch):
    ready = datetime(2026, 12, 11, 18, tzinfo=timezone.utc)
    tipoff = ready + timedelta(hours=2)
    matches = pd.date_range("2026-01-04", periods=76)
    counts = np.arange(len(matches))
    archive = pd.DataFrame({column: np.mod(counts, 24).astype(float) for column in ROLE_COLUMNS})
    archive["game_date"] = matches
    archive["game_id"] = counts.astype(str)
    archive["player_id"] = 1
    archive["actual_minutes"] = 10 + np.mod(counts, 24)
    monkeypatch.setattr(shadow_minutes, "archival_features", lambda root, cutoff: archive)
    manifest = shadow_minutes.stage(tmp_path, now=lambda: ready)
    assert manifest["provenance"]["fit_through"] == "2026-03-15"
    assert manifest["provenance"]["fit_rows"] == int((matches < "2026-03-16").sum())

    def no_refit(*args):
        raise AssertionError("Staging a second time must preserve the original version")

    monkeypatch.setattr(shadow_minutes, "archival_features", no_refit)
    assert shadow_minutes.stage(tmp_path, now=lambda: ready + timedelta(seconds=1)) == manifest
    models = ModelStore(tmp_path)
    assert models.champions() == {} and list(models.challengers()) == []
    original = ForecastBatch([
        {"player_id": 1, "eligibility": "eligible", "context_features": {},
         "predictions": [{"target": "pts", "threshold": 20, "probability": .6}]},
        {"player_id": 2, "eligibility": "excluded", "predictions": []},
    ], "frozen", {})

    class Reference:
        def build(self, view, game, now, **kwargs):
            return deepcopy(original)

    game = {"game_id": "upcoming", "tipoff_at": tipoff.isoformat()}

    def features(*args):
        assert [row["player_id"] for row in args[2]] == [1]
        return pd.DataFrame({column: [5.] for column in ROLE_COLUMNS}, index=[1])

    predictor = AdaptivePredictor(Reference(), models, build_features=features)
    assert predictor.build(None, game, ready + timedelta(minutes=1),
                           data_cutoff=ready - timedelta(seconds=1)) == original
    captured = predictor.build(None, game, ready + timedelta(seconds=1))
    assert captured.players[0]["predictions"] == original.players[0]["predictions"]
    assert captured.players[1] == original.players[1]
    records = captured.players[0]["context_features"]["phase3_projections"]["regression:minutes"]
    projection = next(row for row in records if row["role"] == "shadow")
    assert projection["lower"] <= projection["median"] == projection["expected"] <= projection["upper"]
    assert projection["version"] == manifest["version"]
    assert projection["point_statistic"] == "median"
    assert models.champions() == {}


def test_artifact_corruption_falls_back_to_original_forecasts(tmp_path, monkeypatch):
    registry = shadow_minutes.MinutesShadow(ModelStore(tmp_path))
    assert registry.ready(pd.Timestamp("2026-12-11T18:00Z")) is None
    identity = "1" * 64
    path = registry.root / identity
    path.mkdir(parents=True)
    (path / "model.joblib").write_bytes(b"corrupt")
    manifest = {"version": identity, "registered_at": "2026-12-11T18:00Z",
                "feature_columns": list(ROLE_COLUMNS), "target_key": "regression:minutes"}
    monkeypatch.setattr(shadow_minutes.MinutesShadow, "manifest", lambda self: manifest)
    original = ForecastBatch([{"player_id": 1, "eligibility": "eligible", "predictions": []}], "frozen", {})

    class Reference:
        def build(self, *args, **kwargs):
            return original

    predictor = AdaptivePredictor(Reference(), ModelStore(tmp_path), build_features=lambda *args: pd.DataFrame(
        {column: [0.] for column in ROLE_COLUMNS}, index=[1]))
    assert predictor.build(None, {"tipoff_at": "2026-12-11T19:00Z"}, "2026-12-11T18:30Z") == original
