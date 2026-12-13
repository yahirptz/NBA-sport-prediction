from copy import deepcopy
from hashlib import sha256

import pandas as pd

from src.phase2.prediction import ForecastBatch
from src.phase3.dataset import FEATURE_SCHEMA
from src.phase3.deployment import ModelStore
from src.phase3.inference import AdaptivePredictor
from src.phase45 import shadow
from src.phase45.opportunities import PROFILE_FIELDS


def _publish(root):
    models = {}
    for target in shadow.TARGETS:
        columns = sum(shadow._columns(target), [])
        width = len(columns)
        models[target] = {"columns": columns, "fill": [0.] * width, "center": [0.] * width, "scale": [1.] * width,
                          "weights": [0.] * width, "intercept": 0.,
                          "calibrator": {"method": "platt", "model_version": f"{shadow.ALGORITHM}:{target}",
                                         "trained_from": "2026-03-16", "trained_through": "2026-04-12",
                                         "rows": 200, "parameters": [0., 1.]}}
    artifact = {"algorithm": shadow.ALGORITHM, "feature_schema": FEATURE_SCHEMA,
                "environment": "production", "validation_status": "shadow",
                "opportunity_recipe": shadow.OPPORTUNITY_RECIPE,
                "registered_at": "2026-12-12T18:00:00Z", "models": models}
    registry = shadow.OpportunityShadow(ModelStore(root))
    payload = shadow._json(artifact)
    version = sha256(payload).hexdigest()
    path = registry.root / version / "artifact.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    registry.pointer.write_bytes(shadow._json({"version": version}))
    return path, version


def _appearances():
    rows = []
    for key in (10, 20):
        for day in range(1, 7):
            rows.append({"player_id": key, "game_id": f"old{key}-{day}", "game_date": f"2026-12-0{day}", "team_id": 7,
                         "on_court_minutes": 25., "available_at": pd.Timestamp("2026-12-11T20:00Z" if key == 10
                                                                                 else "2026-12-13T20:00Z"),
                         **dict.fromkeys(PROFILE_FIELDS, 6)})
    return pd.DataFrame(rows)


def _predictor(root):
    current = [{"target": "reb", "threshold": 5, "kind": "model", "probability": .61},
               {"target": "ast", "threshold": 3, "kind": "model", "probability": .41}]
    players = [{"player_id": key, "team_id": 7, "eligibility": "eligible", "predictions": deepcopy(current)}
               for key in (10, 20)]
    original = ForecastBatch(players, "frozen", {})

    class Reference:
        def build(self, *args, **kwargs):
            return original

    columns = sorted(set(sum((shadow._columns(target)[0] for target in shadow.TARGETS), [])))
    features = pd.DataFrame(0., columns=columns, index=[10, 20])
    return AdaptivePredictor(Reference(), ModelStore(root), build_features=lambda *args: features), original


def test_live_challenger_uses_real_receipt_and_matching_events_without_touching_production(tmp_path, monkeypatch):
    _, version = _publish(tmp_path)
    monkeypatch.setattr(shadow, "read_saved", lambda view, cutoff: (_appearances(), pd.DataFrame()))
    predictor, original = _predictor(tmp_path)
    game = {"tipoff_at": "2026-12-12T22:00:00Z"}
    assert predictor.build(None, game, "2026-12-12T18:10Z", data_cutoff="2026-12-12T17:59Z") == original
    trial = predictor.build(None, game, "2026-12-12T18:10Z")
    assert trial.players[0]["predictions"][:2] == original.players[0]["predictions"]
    assert trial.players[1] == original.players[1]
    assert {(row["target"], row["threshold"], row["kind"], row["model_version"])
            for row in trial.players[0]["predictions"][2:]} == {("reb", 5, "shadow", version), ("ast", 3, "shadow", version)}
    assert all(row["features"]["opportunity_games"] == 6 for row in trial.players[0]["predictions"][2:])
    assert len(trial.context["phase3_models"]) == 2
    assert predictor.build(None, game, "2026-12-12T21:59:55Z") == original
    assert predictor.build(None, game, "2026-12-12T22:01Z") == original
    assert ModelStore(tmp_path).champions() == {}


def test_corrupt_shadow_artifact_preserves_reference(tmp_path):
    path, _ = _publish(tmp_path)
    path.write_text("corrupt")
    predictor, original = _predictor(tmp_path)
    assert predictor.build(None, {"tipoff_at": "2026-12-12T22:00Z"}, "2026-12-12T20:00Z") == original
