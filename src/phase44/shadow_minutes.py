"""Stage the tested minutes quantiles for future official forecasts in shadow."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version as dependency_version
from io import BytesIO
import json
from pathlib import Path
import platform
import re

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from src.phase1.storage import atomic_bytes, job_lock, timestamp, utc_now
from src.phase3.dataset import FEATURE_SCHEMA
from src.phase3.deployment import ModelStore
from src.phase3.training import TrainingConfig
from src.phase44.minutes import (ARCHIVE_START, FINAL_CALIBRATION_FROM, HOLDOUT_FROM, HOLDOUT_THROUGH, LEVELS, ROLE_COLUMNS,
                                  _train_rows, archival_features, fit_minute_quantiles, project_minute_quantiles)


RECIPE = "phase44_hist_gradient_minute_quantiles_1"
DEPENDENCIES = ("joblib", "numpy", "pandas", "scikit-learn", "scipy")


def _dependencies():
    return {package: dependency_version(package) for package in DEPENDENCIES} | {"python": platform.python_version()}


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


class MinutesShadow:
    """Read the dedicated shadow pointer without entering the deployment registry."""

    def __init__(self, models):
        self.root = models.root / "research" / "minutes"
        self.environment = models.environment
        self.pointer = self.root / "current.json"
        self._loaded = None

    def manifest(self):
        try:
            pointer = json.loads(self.pointer.read_bytes())
        except FileNotFoundError:
            return None
        identity = pointer["version"]
        if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
            raise ValueError("Invalid minutes shadow version")
        manifest = json.loads((self.root / identity / "manifest.json").read_bytes())
        if (manifest["version"] != identity or manifest["environment"] != self.environment
                or manifest["algorithm"] != RECIPE or manifest["feature_schema"] != FEATURE_SCHEMA
                or tuple(manifest["feature_columns"]) != ROLE_COLUMNS
                or manifest["validation_status"] != "shadow"):
            raise ValueError("Incompatible minutes shadow metadata")
        return manifest

    def ready(self, cutoff):
        manifest = self.manifest()
        if manifest is not None and timestamp(manifest["registered_at"]) <= timestamp(cutoff):
            return manifest
        return None

    def project(self, manifest, frame):
        identity = manifest["version"]
        if self._loaded is None or self._loaded[0] != identity:
            stored = (self.root / identity / "model.joblib").read_bytes()
            if sha256(stored).hexdigest() != identity or manifest["dependencies"] != _dependencies():
                raise ValueError("The minutes shadow artifact or dependency versions changed")
            bundle = joblib.load(BytesIO(stored))
            if bundle["provenance"] != manifest["provenance"] or len(bundle["models"]) != len(LEVELS):
                raise ValueError("The minutes shadow bundle does not match its manifest")
            self._loaded = identity, bundle["models"]
        with threadpool_limits(limits=1):
            result = project_minute_quantiles(self._loaded[1], frame)
        return result.rename(columns={"minutes_median": "median", "minutes_mean": "expected",
                                      "minutes_lower": "lower", "minutes_upper": "upper"})


def stage(root, *, environment="production", threads=2, now=utc_now):
    """Train the locked benchmark recipe once and publish it atomically to this environment."""
    registry = MinutesShadow(ModelStore(root, environment=environment))
    with job_lock(registry.root):
        if manifest := registry.manifest():
            return manifest
        began = timestamp(now())
        config = TrainingConfig(threads=threads)
        features = archival_features(root, began)
        fit = _train_rows(features.loc[features.game_date.between(ARCHIVE_START, FINAL_CALIBRATION_FROM,
                                                                  inclusive="left")], config)
        sample_columns = ["game_id", "player_id", "game_date", "actual_minutes", *ROLE_COLUMNS]
        sample = fit[sample_columns]
        provenance = {
            "fit_first_date": sample.game_date.min().date().isoformat(),
            "fit_through": sample.game_date.max().date().isoformat(),
            "fit_rows": len(sample), "fit_source": "immutable_seed_regular_season_boxes",
            "fit_sample_sha256": sha256(pd.util.hash_pandas_object(sample, index=False).to_numpy().tobytes()).hexdigest(),
            "benchmark_holdout": [HOLDOUT_FROM, HOLDOUT_THROUGH],
            "training_configuration": asdict(config), "quantiles": list(LEVELS),
        }
        models = fit_minute_quantiles(sample, config)
        dependency_versions = _dependencies()
        artifact = BytesIO()
        joblib.dump({"models": models, "provenance": provenance}, artifact, compress=3)
        blob = artifact.getvalue()
        identity = sha256(blob).hexdigest()
        path = registry.root / identity
        manifest = {
            "version": identity, "model_version": identity, "environment": environment, "registered_at": timestamp(now()).isoformat(),
            "selection": "phase44_minutes_chronological_validation", "validation_status": "shadow",
            "feature_schema": FEATURE_SCHEMA, "feature_columns": list(ROLE_COLUMNS), "algorithm": RECIPE,
            "point_statistic": "median", "task": "regression", "target": "minutes", "target_key": "regression:minutes",
            "conditional_on_participation": True, "training_configuration": {"interval_coverage": .8},
            "provenance": provenance, "dependencies": dependency_versions,
        }
        # An interruption leaves an unreferenced artifact. The worker only reads the pointer.
        atomic_bytes(path / "model.joblib", blob)
        atomic_bytes(path / "manifest.json", _json(manifest))
        atomic_bytes(registry.pointer, _json({"version": identity}))
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--environment", choices=("production", "simulation"), default="production")
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    print(json.dumps(stage(args.root, environment=args.environment, threads=args.threads), indent=2))


if __name__ == "__main__":
    main()
