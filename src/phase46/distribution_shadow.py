"""Stage validated threshold research and capture exact paired forecasts in shadow."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.phase1.storage import atomic_bytes, job_lock, timestamp, utc_now
from src.phase2.targets import STATS
from src.phase3.dataset import FEATURE_SCHEMA
from src.phase3.evidence import slot
from src.phase44.calibration import ProbabilityCalibrator
from src.phase46.distributions import (CALIBRATE, FIT, MIN_BRIER_CHANGE, MIN_DATES, MIN_EVENTS, MIN_PRIOR,
                                       MIN_TEST_ROWS, RECIPE, RESIDUALS, SELECT, TEST, project_distribution)


ALGORITHM = "phase46_player_count_distribution"
COMPARATOR = "phase46_paired_box_distribution"
PRIORITY = ("fta", "ftm", "blk", "stl", "tov", "oreb", "dreb", "reb", "ast", "fg3m", "fg3a", "pts",
            "fga", "fgm", "pts_reb_ast", "pts_reb", "pts_ast", "reb_ast", "stl_blk")
MAX_CAPTURE_CATEGORIES = 4


def _json(payload):
    return json.dumps(payload, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()


def capture_categories(models, game_id, limit):
    """Protect the highest-priority trials and rotate the remaining eligible families."""
    ordered = [key for key in PRIORITY if key in models]
    if len(ordered) <= limit:
        return ordered
    fixed = max(0, limit // 2)
    rotation = ordered[fixed:]
    game = str(game_id)
    index = int(game) if game.isascii() and game.isdecimal() else int(sha256(game.encode()).hexdigest()[:8], 16)
    offset = index % len(rotation)
    return ordered[:fixed] + (rotation[offset:] + rotation[:offset])[:limit - fixed]


class DistributionShadow:
    """Load immutable compatible shadow artifacts without production activation."""

    def __init__(self, model_store):
        self.root = model_store.root / "research" / "distributions"
        self.environment = model_store.environment
        self.pointer = self.root / "current.json"
        self._loaded = None

    def ready(self, cutoff):
        try:
            pointed = json.loads(self.pointer.read_bytes())["version"]
        except FileNotFoundError:
            return None
        if not isinstance(pointed, str) or not re.fullmatch(r"[a-f0-9]{64}", pointed):
            raise ValueError("Invalid count-distribution shadow version")
        if self._loaded is None or self._loaded["version"] != pointed:
            blob = (self.root / pointed / "artifact.json").read_bytes()
            if sha256(blob).hexdigest() != pointed:
                raise ValueError("Count distribution artifact checksum mismatch")
            raw = json.loads(blob)
            if (raw["algorithm"] != ALGORITHM or raw["recipe"] != RECIPE or raw["feature_schema"] != FEATURE_SCHEMA
                    or raw["environment"] != self.environment or raw["validation_status"] != "shadow"
                    or not raw["models"] or set(raw["models"]) - set(STATS)):
                raise ValueError("Incompatible count distribution shadow artifact")
            self._loaded = raw | {"version": pointed}
        return self._loaded if timestamp(self._loaded["registered_at"]) <= timestamp(cutoff) else None

    def project(self, artifact, view, game, players, frame, cutoff, *, limit=MAX_CAPTURE_CATEGORIES):
        """Return original candidate and comparator probabilities for exactly matching cases."""
        del view
        at, tipoff = timestamp(cutoff), timestamp(game["tipoff_at"])
        if at < timestamp(artifact["registered_at"]) or at >= tipoff or limit <= 0:
            return ()
        entitled = [row["player_id"] for row in players if row["player_id"] in frame.index
                    and row.get("eligibility") == "eligible"]
        if not entitled or "games_prior" not in frame or "mean_minutes_10" not in frame:
            return ()
        frame = frame.loc[entitled]
        rows = frame.loc[frame.games_prior.ge(MIN_PRIOR) & frame.mean_minutes_10.gt(0)]
        if rows.empty:
            return ()
        dates = np.repeat(tipoff.tz_convert("America/Chicago").date(), len(rows))
        projections = []
        for target in capture_categories(artifact["models"], game["game_id"], limit):
            record = artifact["models"][target]
            columns = record["model"]["columns"]
            inputs = rows.reindex(columns=columns)
            raw = project_distribution(record["model"], rows)
            calibrated = raw.calibrated(ProbabilityCalibrator(**record["calibration"]), dates, record["version_key"])
            comparator = project_distribution(record["comparator"], rows)
            mean, lower, median, upper = calibrated.summary()
            for line in record["thresholds"]:
                manifest = {key: artifact[key] for key in ("version", "algorithm", "feature_schema")} | {
                    "task": "classification", "target": target, "threshold": float(line),
                    "target_key": slot("classification", target, line), "paired_model_name": COMPARATOR,
                    "paired_model_version": f"{artifact['version']}:box",
                    "model_family": record["model"]["family"], "calibration_method": record["calibration"]["method"],
                }
                mass = calibrated.probabilities(line)
                summary = np.column_stack((mean, lower, median, upper, mass["under"], mass["push"], mass["over"]))
                projections.append((manifest, inputs, calibrated.chance(line, ">="), raw.chance(line, ">="),
                                    comparator.chance(line, ">="), summary))
        return tuple(projections)


def stage(root, candidates, *, environment="production", now=utc_now):
    """Publish only statistically qualified bundles already produced by the isolated replay."""
    from src.phase3.deployment import ModelStore

    registry = DistributionShadow(ModelStore(root, environment=environment))
    accepted = {}
    for name in PRIORITY:
        if name not in candidates:
            continue
        model = candidates[name]
        historical = model["historical"]
        comparison = historical["paired_against_box"]
        interval = comparison["paired_days_95"]
        if (interval["upper"] is None or interval["lower"] is None or interval["upper"] >= 0
                or comparison["brier_change"] > -MIN_BRIER_CHANGE or historical["test_rows"] < MIN_TEST_ROWS
                or historical["test_dates"] < MIN_DATES or historical["selected_earlier"] == "box_empirical"):
            continue
        thresholds = []
        for line in model["thresholds"]:
            check = historical["threshold_checks"].get(str(line))
            if (check and check["selection_brier_change"] < 0 and check["historical_holdout"]["brier_change"] <= 0
                    and min(check[key] for key in ("calibration_events", "calibration_non_events", "test_events",
                                                   "test_non_events")) >= MIN_EVENTS):
                thresholds.append(line)
        if thresholds:
            accepted[name] = model | {"thresholds": thresholds}
    if not accepted:
        return {"validation_status": "insufficient_evidence", "eligible_categories": []}
    digest = sha256(_json(accepted)).hexdigest()
    with job_lock(registry.root):
        at = timestamp(now())
        active = registry.ready(at)
        if active and active.get("candidate_digest") == digest:
            return active
        artifact = {"algorithm": ALGORITHM, "recipe": RECIPE, "feature_schema": FEATURE_SCHEMA,
                    "environment": environment, "validation_status": "shadow", "registered_at": at.isoformat(),
                    "candidate_digest": digest, "models": accepted,
                    "fit_dates": FIT, "residual_dates": RESIDUALS, "selection_dates": SELECT,
                    "calibration_dates": CALIBRATE, "historical_holdout_dates": TEST,
                    "maximum_capture_categories": MAX_CAPTURE_CATEGORIES,
                    "scope": "Shadow forecasts and identical-case box baselines. Promotion remains separately gated."}
        blob = _json(artifact)
        version = sha256(blob).hexdigest()
        atomic_bytes(registry.root / version / "artifact.json", blob)
        atomic_bytes(registry.pointer, _json({"version": version}))
    return json.loads(blob) | {"version": version}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--environment", choices=("production", "simulation"), default="production")
    parser.add_argument("--candidates", required=True, type=Path)
    args = parser.parse_args()
    candidates = json.loads(args.candidates.read_bytes())
    result = stage(args.root, candidates, environment=args.environment)
    print(json.dumps({"categories": list(result.get("models", ())),
                      **{key: value for key, value in result.items() if key != "models"}}, indent=2))


if __name__ == "__main__":
    main()
