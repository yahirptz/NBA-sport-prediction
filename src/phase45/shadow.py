"""Stage and serve bounded on-court opportunity challengers for frozen NBA conditions."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit

from src.phase1.storage import ParquetStore, atomic_bytes, job_lock, timestamp, utc_now
from src.phase1.validation import TEAM_IDS
from src.phase3.dataset import FEATURE_SCHEMA
from src.phase3.evidence import slot
from src.phase44.calibration import ProbabilityCalibrator
from src.phase45.opportunities import RECIPE as OPPORTUNITY_RECIPE, opportunity_profiles
from src.phase45.store import read_saved


ALGORITHM = "phase45_opportunity_logistic_v1"
TARGETS = {"reb": 5, "ast": 3}
FIT_FROM, FIT_THROUGH = "2025-11-01", "2026-02-28"
CALIBRATE_FROM, CALIBRATE_THROUGH = "2026-03-16", "2026-04-12"
HOLDOUT_FROM, HOLDOUT_THROUGH = "2026-10-20", "2026-11-29"
MIN_APPEARANCES, MIN_MINUTES = 5, 50
COMMON = ("home", "games_prior", "prior_team_games", "mean_minutes_10", "opportunity_games", "opportunity_minutes")
EXPOSURE = {
    "reb": ("team_missed_fga", "opponent_missed_fga", "player_rebounds",
            "team_defensive_rebounds_after_missed_fg", "opponent_defensive_rebounds_after_missed_fg"),
    "ast": ("teammate_fgm", "player_fga", "player_points", "team_fga"),
}


def _columns(target):
    box = [name for name in COMMON if not name.startswith("opportunity_")]
    box += [f"last_{target}", f"mean_{target}_10", f"ewm_{target}_10", f"season_{target}"]
    exposures = ["opportunity_games", "opportunity_minutes",
                 *(f"opportunity_{field}_per_minute" for field in EXPOSURE[target])]
    return box, exposures


def _json(document):
    return json.dumps(document, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()


def _supported(frame):
    return frame.opportunity_games.ge(MIN_APPEARANCES) & frame.opportunity_minutes.ge(MIN_MINUTES)


def _matrix(frame, columns):
    return frame[columns].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)


def _raw(model, rows):
    vectors = _matrix(rows, model["columns"])
    filled = np.where(np.isfinite(vectors), vectors, model["fill"])
    return expit((filled - model["center"]) / model["scale"] @ np.asarray(model["weights"]) + model["intercept"])


def _score(model, rows, target):
    raw = _raw(model, rows)
    calibrator = ProbabilityCalibrator(**model["calibrator"])
    probability = calibrator.apply(raw, model_version=f"{ALGORITHM}:{target}", observation_dates=rows.game_date)
    return raw, probability


def _fit(fit, calibration, columns, target, threshold):
    from sklearn.linear_model import LogisticRegression
    from src.phase44.calibration import fit_calibrator

    matrix = _matrix(fit, columns)
    fill = fit[columns].replace([np.inf, -np.inf], np.nan).median().fillna(0.).to_numpy(dtype=float)
    values = np.where(np.isfinite(matrix), matrix, fill)
    center, scale = values.mean(axis=0), values.std(axis=0)
    scale[scale <= 0.] = 1.
    fit_y = fit[f"actual_{target}"].ge(threshold).astype(int)
    binary = LogisticRegression(C=.15, max_iter=200).fit((values - center) / scale, fit_y)
    model = {"columns": columns, "fill": fill.tolist(), "center": center.tolist(), "scale": scale.tolist(),
             "weights": binary.coef_[0].tolist(), "intercept": float(binary.intercept_[0])}
    y = calibration[f"actual_{target}"].ge(threshold).astype(int)
    adjustment = fit_calibrator("platt", _raw(model, calibration), y, calibration.game_date,
                                model_version=f"{ALGORITHM}:{target}")
    return model | {"calibrator": asdict(adjustment)}


def fit_challengers(archive, opportunities):
    """Fit paired box and opportunity models before an independent historical window."""
    from src.phase3.deployment import paired_day_bootstrap
    from src.phase3.training import probability_metrics

    if opportunities.empty or archive.empty:
        raise ValueError("Refresh the locally verified opportunity cache and load archived boxes before staging")
    if not opportunities["method"].eq(OPPORTUNITY_RECIPE).all():
        raise ValueError("Opportunity input must match the currently validated reconstruction recipe")
    core = ("player_id", "game_date", "team", *(f"actual_{target}" for target in TARGETS))
    columns = list(dict.fromkeys((*core, *(column for target in TARGETS for column in _columns(target)[0]))))
    archive = archive.loc[archive.game_date.between(FIT_FROM, HOLDOUT_THROUGH), columns].reset_index(drop=True)
    team_ids = archive.team.map(TEAM_IDS | {"SAS": TEAM_IDS["SAN"]})
    queries = archive[["player_id", "game_date"]].assign(team_id=team_ids)
    profiles = opportunity_profiles(opportunities, queries, strict=False)
    features = pd.concat([archive, profiles], axis=1)
    features = features.loc[_supported(features) & team_ids.notna()]
    models, comparison = {}, {}
    for target, threshold in TARGETS.items():
        known = features.loc[features[f"actual_{target}"].notna()]
        fit = known.loc[known.game_date.between(FIT_FROM, FIT_THROUGH)]
        calibration = known.loc[known.game_date.between(CALIBRATE_FROM, CALIBRATE_THROUGH)]
        holdout = known.loc[known.game_date.between(HOLDOUT_FROM, HOLDOUT_THROUGH)]
        if min(len(fit), len(calibration), len(holdout)) < 200:
            raise ValueError(f"Insufficient separate fit, calibration and holdout rows for {target}")
        base_columns, extra_columns = _columns(target)
        box = _fit(fit, calibration, base_columns, target, threshold)
        opportunity = _fit(fit, calibration, base_columns + extra_columns, target, threshold)
        _, baseline = _score(box, holdout, target)
        _, challenger = _score(opportunity, holdout, target)
        observed = holdout[f"actual_{target}"].ge(threshold).to_numpy(dtype=int)
        deltas = (challenger - observed) ** 2 - (baseline - observed) ** 2
        models[target] = opportunity
        comparison[target] = {"threshold": threshold, "fit_rows": len(fit), "calibration_rows": len(calibration),
                              "holdout_rows": len(holdout), "holdout_dates": int(holdout.game_date.nunique()),
                              "box": probability_metrics(observed, baseline),
                              "opportunity": probability_metrics(observed, challenger),
                              "brier_change": float(deltas.mean()),
                              "paired_days_95": paired_day_bootstrap(holdout.game_date.to_numpy(), deltas)}
    return models, comparison


class OpportunityShadow:
    """Read a frozen shadow bundle without exposing it to production promotion."""

    def __init__(self, model_store):
        self.root = model_store.root / "research" / "opportunity"
        self.environment = model_store.environment
        self.pointer = self.root / "current.json"
        self._loaded = None

    def ready(self, cutoff):
        try:
            identity = json.loads(self.pointer.read_bytes())["version"]
        except FileNotFoundError:
            return None
        if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
            raise ValueError("Invalid opportunity shadow version")
        if self._loaded is None or self._loaded["version"] != identity:
            raw = (self.root / identity / "artifact.json").read_bytes()
            if sha256(raw).hexdigest() != identity:
                raise ValueError("Opportunity shadow artifact checksum does not match its version")
            artifact = json.loads(raw)
            if (artifact["algorithm"] != ALGORITHM or artifact["feature_schema"] != FEATURE_SCHEMA
                    or artifact["opportunity_recipe"] != OPPORTUNITY_RECIPE or artifact["environment"] != self.environment
                    or artifact["validation_status"] != "shadow" or set(artifact["models"]) != set(TARGETS)):
                raise ValueError("Incompatible opportunity shadow metadata")
            self._loaded = artifact | {"version": identity}
        return self._loaded if timestamp(self._loaded["registered_at"]) <= timestamp(cutoff) else None

    def project(self, artifact, view, game, players, frame, cutoff, *, limit=2):
        """Use only verified past appearances and actual receipt clocks for live scoring."""
        at, tipoff = timestamp(cutoff), timestamp(game["tipoff_at"])
        if at < timestamp(artifact["registered_at"]) or at >= tipoff:
            return ()
        data, _ = read_saved(view, cutoff=at)
        if data.empty:
            return ()
        queries = pd.DataFrame([{"player_id": row["player_id"], "team_id": row["team_id"],
                                 "game_date": tipoff.tz_convert("America/Chicago").date(), "cutoff_at": at}
                                for row in players]).set_index("player_id", drop=False)
        profile = opportunity_profiles(data, queries, strict=True)
        profile = profile.loc[_supported(profile)]
        if profile.empty:
            return ()
        features = frame.loc[profile.index].assign(game_date=queries.loc[profile.index, "game_date"]).join(profile)
        by_id = {player["player_id"]: player for player in players}
        result = []
        for target, threshold in TARGETS.items():
            eligible = [key for key in features.index if any(
                row.get("kind", "model") == "model" and row["target"] == target and row["threshold"] == threshold
                and row.get("operator", row.get("comparison", ">=")) == ">=" for row in by_id[key]["predictions"])]
            if not eligible:
                continue
            model = artifact["models"][target]
            expected_columns = sum(_columns(target), [])
            if model["columns"] != expected_columns:
                raise ValueError(f"Incompatible opportunity shadow inputs for {target}")
            matched = features.loc[eligible]
            raw, predicted = _score(model, matched, target)
            manifest = {key: artifact[key] for key in ("version", "algorithm", "feature_schema")} | {
                "task": "classification", "target": target, "threshold": threshold,
                "target_key": slot("classification", target, threshold),
            }
            result.append((manifest, matched.loc[:, model["columns"]], predicted, raw))
            if len(result) >= limit:
                break
        return result


def stage(root, *, source_root=None, opportunities=None, environment="production", now=utc_now):
    """Train locally once and publish a release timestamp without writing predictions."""
    from threadpoolctl import threadpool_limits
    from src.phase3.deployment import ModelStore
    from src.phase44.minutes import archival_features

    source_root = root if source_root is None else source_root
    registry = OpportunityShadow(ModelStore(root, environment=environment))
    with job_lock(registry.root):
        began = timestamp(now())
        if current := registry.ready(began):
            return current
        start = perf_counter()
        if opportunities is None:
            opportunities, _ = read_saved(ParquetStore(source_root).view(), cutoff=began)
        # Stage after verification and never treat the retrospective histories as live forecasts.
        if not opportunities.empty:
            visible = pd.to_datetime(opportunities["available_at"], format="mixed", utc=True, errors="coerce")
            opportunities = opportunities.loc[visible.le(began)]
        archive = archival_features(source_root, began)
        with threadpool_limits(limits=2):
            models, comparison = fit_challengers(archive, opportunities)
        document = {"algorithm": ALGORITHM, "feature_schema": FEATURE_SCHEMA, "environment": environment,
                    "validation_status": "shadow", "opportunity_recipe": OPPORTUNITY_RECIPE,
                    "registered_at": timestamp(now()).isoformat(), "models": models,
                    "fit_dates": [FIT_FROM, FIT_THROUGH], "calibration_dates": [CALIBRATE_FROM, CALIBRATE_THROUGH],
                    "historical_holdout_dates": [HOLDOUT_FROM, HOLDOUT_THROUGH], "comparison": comparison,
                    "elapsed_seconds": perf_counter() - start, "completed_cutoff": began.isoformat(),
                    "scope": "Retrospective game-date reconstruction from subsequently received files. "
                             "Live shadow captures require original local receipt and release timestamps before the cutoff."}
        blob = _json(document)
        identity = sha256(blob).hexdigest()
        atomic_bytes(registry.root / identity / "artifact.json", blob)
        atomic_bytes(registry.pointer, _json({"version": identity}))
        return document | {"version": identity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Destination for the immutable shadow artifact")
    parser.add_argument("--source-root", type=Path, help="Optional separate read-only data root")
    parser.add_argument("--opportunities", type=Path, help="Use a locally verified Phase 4.5 exposure export")
    parser.add_argument("--environment", choices=("production", "simulation"), default="production")
    args = parser.parse_args()
    exposures = pd.read_parquet(args.opportunities) if args.opportunities else None
    document = stage(args.root, source_root=args.source_root, opportunities=exposures, environment=args.environment)
    print(json.dumps({key: value for key, value in document.items() if key != "models"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
