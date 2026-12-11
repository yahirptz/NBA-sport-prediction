"""Versioned local models, paired deployment gates, and recoverable production pointers."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
import logging
from math import isfinite
from pathlib import Path
import re
from shutil import rmtree
from tempfile import mkdtemp

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.phase1.pipeline import regular_history
from src.phase1.storage import atomic_bytes, job_lock, timestamp, utc_now
from src.phase2.ledger import _json

LOG = logging.getLogger(__name__)
HEX = re.compile(r"[0-9a-f]{64}")
STATISTIC = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
MODES = {"production", "simulation"}
TASKS = {"classification", "regression"}


class ModelError(ValueError):
    """The registered model or its evidence cannot safely be used."""


def _digest(blob):
    return sha256(blob).hexdigest()


def _document_digest(document):
    return _digest(_json(document, canonical=True).encode())


def _checked_version(version):
    if not isinstance(version, str) or not HEX.fullmatch(version):
        raise ModelError("Expected a registered model or evidence SHA-256 identifier")
    return version


def _read(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write(path, document):
    atomic_bytes(path, _json(document, canonical=True).encode())


def _day(value):
    if value is None:
        raise ModelError("A chronological evidence boundary is missing")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ModelError("A chronological evidence boundary is invalid")
    return stamp.date()


def _known_time(values):
    source = values.astype("string")
    explicit = source.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    return pd.to_datetime(source.where(explicit), utc=True, errors="coerce", format="mixed")


def market_key(manifest):
    """Derive a slot from its task and statistic and validate any explicit slot."""
    target, task = manifest.get("target"), manifest.get("task")
    if not isinstance(target, str) or not STATISTIC.fullmatch(target) or task not in TASKS:
        raise ModelError("Models need a supported task and a named target statistic")
    standard = f"{task}:{target}"
    if task == "classification":
        line = manifest.get("threshold")
        if isinstance(line, bool) or not isinstance(line, (int, float, np.number)) or not isfinite(line) or line < 0:
            raise ModelError("A classifier needs a finite, nonnegative threshold")
        standard += f":{line:g}"
    if manifest.get("target_key", standard) != standard:
        raise ModelError("The model slot does not match its task, statistic, and threshold")
    return standard


@dataclass(frozen=True)
class PromotionPolicy:
    min_rows: int = 300
    min_dates: int = 10
    min_brier_improvement: float = .002
    min_mae_improvement: float = .10
    min_coverage: float = .97
    max_log_loss_increase: float = .01
    max_ece_increase: float = .025
    max_auc_drop: float = .02
    max_rmse_increase: float = .15
    min_interval_coverage: float | None = None
    min_win_fraction: float = .5
    bootstrap_samples: int = 399
    confidence: float = .95
    require_shadow: bool = True
    min_shadow_rows: int = 150
    min_shadow_dates: int = 5
    max_fit_seconds: float | None = None
    supported_schemas: tuple[str, ...] = ()
    seed: int = 2026

    def __post_init__(self):
        sizes = (self.min_rows, self.min_dates, self.min_shadow_rows, self.min_shadow_dates, self.bootstrap_samples)
        nonnegative = (self.min_brier_improvement, self.min_mae_improvement, self.max_log_loss_increase,
                       self.max_ece_increase, self.max_auc_drop, self.max_rmse_increase)
        if (any(value < 1 for value in sizes) or self.bootstrap_samples < 99 or not 0 < self.confidence < 1
                or not 0 < self.min_coverage <= 1 or not 0 <= self.min_win_fraction <= 1
                or any(not isfinite(value) or value < 0 for value in nonnegative)
                or self.max_fit_seconds is not None and not (isfinite(self.max_fit_seconds) and self.max_fit_seconds > 0)
                or self.min_interval_coverage is not None and not 0 < self.min_interval_coverage <= 1):
            raise ValueError("Invalid model promotion policy")


@dataclass(frozen=True)
class DriftPolicy:
    min_rows: int = 150
    min_dates: int = 5
    brier_increase: float = .025
    mae_increase: float = .75
    bias_change: float = .75
    coverage_drop: float = .05
    missing_rate_increase: float = .10
    distribution_shift: float = .50
    bad_windows: int = 2

    def __post_init__(self):
        if (min(self.min_rows, self.min_dates) < 1 or self.bad_windows < 2
                or any(not isfinite(value) or value < 0 for value in
                       (self.brier_increase, self.mae_increase, self.bias_change, self.coverage_drop,
                        self.missing_rate_increase, self.distribution_shift))):
            raise ValueError("Invalid drift policy")


def _verify_metadata(bundle, manifest):
    schema, columns = manifest.get("feature_schema"), manifest.get("feature_columns")
    if (not isinstance(schema, str) or not schema or not isinstance(columns, (list, tuple)) or not columns
            or not all(isinstance(name, str) and name for name in columns) or len(set(columns)) != len(columns)):
        raise ModelError("The model manifest must supply a unique, ordered feature schema")
    if "estimator" not in bundle:
        raise ModelError("The artifact is missing a fitted estimator")
    for key in ("target", "task", "feature_schema", "threshold"):
        if bundle.get(key) != manifest.get(key):
            raise ModelError(f"The artifact does not match its manifest for {key}")
    if tuple(bundle.get("feature_columns", ())) != tuple(columns):
        raise ModelError("The artifact and manifest specify different feature columns or ordering")
    estimator = bundle["estimator"]
    model_columns = list(columns)
    minutes = bundle.get("minutes_estimator")
    if minutes is not None:
        inputs = list(bundle.get("minutes_columns", ()))
        learned_minutes = getattr(minutes, "feature_names_in_", inputs)
        if (manifest["target"] == "minutes" or not inputs or len(set(inputs)) != len(inputs)
                or not set(inputs) <= set(columns) or list(learned_minutes) != inputs):
            raise ModelError("The embedded projected-minutes model has an incompatible schema")
        model_columns.append("projected_minutes")
    learned = getattr(estimator, "feature_names_in_", None)
    if learned is not None and list(learned) != model_columns:
        raise ModelError("The fitted estimator expects a different input order")
    if bundle["task"] == "classification" and list(getattr(estimator, "classes_", ())) != [0, 1]:
        raise ModelError("The estimator must map the positive class to probability column two")


def _verification_frame(sample, columns):
    if not isinstance(sample, pd.DataFrame) or sample.empty or list(sample.columns) != list(columns):
        raise ModelError("Model health checks require a nonempty sample in exactly the recorded column order")
    return sample


def _predict(bundle, frame):
    from src.phase3.training import predict_bundle

    try:
        with threadpool_limits(limits=1):
            values = np.asarray(predict_bundle(bundle, frame), dtype=float)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
        raise ModelError("The candidate could not score its schema verification sample") from error
    task = bundle["task"]
    if (values.shape != (len(frame),) or not np.isfinite(values).all() or np.any(values < 0)
            or task == "classification" and np.any(values > 1)):
        raise ModelError("The candidate produced an invalid probability or expected outcome")
    return values


def _metrics(task, actual, estimate):
    error = estimate - actual
    if task == "regression":
        return {
            "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "bias": float(error.mean()),
        }
    bounded = np.clip(estimate, 1e-15, 1 - 1e-15)
    bucket = np.minimum((10 * estimate).astype(int), 9)
    counts = np.bincount(bucket, minlength=10)
    differences = np.bincount(bucket, weights=error, minlength=10)
    classified = estimate >= .5
    tp = np.logical_and(classified, actual == 1).sum()
    positive = int(classified.sum() + actual.sum())
    return {
        "brier": float(np.square(error).mean()),
        "log_loss": float(-(actual * np.log(bounded) + (1 - actual) * np.log1p(-bounded)).mean()),
        "ece": float(np.abs(differences[counts > 0]).sum() / len(actual)),
        "accuracy": float((classified == actual).mean()), "bias": float(error.mean()),
        "f1": float(2 * tp / positive) if positive else None,
        "roc_auc": float(roc_auc_score(actual, estimate)) if actual.min() != actual.max() else None,
    }


def _interval_metrics(frame, actual, lower="lower", upper="upper"):
    """Measure interval coverage only where a forecast exposes both valid bounds."""
    if lower not in frame or upper not in frame:
        return {}
    bounds = frame[[lower, upper]].apply(pd.to_numeric, errors="coerce")
    low, high = bounds.to_numpy(dtype=float).T
    valid = np.isfinite(low) & np.isfinite(high) & (low >= 0) & (high >= low)
    return {
        "interval_rows": int(valid.sum()),
        "interval_coverage": float(((low[valid] <= actual[valid]) & (actual[valid] <= high[valid])).mean())
        if valid.any() else None,
        "mean_interval_width": float((high[valid] - low[valid]).mean()) if valid.any() else None,
    }


def paired_day_bootstrap(dates, improvements, *, samples=399, confidence=.95, seed=2026):
    """Resample entire game days, preserving paired game and player labels within each day."""
    daily = pd.DataFrame({"day": dates, "improvement": improvements}).groupby("day", sort=True).improvement
    sums, counts = daily.sum().to_numpy(), daily.count().to_numpy()
    if len(sums) < 2:
        return {"lower": None, "upper": None, "win_fraction": None}
    generator = np.random.default_rng(seed)
    boot = np.empty(samples)
    for start in range(0, samples, 128):
        n = min(128, samples - start)
        selected = generator.integers(0, len(sums), (n, len(sums)))
        boot[start:start + n] = sums[selected].sum(axis=1) / counts[selected].sum(axis=1)
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(boot, (tail, 1 - tail))
    return {"lower": float(lower), "upper": float(upper), "win_fraction": float((sums > 0).mean())}


def _paired_evidence(raw, task, after, before, *, policy, min_rows, min_dates, shadow=False, starts=None):
    required = {"date", "actual", "candidate", "champion"}
    report = {"n": 0, "dates": 0, "coverage": 0., "candidate": None, "champion": None}
    if raw is None or len(raw) == 0:
        return report, ["No paired shadow outcomes yet" if shadow else "No paired chronological validation outcomes"]
    frame = pd.DataFrame(raw)
    if not required.issubset(frame):
        return report, ["Evidence does not contain aligned dates, labels and both forecasts"]
    if {"game_id", "player_id"} <= set(frame.columns) and frame.duplicated(["game_id", "player_id"]).any():
        return report, ["Paired evidence contains duplicate player-games"]
    dates = pd.to_datetime(frame.date, errors="coerce", format="mixed", utc=True).dt.date
    if dates.isna().any() or min(dates) <= after or max(dates) > before or (starts and min(dates) < starts):
        return report, ["Evidence contains dates inside training or outside the approved observation window"]
    numeric = frame[["actual", "candidate", "champion"]].apply(pd.to_numeric, errors="coerce")
    if ((numeric.isna() & frame[["actual", "candidate", "champion"]].notna()).any().any()
            or np.isinf(numeric.to_numpy(dtype=float)).any()):
        return report, ["Evidence contains invalid forecasts or outcomes"]
    if (numeric.lt(0).any().any() or task == "classification" and (
            numeric.gt(1).any().any() or (~numeric.actual.isin([0, 1]) & numeric.actual.notna()).any())):
        return report, ["Evidence contains invalid probabilities or observed outcomes"]
    labeled = numeric.actual.notna()
    valid = numeric.notna().all(axis=1)
    n, labels = int(valid.sum()), int(labeled.sum())
    coverage = n / labels if labels else 0.
    sample_dates = dates[valid].to_numpy()
    count_dates = len(set(sample_dates))
    report.update(n=n, dates=count_dates, coverage=coverage, labeled_rows=labels,
                  candidate_coverage=float(numeric.loc[labeled, "candidate"].notna().mean()) if labels else 0.,
                  champion_coverage=float(numeric.loc[labeled, "champion"].notna().mean()) if labels else 0.,
                  first_date=str(min(dates)), last_date=str(max(dates)))
    reasons = []
    if n < min_rows or count_dates < min_dates:
        reasons.append(f"Insufficient paired evidence ({n} rows across {count_dates} game days)")
    if coverage < policy.min_coverage:
        reasons.append("Paired coverage is below the configured minimum")
    if not n:
        return report, reasons
    actual, candidate, champion = numeric.loc[valid].to_numpy(dtype=float).T
    if task == "classification" and actual.min() == actual.max():
        reasons.append("Paired probability evaluation requires both observed classes")
    candidate_metrics, champion_metrics = _metrics(task, actual, candidate), _metrics(task, actual, champion)
    if task == "regression":
        candidate_metrics.update(_interval_metrics(frame.loc[valid], actual, "candidate_lower", "candidate_upper"))
        champion_metrics.update(_interval_metrics(frame.loc[valid], actual, "champion_lower", "champion_upper"))
        if policy.min_interval_coverage is not None:
            interval_coverage = candidate_metrics.get("interval_coverage")
            if interval_coverage is None or candidate_metrics["interval_rows"] < min_rows:
                reasons.append("Insufficient valid prediction intervals")
            elif interval_coverage < policy.min_interval_coverage:
                reasons.append("Prediction interval coverage is below policy")
    report.update(candidate=candidate_metrics, champion=champion_metrics)
    if task == "classification":
        errors = np.square(champion - actual) - np.square(candidate - actual)
        minimum = policy.min_brier_improvement
        secondary = [
            (candidate_metrics["log_loss"] - champion_metrics["log_loss"], policy.max_log_loss_increase, "Log loss"),
            (candidate_metrics["ece"] - champion_metrics["ece"], policy.max_ece_increase, "Calibration error"),
        ]
        if candidate_metrics["roc_auc"] is not None:
            secondary.append((champion_metrics["roc_auc"] - candidate_metrics["roc_auc"], policy.max_auc_drop, "ROC AUC"))
    else:
        errors = np.abs(champion - actual) - np.abs(candidate - actual)
        minimum = policy.min_mae_improvement
        secondary = [(candidate_metrics["rmse"] - champion_metrics["rmse"], policy.max_rmse_increase, "RMSE")]
    interval = paired_day_bootstrap(sample_dates, errors, samples=policy.bootstrap_samples,
                                    confidence=policy.confidence, seed=policy.seed)
    improvement = float(errors.mean())
    report.update(primary="brier" if task == "classification" else "mae", improvement=improvement, interval=interval)
    if improvement < minimum or improvement <= 0:
        reasons.append(f"Primary improvement does not meet the minimum of {minimum:g}")
    if interval["lower"] is None or interval["lower"] <= 0:
        reasons.append("The paired game-day interval does not establish a positive improvement")
    if interval["win_fraction"] is None or interval["win_fraction"] < policy.min_win_fraction:
        reasons.append("Improvement is too concentrated across game days")
    reasons.extend(f"{label} degraded beyond policy" for delta, limit, label in secondary if delta > limit)
    return report, reasons


def _training_end(manifest):
    base = manifest.get("fitted_through") or manifest.get("trained_through") or manifest.get("training_end")
    end = _day(base)
    # Calibrators contribute fitted parameters. Their fitted observations cannot enter the gate.
    calibration_end = manifest.get("calibrated_through") or manifest.get("calibration_end")
    if calibration_end:
        end = max(end, _day(calibration_end))
    return end


def _regular_pairs(rows):
    if rows is None:
        return None
    frame = pd.DataFrame(rows)
    return regular_history(frame) if "game_id" in frame else frame


def _check_shadow(frame, manifest, champion_version, now, environment):
    required = {"created_at", "tipoff_at", "evaluated_at", "environment", "candidate_version"}
    if frame is None or len(frame) == 0:
        return None
    values = pd.DataFrame(frame)
    if not required.issubset(values):
        return "Shadow evidence lacks prospective creation, tipoff, evaluation, or environment data"
    created, tipoff, evaluated = (_known_time(values[key]) for key in ("created_at", "tipoff_at", "evaluated_at"))
    cutoff = timestamp(manifest["registered_at"])
    valid = created.ge(cutoff) & created.lt(tipoff) & evaluated.gt(tipoff) & evaluated.le(now)
    if "champion_created_at" in values:
        valid &= _known_time(values.champion_created_at).eq(created)
    if not values.candidate_version.eq(manifest["version"]).all():
        return "Shadow predictions are from a different candidate version"
    if champion_version is not None and ("champion_version" not in values or
                                        not values.champion_version.eq(champion_version).all()):
        return "Shadow outcomes do not use the same champion version"
    if not valid.all() or not values.environment.eq(environment).all():
        return "Shadow evidence does not establish eligible prospective forecasts"
    return None


class ModelStore:
    """Publish new artifacts separately from immutable academic and Phase 2 records."""

    def __init__(self, root, *, now=utc_now, environment="production"):
        if environment not in MODES:
            raise ValueError("Unknown model registry environment")
        self.root = Path(root) / ("phase3" if environment == "production" else "phase3-simulation")
        self.environment = environment
        self.now = now
        self.state_path = self.root / "deployments.json"
        self._loaded = {}

    def _model_path(self, version):
        return self.root / "models" / _checked_version(version)

    def _state(self):
        try:
            state = _read(self.state_path)
        except FileNotFoundError:
            return {"champions": {}, "fallbacks": {}, "events": []}
        if state.get("environment") != self.environment:
            raise ModelError("The model pointer belongs to another environment")
        return state

    def register(self, bundle, manifest, sample):
        """Publish a content-addressed model, provenance, and deterministic smoke-test data."""
        metadata = dict(manifest)
        metadata["target_key"] = market_key(metadata)
        now = timestamp(self.now())
        if _training_end(metadata) > now.date():
            raise ModelError("Model fitting cannot use future observations")
        _verify_metadata(bundle, metadata)
        frame = _verification_frame(sample, metadata["feature_columns"]).head(8)
        _predict(bundle, frame)
        artifact = BytesIO()
        joblib.dump(bundle, artifact, compress=3)
        data = artifact.getvalue()
        version = _digest(data)
        path = self._model_path(version)
        with job_lock(self.root):
            if path.exists():
                original = self.manifest(version)
                self.load(version)
                if original["target_key"] != metadata["target_key"] or _training_end(original) != _training_end(metadata):
                    raise ModelError("An identical model was previously registered with incompatible provenance")
                return original
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(mkdtemp(prefix=".pending-", dir=path.parent))
            try:
                sample_bytes = frame.to_parquet(index=False)
                if sample_bytes is None:
                    raise ModelError("Unable to preserve the smoke-test frame")
                metadata.update(model_version=version, version=version, environment=self.environment,
                                registered_at=now.isoformat(), sample_digest=_digest(sample_bytes),
                                artifact="model.joblib", model_id=version)
                atomic_bytes(temporary / "model.joblib", data)
                atomic_bytes(temporary / "sample.parquet", sample_bytes)
                _write(temporary / "manifest.json", metadata)
                temporary.rename(path)
            finally:
                if temporary.exists():
                    rmtree(temporary)
        return self.manifest(version)

    def manifest(self, version):
        try:
            manifest = _read(self._model_path(version) / "manifest.json")
        except (UnicodeError, json.JSONDecodeError) as error:
            raise ModelError("The registered artifact manifest is unreadable") from error
        if (not isinstance(manifest, dict) or manifest.get("version") != version or manifest.get("environment") != self.environment
                or market_key(manifest) != manifest.get("target_key")):
            raise ModelError("The registered artifact manifest is incompatible")
        return manifest

    def load(self, version, sample=None):
        """Load only a locally registered artifact with verified bytes and unchanged schema."""
        manifest = self.manifest(version)
        path = self._model_path(version)
        files = [path / name for name in ("model.joblib", "sample.parquet", "manifest.json")]
        stats = (item.stat() for item in files)
        signature = tuple((item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns) for item in stats)
        cached = self._loaded.get(version)
        if cached and cached[0] == signature:
            bundle = cached[1]
        else:
            artifact = files[0].read_bytes()
            frame_bytes = files[1].read_bytes()
            if _digest(artifact) != version or _digest(frame_bytes) != manifest.get("sample_digest"):
                raise ModelError("The registered model or smoke-test frame failed its integrity check")
            try:
                bundle = joblib.load(BytesIO(artifact))
                frame = pd.read_parquet(BytesIO(frame_bytes))
            except (AttributeError, ImportError, OSError, TypeError, ValueError, EOFError) as error:
                raise ModelError("The local candidate artifact is unreadable in this environment") from error
            _verify_metadata(bundle, manifest)
            _predict(bundle, _verification_frame(frame, manifest["feature_columns"]))
            if len(self._loaded) >= 25:
                self._loaded.clear()
            self._loaded[version] = signature, bundle
        if sample is not None:
            _predict(bundle, _verification_frame(sample, manifest["feature_columns"]))
        return bundle

    def champions(self, as_of=None):
        state = self._state()
        if as_of is None:
            return dict(state["champions"])
        cutoff = timestamp(as_of)
        known = {}
        for event in state["events"]:
            if timestamp(event["recorded_at"]) <= cutoff:
                target, version = event["target_key"], event["version"]
                if version is None:
                    known.pop(target, None)
                else:
                    known[target] = version
        return known

    def champion(self, target_key, *, as_of=None):
        version = self.champions(as_of).get(target_key)
        return self.manifest(version) if version else None

    def challengers(self, target_key=None):
        current = set(self.champions().values())
        candidates = []
        for path in sorted((self.root / "models").glob("*/manifest.json")):
            if path.parent.name not in current and HEX.fullmatch(path.parent.name):
                try:
                    manifest = self.manifest(path.parent.name)
                except (ModelError, OSError) as error:
                    LOG.warning("Ignoring invalid challenger manifest %s: %s", path.parent.name, error)
                    continue
                if target_key is None or manifest["target_key"] == target_key:
                    candidates.append(manifest)
        return sorted(candidates, key=lambda row: (row["registered_at"], row["version"]), reverse=True)

    def history(self, target_key=None):
        return [row for row in self._state()["events"] if target_key is None or row["target_key"] == target_key]

    def decisions(self, target_key=None):
        rows = [_read(path) for path in (self.root / "decisions").glob("*.json")]
        return sorted((row for row in rows if target_key is None or row["target_key"] == target_key),
                      key=lambda row: (row["recorded_at"], row["decision_id"]), reverse=True)

    @staticmethod
    def _epoch(state, target_key):
        return next((e["event_id"] for e in reversed(state["events"]) if e["target_key"] == target_key), None)

    def evaluate_candidate(self, version, paired_frame, policy=None, shadow_frame=None, *, champion_version=None):
        """Persist a version-specific decision based on aligned historical and prospective evidence."""
        policy = PromotionPolicy() if policy is None else policy
        if isinstance(policy, dict):
            policy = PromotionPolicy(**policy)
        manifest = self.manifest(version)
        task, target_key = manifest["task"], manifest["target_key"]
        state = self._state()
        active = state["champions"].get(target_key)
        compared = champion_version if champion_version is not None else active
        now = timestamp(self.now())
        end = min(_day(manifest["validation_end"]), now.date()) if manifest.get("validation_end") else now.date()
        start = _day(manifest["validation_start"]) if manifest.get("validation_start") else None
        historical, reasons = _paired_evidence(_regular_pairs(paired_frame), task, _training_end(manifest), end, policy=policy,
                                               min_rows=policy.min_rows, min_dates=policy.min_dates, starts=start)
        if active is not None and compared != active:
            reasons.append("The comparison does not use the currently deployed champion")
        if active == version:
            reasons.append("The candidate is already the deployed champion")
        if active is not None and _training_end(manifest) < _training_end(self.manifest(active)):
            reasons.append("The candidate predates the active champion's fitted data")
        if policy.supported_schemas and manifest["feature_schema"] not in policy.supported_schemas:
            reasons.append("The production runtime does not support this feature schema")
        seconds = manifest.get("training_seconds", manifest.get("duration_seconds"))
        if policy.max_fit_seconds is not None and (seconds is None or seconds > policy.max_fit_seconds):
            reasons.append("Resource budget evidence is absent or the fitting budget was exceeded")
        try:
            self.load(version)
        except (ModelError, OSError) as error:
            reasons.append(f"Candidate failed artifact validation: {error}")
        shadow_frame = _regular_pairs(shadow_frame)
        shadow_error = _check_shadow(shadow_frame, manifest, compared, now, self.environment)
        if shadow_error:
            shadow, shadow_reasons = {"n": 0, "dates": 0, "coverage": 0.}, [shadow_error]
        else:
            shadow, shadow_reasons = _paired_evidence(shadow_frame, task, _training_end(manifest), now.date(), policy=policy,
                                                       min_rows=policy.min_shadow_rows, min_dates=policy.min_shadow_dates,
                                                       shadow=True)
        relevant = reasons + (shadow_reasons if policy.require_shadow else [])
        record = dict(version=version, target_key=target_key, champion_version=compared, active_version=active,
                      deployment_epoch=self._epoch(state, target_key), environment=self.environment, historical=historical,
                      historical_reasons=reasons, historical_qualified=not reasons, shadow=shadow,
                      shadow_reasons=shadow_reasons, shadow_required=policy.require_shadow,
                      qualified=not relevant, reasons=relevant, policy=asdict(policy))
        decision_id = _document_digest(record)
        location = self.root / "decisions" / f"{decision_id}.json"
        with job_lock(self.root):
            if not location.is_file():
                _write(location, record | {"decision_id": decision_id, "recorded_at": now.isoformat()})
            return _read(location)

    def _publish_event(self, state, target_key, *, reason, previous, active, action, evidence=None):
        event = dict(target_key=target_key, previous_version=previous, version=active, action=action,
                     reason=reason, evidence=evidence, recorded_at=timestamp(self.now()).isoformat(),
                     environment=self.environment, sequence=len(state["events"]) + 1)
        event["event_id"] = _document_digest(event)
        state.setdefault("environment", self.environment)
        state["events"].append(event)
        _write(self.state_path, state)
        return event

    def promote(self, version, decision, sample=None):
        """Replace one production slot only after revalidating an eligible stored comparison."""
        decision_id = _checked_version(decision if isinstance(decision, str) else decision["decision_id"])
        with job_lock(self.root):
            record = _read(self.root / "decisions" / f"{decision_id}.json")
            proof = {k: v for k, v in record.items() if k not in {"recorded_at", "decision_id"}}
            if (_document_digest(proof) != decision_id or not record["qualified"] or record["version"] != version
                    or record["environment"] != self.environment):
                raise ModelError("Promotion requires an eligible, immutable decision for this version")
            manifest = self.manifest(version)
            target_key = record["target_key"]
            if target_key != manifest["target_key"]:
                raise ModelError("The version belongs to a different production slot")
            state = self._state()
            previous = state["champions"].get(target_key)
            if (record["deployment_epoch"] != self._epoch(state, target_key)
                    or record["active_version"] != previous):
                raise ModelError("The champion changed after this evidence was evaluated")
            self.load(version, sample=sample)
            state["champions"][target_key] = version
            state["fallbacks"].setdefault(target_key, []).insert(0, previous)
            return self._publish_event(state, target_key, reason="Validated improvement", previous=previous,
                                       active=version, action="promotion", evidence={"decision_id": decision_id})

    def rollback(self, target_key, reason, evidence=None, *, expected_version=None):
        """Restore the first healthy predecessor or return the slot to its archived fallback."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A model rollback requires an audit reason")
        with job_lock(self.root):
            state = self._state()
            failed = state["champions"].get(target_key)
            if not failed or expected_version is not None and expected_version != failed:
                return None
            previous = None
            failures = []
            fallbacks = state["fallbacks"].setdefault(target_key, [])
            while fallbacks:
                candidate = fallbacks.pop(0)
                if candidate is None:
                    break
                try:
                    restored = self.manifest(candidate)
                    if restored["target_key"] != target_key:
                        raise ModelError("The predecessor belongs to a different production slot")
                    self.load(candidate)
                except (ModelError, OSError) as error:
                    failures.append({"version": candidate, "failure": str(error)})
                    continue
                previous = candidate
                break
            if previous is None:
                del state["champions"][target_key]
            else:
                state["champions"][target_key] = previous
            audit = {"details": evidence, "unavailable_predecessors": failures}
            return self._publish_event(state, target_key, reason=reason, previous=failed, active=previous,
                                       action="rollback", evidence=audit)

    def health_check(self, target_key, sample=None):
        """Exercise the active artifact. On a permanent failure, restore a healthy predecessor."""
        version = self.champions().get(target_key)
        if not version:
            return {"target_key": target_key, "status": "reference", "version": None}
        try:
            self.load(version, sample=sample)
        except (ModelError, OSError) as error:
            rollback = self.rollback(target_key, "Production model health check failed",
                                     {"error": str(error)}, expected_version=version)
            return {"target_key": target_key, "status": "rolled_back" if rollback else "champion_changed",
                    "version": self.champions().get(target_key), "rollback": rollback}
        return {"target_key": target_key, "status": "healthy", "version": version}

    def monitor_drift(self, target_key, reference, recent, *, policy=None, features=(), auto_rollback=True):
        """Persist drift observations and restore only after multiple distinct degraded windows."""
        policy = DriftPolicy() if policy is None else policy
        if isinstance(policy, dict):
            policy = DriftPolicy(**policy)
        version = self.champions().get(target_key)
        if not version:
            return {"status": "reference", "version": None, "rollback": None}
        report = drift_report(self.manifest(version)["task"], reference, recent, policy=policy, features=features)
        evidence = report | {"target_key": target_key, "version": version, "environment": self.environment}
        location = self.root / "drift" / f"{_document_digest(evidence)}.json"
        with job_lock(self.root):
            if not location.exists():
                _write(location, evidence | {"recorded_at": timestamp(self.now()).isoformat()})
        rollback = None
        if auto_rollback and report["substantial_degradation"]:
            records = [_read(path) for path in location.parent.glob("*.json")]
            records = sorted((row for row in records if row["version"] == version and row["target_key"] == target_key
                              and row.get("recent_end") and row["recent_end"] <= report["recent_end"]),
                             key=lambda row: (row["recent_end"], row["recorded_at"]), reverse=True)
            history = []
            last_start = None
            for row in records:
                if last_start is not None and row["recent_end"] >= last_start:
                    continue
                if not row["substantial_degradation"]:
                    break
                history.append(row)
                last_start = row["recent_start"]
                if len(history) >= policy.bad_windows:
                    rollback = self.rollback(target_key, "Sustained prospective score degradation",
                                             {"windows": history}, expected_version=version)
                    break
        return evidence | {"rollback": rollback}


def _drift_window(records, task, features):
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame, pd.Series(dtype=object), {"n": 0, "dates": 0, "coverage": None, "missing_feature_rate": None}
    if not {"date", "prediction", "actual"} <= set(frame):
        raise ValueError("Drift records require date, prediction, and observed outcome")
    days = pd.to_datetime(frame.date, utc=True, format="mixed", errors="coerce").dt.date
    if days.isna().any():
        raise ValueError("Drift dates must be valid")
    outcomes = frame[["prediction", "actual"]].apply(pd.to_numeric, errors="coerce").astype(float)
    if (np.isinf(outcomes.to_numpy()).any() or outcomes.lt(0).any().any()
            or task == "classification" and (outcomes.gt(1).any().any() or
            (~outcomes.actual.isin([0, 1]) & outcomes.actual.notna()).any())):
        raise ValueError("Invalid outcome or prediction in drift observations")
    defined = outcomes.notna().all(axis=1)
    n, labeled = int(defined.sum()), int(outcomes.actual.notna().sum())
    distinct = int(days[defined].nunique())
    summary = {"n": n, "dates": distinct, "coverage": n / labeled if labeled else None,
               "missing_feature_rate": float(frame.reindex(columns=features).isna().to_numpy().mean()) if features else None}
    if n:
        actual = outcomes.loc[defined, "actual"].to_numpy()
        summary.update(_metrics(task, actual, outcomes.loc[defined, "prediction"].to_numpy()))
        if task == "regression":
            summary.update(_interval_metrics(frame.loc[defined], actual))
    return frame, days, summary


def drift_report(task, reference, recent, *, policy=None, features=()):
    """Measure disjoint historical and recent windows while marking signals as possible drift."""
    if task not in TASKS:
        raise ValueError("Unknown drift task")
    policy = DriftPolicy() if policy is None else policy
    features = tuple(features)
    older, early_dates, baseline = _drift_window(reference, task, features)
    current, late_dates, performance = _drift_window(recent, task, features)
    partitioned = not early_dates.empty and not late_dates.empty and early_dates.max() < late_dates.min()
    sufficient = partitioned and min(baseline["n"], performance["n"]) >= policy.min_rows and min(
        baseline["dates"], performance["dates"]) >= policy.min_dates
    signals = []
    feature_shifts = {}
    weakened = False
    primary = "brier" if task == "classification" else "mae"
    if sufficient:
        limit = policy.brier_increase if task == "classification" else policy.mae_increase
        weakened = performance[primary] - baseline[primary] > limit
        if weakened:
            signals.append(f"Possible {primary} degradation")
        if abs(performance["bias"] - baseline["bias"]) > policy.bias_change:
            signals.append("Prediction bias changed")
        if baseline["coverage"] - performance["coverage"] > policy.coverage_drop:
            signals.append("Prediction coverage declined")
        missing_rate = performance["missing_feature_rate"]
        if missing_rate is not None and missing_rate - baseline["missing_feature_rate"] > policy.missing_rate_increase:
            signals.append("Missing feature rates increased")
        for name in (*features, "actual"):
            a = pd.to_numeric(older.get(name, pd.Series(dtype=float)), errors="coerce").dropna()
            b = pd.to_numeric(current.get(name, pd.Series(dtype=float)), errors="coerce").dropna()
            if len(a) >= policy.min_rows and len(b) >= policy.min_rows and np.isfinite(a).all() and np.isfinite(b).all():
                deviation = a.std(ddof=0)
                shift = abs(a.mean() - b.mean()) / deviation if deviation > 0 else None
                feature_shifts[name] = float(shift) if shift is not None else None
                if shift is not None and shift > policy.distribution_shift:
                    signals.append(f"Possible distribution shift in {name}")
    return {"status": "possible_drift" if signals else "stable" if sufficient else "insufficient_evidence",
            "reference": baseline, "recent": performance, "signals": signals, "feature_shifts": feature_shifts,
            "recent_start": None if late_dates.empty else str(late_dates.min()),
            "recent_end": None if late_dates.empty else str(late_dates.max()),
            "substantial_degradation": weakened}
