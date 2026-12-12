"""Chronologically fitted, monotonic probability recalibration for shadow research."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

from src.phase1.storage import atomic_bytes
from src.phase3.training import probability_metrics


METHODS = ("platt", "isotonic", "beta", "temperature")
EPS = 1e-6


def _dates(values):
    return pd.DatetimeIndex(pd.to_datetime(values, format="mixed", utc=True, errors="raise")).normalize()


def _inputs(probability, outcome):
    p, y = np.asarray(probability, dtype=float), np.asarray(outcome, dtype=float)
    if p.ndim != 1 or p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Each calibration outcome requires a finite probability from zero through one")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Calibration outcomes must be binary")
    return p, y


def _matrix(method, p):
    p = np.clip(p, EPS, 1 - EPS)
    if method == "beta":
        return np.column_stack((np.ones(len(p)), np.log(p), -np.log1p(-p)))
    if method == "platt":
        return np.column_stack((np.ones(len(p)), logit(p)))
    return logit(p)[:, None]


@dataclass(frozen=True)
class ProbabilityCalibrator:
    method: str
    model_version: str
    trained_from: str
    trained_through: str
    rows: int
    parameters: tuple[float, ...] = ()
    knots: tuple[float, ...] = ()
    values: tuple[float, ...] = ()

    def apply(self, probability, *, model_version, observation_dates):
        """Apply only to matching model scores from strictly later game dates."""
        p = np.asarray(probability, dtype=float)
        if model_version != self.model_version:
            raise ValueError("Calibration artifact version does not match the forecast")
        days = _dates(observation_dates)
        if p.ndim != 1 or len(days) != len(p) or days.isna().any() or (days <= _dates([self.trained_through])[0]).any():
            raise ValueError("Calibration evaluation must use strictly later dates")
        _inputs(p, np.zeros(len(p)))
        if self.method == "isotonic":
            result = np.interp(p, self.knots, self.values)
        else:
            result = expit(_matrix(self.method, p) @ np.asarray(self.parameters))
        return np.clip(result, EPS, 1 - EPS)

    def save(self, path):
        atomic_bytes(Path(path), json.dumps(asdict(self), allow_nan=False, sort_keys=True).encode())

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{key: tuple(value) if key in {"parameters", "knots", "values"} else value
                      for key, value in payload.items()})


def fit_calibrator(method, probability, outcome, dates, *, model_version, min_rows=200, min_dates=10):
    """Fit on an explicit, earlier labeled calibration interval."""
    if method not in METHODS or not model_version:
        raise ValueError("Use a supported calibration method and a source model version")
    p, y = _inputs(probability, outcome)
    days = _dates(dates)
    if (len(days) != len(p) or days.isna().any() or len(p) < min_rows or days.nunique() < min_dates
            or min(np.count_nonzero(y), np.count_nonzero(1 - y)) < 10):
        raise ValueError("Insufficient calibration cases, game dates, or outcome classes")
    common = (method, model_version, days.min().date().isoformat(), days.max().date().isoformat(), len(p))
    if method == "isotonic":
        fit = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        return ProbabilityCalibrator(*common, knots=tuple(fit.X_thresholds_), values=tuple(fit.y_thresholds_))

    x = _matrix(method, p)
    identity = {"beta": [0., 1., 1.], "platt": [0., 1.], "temperature": [1.]}[method]

    def objective(weights):
        z = x @ weights
        delta = weights - identity
        loss = np.mean(np.logaddexp(0, z) - y * z) + .001 * (delta @ delta)
        gradient = x.T @ (expit(z) - y) / len(y) + .002 * delta
        return loss, gradient

    bounds = [(None, None), *[(.001, None)] * (len(identity) - 1)] if method != "temperature" else [(.001, None)]
    fit = minimize(objective, identity, jac=True, bounds=bounds, method="L-BFGS-B")
    if not fit.success:
        raise ValueError("Calibration fit did not converge")
    return ProbabilityCalibrator(*common, parameters=tuple(float(v) for v in fit.x))


def calibration_diagnostics(outcome, probability, bins=10):
    """Measure reliability with diagnostic slope/intercept and ten complete probability bins."""
    p, y = _inputs(probability, outcome)
    score = probability_metrics(y, p, bins=bins)
    bucket = np.minimum((p * bins).astype(int), bins - 1)
    groups = []
    for i in range(bins):
        use = bucket == i
        groups.append({"lower": i / bins, "upper": (i + 1) / bins, "n": int(use.sum()),
                       "forecast": float(p[use].mean()) if use.any() else None,
                       "observed": float(y[use].mean()) if use.any() else None})
    return score | {"probability_bands": groups}
