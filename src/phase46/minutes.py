"""Test whether better playing-time estimates improve held-out statistical predictions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.phase1.storage import atomic_bytes, utc_now
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import TrainingConfig, probability_metrics, regression_metrics
from src.phase44.components import ComponentModel, LINES, _labels
from src.phase44.minutes import (MinutesDistribution, _evaluate_projection, _fit_point, _point, _quantile_projection,
                                archival_features, prospective_minutes)


FIT = ("2024-10-22", "2026-02-28")
DISPERSION = ("2026-03-01", "2026-03-15")
CALIBRATION = ("2026-03-16", "2026-04-12")
HOLDOUT = ("2026-10-20", "2026-11-29")
MINUTES_MODELS = ("weighted_recent_mean", "gradient_quantiles", "ridge_tree_ensemble",
                  "recency_weighted_role_ridge", "role_ridge")
JOINTS = {"points20_rebounds5": (("pts", 20), ("reb", 5)),
          "rebounds5_assists3": (("reb", 5), ("ast", 3)),
          "points15_threes2": (("pts", 15), ("fg3m", 2))}


def _between(frame, window):
    return frame.loc[frame.game_date.between(*window)].copy()


def _trial(frame, method, fit, calibration, config):
    if method == "gradient_quantiles":
        return _quantile_projection(fit, frame, config)
    model, fallback = _fit_point(method, fit, config)
    center = _point(model, fallback, method, calibration)
    distribution = MinutesDistribution.fit(calibration, center)
    return distribution.predict(frame, _point(model, fallback, method, frame))


def _binary(estimate, actual, date, baseline=None):
    probability = probability_metrics(actual, estimate)
    if baseline is not None:
        delta = (estimate - actual)**2 - (baseline - actual)**2
        probability |= {"paired_brier_delta": float(delta.mean()),
                        "paired_game_day_95": paired_day_bootstrap(date, delta)}
    return probability


def _ablation(model, holdout, forecasts, samples):
    result = {}
    reference_probabilities = defaultdict(dict)
    for name, minute in forecasts.items():
        outcomes = model.sample(holdout.assign(**minute), samples=samples)
        stats, joint = {}, {}
        for stat, draw in outcomes.items():
            label = f"actual_{stat}"
            if label not in holdout or stat == "minutes":
                continue
            actual = holdout[label].to_numpy(dtype=float)
            valid = np.isfinite(actual)
            lower, upper = np.quantile(draw, [.1, .9], axis=1)
            point = regression_metrics(actual[valid], draw.mean(axis=1)[valid], lower=lower[valid], upper=upper[valid])
            levels = {}
            for line in LINES[stat]:
                y = (actual[valid] >= line).astype(int)
                probability = (draw[valid] >= line).mean(axis=1)
                if name == MINUTES_MODELS[0]:
                    reference_probabilities[stat][line] = probability
                levels[line] = _binary(probability, y, holdout.game_date[valid],
                                        None if name == MINUTES_MODELS[0] else reference_probabilities[stat][line])
            stats[stat] = {"projection": point, "thresholds": levels}
        for key, conditions in JOINTS.items():
            actual = holdout[[f"actual_{stat}" for stat, _ in conditions]].to_numpy(dtype=float)
            valid = np.isfinite(actual).all(axis=1)
            y = (actual[valid] >= np.asarray([line for _, line in conditions])).all(axis=1).astype(int)
            p = np.logical_and.reduce([(outcomes[stat][valid] >= line) for stat, line in conditions]).mean(axis=1)
            if name == MINUTES_MODELS[0]:
                reference_probabilities["joint"][key] = p
            joint[key] = _binary(p, y, holdout.game_date[valid],
                                 None if name == MINUTES_MODELS[0] else reference_probabilities["joint"][key])
        result[name] = {"statistics": stats, "same_player_joint": joint}
    return result


def benchmark(root, *, cutoff=None, samples=300):
    """Vary the minute inputs while preserving the count models, distributions and dates."""
    started = perf_counter()
    cutoff = cutoff or utc_now()
    archive = _labels(archival_features(root, cutoff))
    fit, dispersion, calibration, holdout = (_between(archive, window) for window in (FIT, DISPERSION, CALIBRATION, HOLDOUT))
    config = TrainingConfig(threads=2)
    with threadpool_limits(limits=2):
        _, fallback = _fit_point("weighted_recent_mean", fit, config)
        history_center = fit.ewm_minutes_10.fillna(fit.mean_minutes_10).fillna(fit.prev_season_minutes)
        # During count-model fitting the minute input is the observed-as-of rolling
        # baseline. Every row's rate feature comes from previous appearances.
        fit_input = fit.assign(minutes_mean=history_center)
        model = ComponentModel.fit(fit_input, dispersion.assign(
            minutes_mean=_point(None, fallback, "weighted_recent_mean", dispersion)))
        forecasts = {name: _trial(holdout, name, fit.loc[fit.game_date.ge("2025-11-01")]
                                  if name == "recency_weighted_role_ridge" else fit, calibration, config)
                     for name in MINUTES_MODELS}
        ablation = _ablation(model, holdout, {name: forecasts[name] for name in MINUTES_MODELS[:3]}, samples)
    base = forecasts[MINUTES_MODELS[0]].minutes_mean
    y = holdout.actual_minutes
    minutes = {name: _evaluate_projection(holdout, numeric) | {
        "paired_mae_vs_weighted_recent": paired_day_bootstrap(holdout.game_date, abs(numeric.minutes_mean - y) - abs(base - y))}
               for name, numeric in forecasts.items()}
    return {"minutes": minutes, "downstream": ablation, "prospective": prospective_minutes(root, cutoff),
            "windows": {"fit": FIT, "dispersion": DISPERSION, "calibration": CALIBRATION, "holdout": HOLDOUT},
            "counts": {"fit": len(fit), "dispersion": len(dispersion), "calibration": len(calibration),
                       "holdout": len(holdout), "holdout_dates": int(holdout.game_date.nunique())},
            "conditional_on_participation": True, "samples_per_player": samples, "runtime_seconds": perf_counter() - started,
            "scope": "Retrospective archive holdout for downstream probabilities; separate captured prospective minutes."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.root, samples=args.samples)
    atomic_bytes(args.output, json.dumps(result, indent=2, allow_nan=False).encode())


if __name__ == "__main__":
    main()
