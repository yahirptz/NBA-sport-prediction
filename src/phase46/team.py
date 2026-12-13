"""Benchmark dated team score and win models on matched verified finals."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase3.training import probability_metrics
from src.phase42.model_benchmark import _elo, _paired_dates
from src.phase42.models import BASIC_FEATURES, TEAM_FEATURES, _box_rates, _fit_density, _matrix, _samples, team_design, team_history
from src.phase44.team import ADJUSTED_FEATURES, adjusted_team_features
from src.phase45.team import _component_model, _score_draws, score_components


HALF_LIFE_DAYS = 180
MODELS = (
    ("score_history_ridge", BASIC_FEATURES, "baseline"),
    ("rates_rest_ridge", TEAM_FEATURES, "baseline"),
    ("opponent_adjusted_components", (*TEAM_FEATURES, *ADJUSTED_FEATURES), "components"),
    ("recent_rates_rest_pair", TEAM_FEATURES, "recent"),
    ("recent_opponent_adjusted_pair", (*TEAM_FEATURES, *ADJUSTED_FEATURES), "recent"),
)


def _dated_windows(design, start, end):
    held = design.loc[design.game_date.between(start, end)]
    if held.empty:
        raise ValueError("No verified team games within the requested holdout")
    prior = design.loc[design.game_date.lt(start) & design.available_at.lt(held.feature_cutoff.min())]
    dates = sorted(prior.game_date.unique())
    if len(dates) < 30:
        raise ValueError("Need 30 earlier dates for separate model fit and residual calibration")
    boundary = dates[int(.8 * len(dates))]
    calibration = prior.loc[prior.game_date.ge(boundary)]
    fit = prior.loc[prior.game_date.lt(boundary) & prior.available_at.lt(calibration.feature_cutoff.min())]
    if len(fit) < 30 or len(calibration) < 20:
        raise ValueError("Need 30 fitted and 20 calibrated score pairs available at their cutoffs")
    return fit, calibration, held


def _recency(days):
    relative_age = (days.max() - days).dt.days.to_numpy(dtype=float)
    return np.exp2(-relative_age / HALF_LIFE_DAYS)


def _recent_pair(fit, calibration, columns):
    fill = fit.reindex(columns=columns).median().fillna(0)
    features = _matrix(fit, columns, fill)
    scores = fit[["home_pts", "away_pts"]].to_numpy(dtype=float)
    weights = _recency(fit.game_date)
    model = make_pipeline(StandardScaler(), Ridge(alpha=30))
    model.fit(features, scores, standardscaler__sample_weight=weights, ridge__sample_weight=weights)
    recent = calibration.tail(1200)
    residuals = recent[["home_pts", "away_pts"]].to_numpy(dtype=float) - model.predict(_matrix(recent, columns, fill))
    residual_weights = _recency(recent.game_date)
    return model, fill, residuals, residual_weights / residual_weights.sum()


def _draw_recent_pair(center, residuals, weights, samples, seed):
    """Draw one index for both score residuals to retain their observed dependence."""
    random = np.random.default_rng(seed)
    indices = np.searchsorted(np.cumsum(weights), random.random(samples)).clip(0, len(residuals) - 1)
    points = np.maximum(0, np.rint(center + residuals[indices])).astype(int)
    tied = np.flatnonzero(points[:, 0] == points[:, 1])
    points[tied, random.integers(2, size=len(tied))] += 1
    return points


def _home_frequency(history, held):
    """Use only results dated and published before the selected game's cutoff."""
    home_win = history.home_pts.gt(history.away_pts)
    result = []
    for game in held.itertuples(index=False):
        known = history.game_date.lt(game.game_date) & history.available_at.lt(game.feature_cutoff)
        site = known & history.neutral_site.eq(game.neutral_site)
        result.append((1 + home_win[site].sum()) / (2 + site.sum()))
    return np.asarray(result, dtype=float)


def benchmark(history, *, start, end, samples=1200, seed=45):
    """Freeze fits before holdout while permitting labeled prior games as lagged inputs."""
    started = perf_counter()
    begin, finish = pd.Timestamp(start), pd.Timestamp(end)
    if begin > finish or not 100 <= samples <= 5000:
        raise ValueError("Use an ordered holdout with 100 to 5,000 score draws per game")
    design = team_design(history)
    if design.empty:
        raise ValueError("No verified score history available")
    pace = _box_rates(history).loc[:, ["game_id", "pace"]].rename(columns={"pace": "actual_pace"})
    design = design.merge(pace, on="game_id", validate="1:1").merge(adjusted_team_features(history, design),
                                                                 on="game_id", validate="1:1")
    fit, calibration, held = _dated_windows(design, begin, finish)
    scores, estimates, probabilities = {}, {}, {}
    with threadpool_limits(limits=2):
        for name, columns, recipe in MODELS:
            fitted_at = perf_counter()
            if recipe == "recent":
                model, fill, pool, weights = _recent_pair(fit, calibration, columns)
                draw = lambda point, key: (_draw_recent_pair(point, pool, weights, samples, key), None)
            elif recipe == "components":
                model, fill, pool, _ = _component_model(fit, calibration, columns)
                draw = lambda point, key: score_components(point, pool, samples, key)
            else:
                model, fill, pool, _ = _fit_density(pd.concat((fit, calibration), ignore_index=True),
                                                     calibration.game_date.min(), columns)
                pool = pool[-1200:]
                draw = lambda point, key: (_samples(point, pool, samples, key), None)
            expected = model.predict(_matrix(held, columns, fill))
            result, probabilities[name], estimates[name], observed, labels = _score_draws(
                held, (draw(point, seed + index) for index, point in enumerate(expected)))
            scores[name] = result | {"paired_residual_rows": len(pool), "elapsed_seconds": perf_counter() - fitted_at}
    for name, probability in (("even_win", np.full(len(held), .5)), ("historical_home_frequency", _home_frequency(history, held)),
                              ("elo", _elo(history, held))):
        scores[name] = {"conditions": {"home_win": probability_metrics(labels["home_win"], probability)}}
        probabilities[name] = {"home_win": probability}
    comparisons = {}
    for name, _columns, recipe in MODELS:
        if recipe == "baseline":
            continue
        comparisons[name] = {
            "score_mae": {key: _paired_dates(held.game_date, actual, estimates[name][key], estimates["rates_rest_ridge"][key])
                          for key, actual in observed.items()},
            "condition_brier": {key: _paired_dates(held.game_date, actual, probabilities[name][key],
                                                       probabilities["rates_rest_ridge"][key], binary=True)
                                for key, actual in labels.items()},
            "home_win_vs_elo_brier": _paired_dates(held.game_date, labels["home_win"], probabilities[name]["home_win"],
                                                   probabilities["elo"]["home_win"], binary=True),
        }
    count = int(history.game_date.between(begin, finish).sum())
    return {"status": "shadow_research", "holdout": [start, end], "holdout_games": len(held),
            "holdout_dates": int(held.game_date.nunique()), "verified_regular_season_finals": count,
            "coverage": len(held) / count, "fit_games": len(fit), "fit_through": fit.game_date.max().date().isoformat(),
            "calibration_games": len(calibration),
            "calibration_period": [calibration.game_date.min().date().isoformat(), calibration.game_date.max().date().isoformat()],
            "replay_feature_cutoff": "08:00 America/New_York, earlier dated scores only", "recency_half_life_days": HALF_LIFE_DAYS,
            "simulations_per_game": samples, "elapsed_seconds": perf_counter() - started,
            "models": scores, "paired_against_rates_rest": comparisons,
            "limitations": ["Fixed threshold research uses hypothetical lines, with no historical quote or lineup archive.",
                            "The checked coverage denominator is verified regular-season finals in the team box store.",
                            "Possessions are estimated from box scores. Team and player outcomes remain separate in this comparison.",
                            "Score draws resolve simulated ties with a one-point perturbation. Observed overtime finals are retained."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--start", default="2026-12-01")
    parser.add_argument("--end", default="2026-12-12")
    parser.add_argument("--as-of", help="Latest time-zone-aware publication cutoff for verified finals")
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    cutoff = timestamp(args.as_of or utc_now())
    history = team_history(ParquetStore(args.root).view(), cutoff)
    report = benchmark(history, start=args.start, end=args.end, samples=args.samples)
    atomic_bytes(args.out, (json.dumps(report | {"observation_cutoff": cutoff.isoformat()}, indent=2, allow_nan=False) + "\n").encode())
    print(args.out)


if __name__ == "__main__":
    main()
