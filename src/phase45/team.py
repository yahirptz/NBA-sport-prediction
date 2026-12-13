"""Replay coherent team scores from shared box-possession and efficiency draws."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase3.training import probability_metrics, regression_metrics
from src.phase42.model_benchmark import POSITIVE, _elo, _paired_dates
from src.phase42.models import BASIC_FEATURES, TEAM_FEATURES, _box_rates, _fit_density, _matrix, _samples, team_design, team_history
from src.phase44.team import ADJUSTED_FEATURES, adjusted_team_features


LINES = {
    "home_win": ("margin", ">", 0.),
    "home_minus_4.5": ("margin", ">", 4.5),
    "home_plus_4.5": ("margin", ">", -4.5),
    "home_minus_3": ("margin", ">", 3.),
    "home_plus_3": ("margin", ">", -3.),
    "away_plus_4.5": ("margin", "<", 4.5),
    "away_minus_4.5": ("margin", "<", -4.5),
    "game_over_220": ("total", ">", 220.),
    "game_under_220": ("total", "<", 220.),
    "game_over_225.5": ("total", ">", 225.5),
    "game_under_225.5": ("total", "<", 225.5),
    "home_over_110.5": ("home_score", ">", 110.5),
    "away_under_110": ("away_score", "<", 110.),
}


def _pace(scored):
    return np.clip(np.exp(np.clip(scored, np.log(50), np.log(175))), 50, 175)


def score_components(log_center, residuals, samples, seed):
    """Keep pace and both efficiencies from each earlier residual game together."""
    if not isinstance(samples, int) or not 1 <= samples <= 100_000:
        raise ValueError("Use between 1 and 100,000 score draws per game")
    center, pool = np.asarray(log_center, dtype=float), np.asarray(residuals, dtype=float)
    if center.shape != (3,) or pool.ndim != 2 or pool.shape[1] != 3 or not len(pool):
        raise ValueError("Each team draw requires pace and the two scoring efficiencies")
    if not np.isfinite(center).all() or not np.isfinite(pool).all():
        raise ValueError("Team inputs must be finite")
    random = np.random.default_rng(seed)
    draws = center + pool[random.integers(len(pool), size=samples)]
    shared_pace = _pace(draws[:, 0])
    per_possession = np.exp(np.clip(draws[:, 1:], np.log(.35), np.log(2.25)))
    points = np.rint(shared_pace[:, None] * per_possession).astype(int)
    tied = np.flatnonzero(points[:, 0] == points[:, 1])
    points[tied, random.integers(2, size=len(tied))] += 1
    return points, shared_pace


def _component_model(fit, residual_window, columns):
    fit = fit.loc[fit.actual_pace.notna()]
    window = residual_window.loc[residual_window.actual_pace.notna()]
    if len(fit) < 30 or len(window) < 20:
        raise ValueError("Insufficient prior verified box possessions for a paired score density")
    fill = fit.reindex(columns=columns).median().fillna(0)

    def outcomes(frame):
        pace = frame.actual_pace.to_numpy(dtype=float)
        rates = frame[["home_pts", "away_pts"]].to_numpy(dtype=float) / pace[:, None]
        return np.log(np.column_stack((pace, rates)))

    model = make_pipeline(StandardScaler(), Ridge(alpha=30))
    model.fit(_matrix(fit, columns, fill), outcomes(fit))
    pool = outcomes(window) - model.predict(_matrix(window, columns, fill))
    pool = pool[-1200:]
    return model, fill, pool, len(fit)


def _outcomes(values, operator, line):
    return (values > line if operator == ">" else values < line), values == line


def _score_draws(held, drawers):
    observed = {stat: held[["home_pts", "away_pts"]].to_numpy(dtype=float) @ np.asarray(weights)
                for stat, weights in POSITIVE.items()}
    summaries, probabilities, pace = defaultdict(list), defaultdict(list), []
    for draw, pace_draw in drawers:
        scenario = {field: draw @ np.asarray(weights) for field, weights in POSITIVE.items()}
        for field, values in scenario.items():
            low, high = np.quantile(values, [.10, .90])
            summaries[field].append((values.mean(), low, high))
        if pace_draw is not None:
            low, high = np.quantile(pace_draw, [.10, .90])
            pace.append((pace_draw.mean(), low, high))
        for key, (field, operator, threshold) in LINES.items():
            win, push = _outcomes(scenario[field], operator, threshold)
            probabilities[key].append((win.mean(), push.mean(), (~(win | push)).mean()))
    estimates, result = {}, {"projections": {}, "conditions": {}}
    for field, score in summaries.items():
        mean, lower, upper = np.asarray(score).T
        estimates[field] = mean
        result["projections"][field] = regression_metrics(observed[field], mean, lower=lower, upper=upper)
    if pace:
        mean, lower, upper = np.asarray(pace).T
        result["projections"]["box_possession_proxy"] = regression_metrics(held.actual_pace, mean, lower=lower, upper=upper)
    true = {}
    for key, allowed in probabilities.items():
        field, operator, line = LINES[key]
        outcome, push = _outcomes(observed[field], operator, line)
        actual = np.column_stack((outcome, push, ~(outcome | push))).astype(int)
        forecast = np.asarray(allowed)
        true[key] = outcome
        probabilities[key] = forecast[:, 0]
        result["conditions"][key] = probability_metrics(outcome, forecast[:, 0]) | {
            "push_rate": float(push.mean()), "mean_push_probability": float(forecast[:, 1].mean()),
            "three_state_brier": float(np.square(forecast - actual).sum(axis=1).mean()),
            "three_state_log_loss": float(-np.log(np.maximum(1e-12, forecast[actual.astype(bool)])).mean()),
        }
    return result, probabilities, estimates, observed, true


def team_replay(history, *, start, end, samples=1200, seed=45):
    """Use later, held-out score outcomes only for evaluation."""
    started = perf_counter()
    begin, finish = pd.Timestamp(start), pd.Timestamp(end)
    if begin > finish or not 100 <= samples <= 5000:
        raise ValueError("Use an ordered holdout and 100–5,000 draws per game")
    design = team_design(history)
    if design.empty:
        raise ValueError("No verified score history available")
    pace = _box_rates(history).loc[:, ["game_id", "pace"]].rename(columns={"pace": "actual_pace"})
    design = design.merge(pace, on="game_id", validate="1:1")
    design = design.merge(adjusted_team_features(history, design), on="game_id", validate="1:1")
    held = design.loc[design.game_date.between(begin, finish)]
    if held.empty:
        raise ValueError("No verified team games in the holdout")
    prior = design.loc[design.game_date.lt(begin) & design.available_at.lt(held.feature_cutoff.min())]
    days = sorted(prior.game_date.unique())
    if len(days) < 30:
        raise ValueError("Need 30 earlier dates for distinct fit and residual calibration periods")
    boundary = days[int(.8 * len(days))]
    calibration = prior.loc[prior.game_date.ge(boundary)]
    fit = prior.loc[prior.game_date.lt(boundary) & prior.available_at.lt(calibration.feature_cutoff.min())]
    scores, probabilities, estimates = {}, {}, {}
    models = (("score_history_ridge", BASIC_FEATURES, False), ("rates_rest_ridge", TEAM_FEATURES, False),
              ("shared_pace_components", TEAM_FEATURES, True),
              ("opponent_adjusted_components", (*TEAM_FEATURES, *ADJUSTED_FEATURES), True))
    with threadpool_limits(limits=2):
        for name, columns, component in models:
            if component:
                model, fill, pool, fit_rows = _component_model(fit, calibration, columns)
            else:
                model, fill, pool, _ = _fit_density(pd.concat((fit, calibration), ignore_index=True), boundary, columns)
                fit_rows = len(fit)
            expected = model.predict(_matrix(held, columns, fill))
            pool = pool[-1200:]
            if component:
                draws = (score_components(point, pool, samples, seed + i) for i, point in enumerate(expected))
            else:
                draws = ((_samples(point, pool, samples, seed + i), None) for i, point in enumerate(expected))
            result, probabilities[name], estimates[name], observed, labels = _score_draws(held, draws)
            scores[name] = result | {"fit_rows": fit_rows, "paired_residual_rows": len(pool)}
    elo = _elo(history, held)
    scores["elo"] = {"conditions": {"home_win": probability_metrics(labels["home_win"], elo)}}
    scores["even_win_probability"] = {"conditions": {"home_win": probability_metrics(labels["home_win"], np.full(len(held), .5))}}
    paired = {}
    for name in ("shared_pace_components", "opponent_adjusted_components"):
        paired[name] = {
            "score_mae": {field: _paired_dates(held.game_date, actual, estimates[name][field], estimates["rates_rest_ridge"][field])
                          for field, actual in observed.items()},
            "condition_brier": {key: _paired_dates(held.game_date, label, probabilities[name][key],
                                                   probabilities["rates_rest_ridge"][key], binary=True)
                                for key, label in labels.items()},
            "home_win_vs_elo_brier": _paired_dates(held.game_date, labels["home_win"], probabilities[name]["home_win"], elo, binary=True),
        }
    count = int(history.game_date.between(begin, finish).sum())
    raw_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = raw_memory / (1024 ** (2 if sys.platform == "darwin" else 1))
    return {"status": "shadow_research", "holdout": [start, end], "holdout_dates": int(held.game_date.nunique()),
            "holdout_games": len(held), "verified_regular_season_finals": count, "score_coverage": len(held) / count,
            "holdout_with_box_possession_proxy": int(held.actual_pace.notna().sum()),
            "fit_through": fit.game_date.max().date().isoformat(),
            "residual_period": [pd.Timestamp(boundary).date().isoformat(), calibration.game_date.max().date().isoformat()],
            "replay_feature_cutoff": "08:00 America/New_York, prior game dates only",
            "sources": "First verified regular-season final revisions, possession proxy from FGA + 0.44 FTA - OREB + TOV",
            "limitations": ["Observed possessions and pregame rotations are unavailable for consistent historical replay",
                            "A one-point random tiebreak models score closure rather than overtime play",
                            "Player allocations and team points are not jointly constrained in this team-only challenger"],
            "simulations_per_game": samples, "elapsed_seconds": perf_counter() - started, "process_peak_rss_mib": peak_mib,
            "models": scores, "paired_against_rates_rest": paired}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--start", default="2026-12-01")
    parser.add_argument("--end", default="2026-12-11")
    parser.add_argument("--as-of", help="Latest eligible team box publication, time-zone required")
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cutoff = timestamp(args.as_of or utc_now())
    history = team_history(ParquetStore(args.root).view(), cutoff)
    result = team_replay(history, start=args.start, end=args.end, samples=args.samples)
    atomic_bytes(args.output, (json.dumps(result | {"observation_cutoff": cutoff.isoformat()}, indent=2, allow_nan=False) + "\n").encode())
    print(args.output)


if __name__ == "__main__":
    main()
