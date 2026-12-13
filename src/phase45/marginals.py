"""Chronological, matched tests of opportunity features and discrete NBA outcome models."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase1.validation import TEAM_IDS
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import TrainingConfig, probability_metrics, regression_metrics
from src.phase42.advanced import read_advanced
from src.phase42.model_benchmark import _player_columns, _player_fit
from src.phase43.benchmark import _lagged_role_context, _shot_context
from src.phase44.calibration import METHODS, calibration_diagnostics, fit_calibrator
from src.phase44.components import LINES
from src.phase44.minutes import archival_features, expanding_projection
from src.phase45.opportunities import opportunity_profiles


FIT = ("2025-11-01", "2026-02-28")
DEVELOP = ("2026-03-01", "2026-03-15")
CALIBRATE = ("2026-03-16", "2026-04-12")
HOLDOUT = ("2026-10-20", "2026-11-29")
PRIMARY = {"pts": 20, "reb": 5, "ast": 3, "fg3m": 2, "fg3a": 5, "fta": 5, "ftm": 4,
           "blk": 1, "stl": 1, "tov": 2, "oreb": 2, "dreb": 4, "fga": 10, "fgm": 5,
           "pts_reb_ast": 25, "pts_reb": 25, "pts_ast": 25, "reb_ast": 8, "stl_blk": 2}
COUNTS = {"blk", "stl", "tov", "fg3a", "oreb", "dreb", "fta", "ftm"}
MINUTE_CONTEXT = ("minutes_mean", "minutes_lower", "minutes_upper")
ROTATION = ("mean_started_10", "prior_team_minutes_5", "prior_team_games", "changed_team", "workload_minutes_7d")
OPPONENT = ("opponent_points_allowed_10", "opponent_rebounds_allowed_10", "opponent_assists_allowed_10",
            "opponent_role_pts_per36", "opponent_role_reb_per36", "opponent_role_ast_per36", "back_to_back", "days_rest")
MISS_FIELDS = {"oreb": ("team_missed_fga",), "dreb": ("opponent_missed_fga",),
               "reb": ("team_missed_fga", "opponent_missed_fga"), "ast": ("teammate_fgm",)}
CALIBRATION_TARGETS = ("pts", "reb", "ast", "fg3m", "fta", "ftm")


def _types(line, operator):
    if operator not in {">=", ">", "<=", "<", "=", "=="} or not math.isfinite(line):
        raise ValueError("Supported comparisons require a finite statistical threshold")
    if operator in {">", "<="}:
        return math.floor(line) + 1
    return math.ceil(line)


def discrete_probability(survival, line, operator):
    """Convert a common integer survival function into an exact lines calculation."""
    count = _types(line, operator)
    above = np.clip(survival(count), 0., 1.)
    if operator in {">", ">="}:
        return above
    if operator in {"<", "<="}:
        return 1. - above
    if not float(line).is_integer() or count < 0:
        return np.zeros_like(above)
    return np.maximum(0., above - survival(count + 1))


def empirical_survival(mean, gaps):
    """Round shifted residual draws into the nonnegative counting support."""
    residuals = np.sort(np.asarray(gaps)[np.isfinite(gaps)])
    if not len(residuals):
        raise ValueError("Residual distribution requires earlier verified outcomes")
    mu = np.asarray(mean)

    def survival(count):
        if count <= 0:
            return np.ones_like(mu)
        return 1. - np.searchsorted(residuals, count - .5 - mu, side="left") / len(residuals)

    return survival


def _sample_frame(root, path, cutoff):
    view = ParquetStore(root).view()
    frame = archival_features(root, cutoff)
    if path is None:
        minutes, _ = expanding_projection(frame, TrainingConfig(threads=2))
    else:
        minutes = pd.read_parquet(path)
    available = minutes[["game_id", "player_id", "minutes_fit_through", *MINUTE_CONTEXT]]
    frame = frame.merge(available, on=["game_id", "player_id"], validate="1:1")
    trained_through = pd.to_datetime(frame.minutes_fit_through)
    if frame.empty or trained_through.isna().any() or trained_through.ge(frame.game_date).any():
        raise ValueError("Matched minutes estimates must come from strictly earlier fits")
    frame = frame.loc[frame.games_prior.ge(5)].copy()
    frame = frame.assign(team_id=frame.team.map(TEAM_IDS | {"SAS": TEAM_IDS["SAN"]}))
    return _lagged_role_context(frame), view


def _stats(settled, forecast, intervals):
    return regression_metrics(settled, forecast, lower=intervals[0], upper=intervals[1])


def _baseline(frame, stat, fallback):
    use = frame[f"ewm_{stat}_10"].fillna(frame[f"mean_{stat}_10"]).fillna(fallback)
    return use.to_numpy(dtype=float)


def _target_models(fit, develop, calibrate, test, stat, feature_groups):
    """Use disjoint error fit and interval dates, scoring all point models on the same rows."""
    outcome = f"actual_{stat}"
    base = tuple(_player_columns(stat, context=False))
    role_columns = tuple(dict.fromkeys((*base, *MINUTE_CONTEXT)))
    fallback = float(fit[outcome].mean())
    routines = {"weighted_recent": lambda rows: _baseline(rows, stat, fallback)}
    for name, extra in feature_groups.items():
        cols = tuple(dict.fromkeys((*base, *extra)))
        routines[name] = _player_fit(fit, outcome, cols)

    candidates = {}
    for name, predict in routines.items():
        point = predict(test)
        residuals = calibrate[outcome].to_numpy(dtype=float) - predict(calibrate)
        lo, hi = np.nanquantile(residuals, [.1, .9])
        candidates[name] = (point, (np.maximum(0., point + lo), np.maximum(0., point + hi)),
                            empirical_survival(point, residuals))

    if stat == "pts":
        columns = tuple(dict.fromkeys((*base, *feature_groups["combined"])))
        known = fit[outcome].notna()
        estimates = []
        for quantile in (.1, .5, .9):
            model = HistGradientBoostingRegressor(loss="quantile", quantile=quantile, max_iter=65,
                                                  max_leaf_nodes=18, l2_regularization=5., random_state=45)
            model.fit(fit.loc[known, list(columns)], fit.loc[known, outcome])
            estimates.append(model.predict(test[list(columns)]))
            if quantile == .5:
                median_residual = calibrate[outcome].to_numpy(dtype=float) - model.predict(calibrate[list(columns)])
        low, median, high = np.sort(np.maximum(0., np.column_stack(estimates)), axis=1).T
        candidates["gradient_quantiles"] = median, (low, high), empirical_survival(median, median_residual)

    if stat in MISS_FIELDS:
        fields = [f"opportunity_{field}_per_minute" for field in MISS_FIELDS[stat]]
        if fit[fields].notna().any(axis=None):
            old_rates = fit[fields].sum(axis=1, min_count=len(fields))
            own_minutes = fit["mean_minutes_10"].to_numpy(dtype=float)
            historical = old_rates.to_numpy(dtype=float) * own_minutes
            prior = np.clip(np.nansum(fit[outcome].where(old_rates.notna())) / max(np.nansum(historical), 1.), .01, .8)

            def point_of(rows):
                rate = rows[fields].sum(axis=1, min_count=len(fields)).to_numpy(dtype=float)
                recent = rows[f"mean_{stat}_10"].to_numpy(dtype=float)
                typical = rows.mean_minutes_10.to_numpy(dtype=float)
                support = np.minimum(rows.opportunity_games.to_numpy(dtype=float), 12)
                conversion = np.clip((recent * support + 30 * prior) / (rate * typical * support + 30), 0., 1.)
                point = rate * rows.minutes_mean.to_numpy(dtype=float) * conversion
                return np.where(np.isfinite(point), point, routines["minutes"](rows))

            point = point_of(test)
            gaps = calibrate[outcome].to_numpy(dtype=float) - point_of(calibrate)
            lo, hi = np.nanquantile(gaps, [.1, .9])
            candidates["two_stage_proxy"] = (
                point, (np.maximum(point + lo, 0.), np.maximum(point + hi, 0.)), empirical_survival(point, gaps))

    if stat in COUNTS:
        mean = candidates["minutes"][0]
        center = np.clip(routines["minutes"](develop), .01, None)
        observed = develop[outcome].to_numpy(dtype=float)
        valid = np.isfinite(observed)
        alpha = float(np.clip(np.sum(((observed[valid] - center[valid]) ** 2 - center[valid])) /
                              max(.01, np.sum(center[valid] ** 2)), 0., 4.))
        count_mean = np.clip(mean, .01, None)

        def ordinary(k):
            return poisson.sf(k - 1, count_mean)

        candidates["poisson"] = (count_mean, (poisson.ppf(.1, count_mean), poisson.ppf(.9, count_mean)), ordinary)
        if alpha > .001:
            shape, probability = 1 / alpha, 1 / (1 + alpha * count_mean)

            def overdispersed(k):
                return nbinom.sf(k - 1, shape, probability)

            candidates["negative_binomial"] = (count_mean, (nbinom.ppf(.1, shape, probability),
                                                           nbinom.ppf(.9, shape, probability)), overdispersed)
        if fit[outcome].gt(0).nunique() == 2:
            nonzero = _player_fit(fit, outcome, role_columns, classification=True, line=1)(test)
            positive_mass = np.maximum(poisson.sf(0, count_mean), 1e-8)
            hurdle_mean = nonzero * count_mean / positive_mass

            def hurdle(k):
                return np.ones_like(nonzero) if k <= 0 else nonzero * ordinary(k) / positive_mass

            interval = []
            for q in (.1, .9):
                with np.errstate(divide="ignore", invalid="ignore"):
                    level = np.clip(1 - positive_mass * (1 - q) / nonzero, 0., 1 - 1e-12)
                interval.append(np.where(q <= 1 - nonzero, 0., np.maximum(1., poisson.ppf(level, count_mean))))
            candidates["hurdle_poisson"] = (hurdle_mean, interval, hurdle)
    return candidates


def _score(test, stat, candidates):
    actual = test[f"actual_{stat}"].to_numpy(dtype=float)
    day = test.game_date.to_numpy()
    line = PRIMARY[stat]
    core = actual >= line
    baseline = discrete_probability(candidates["box"][2], line, ">=")
    minutes = discrete_probability(candidates["minutes"][2], line, ">=")
    scores = {}
    comparisons = {(level, ">=") for level in LINES[stat]}
    comparisons |= {(line, ">"), (line, "<"), (line, "="), (line - .5, ">"), (line - .5, "<")}
    for name, (expected, interval, distribution) in candidates.items():
        probability = discrete_probability(distribution, line, ">=")
        delta = (probability - core) ** 2 - (baseline - core) ** 2
        incremental = (probability - core) ** 2 - (minutes - core) ** 2
        scores[name] = {"projection": _stats(actual, expected, interval),
                        "primary": probability_metrics(core, probability),
                        "brier_change_vs_box": float(np.mean(delta)),
                        "paired_days_95": paired_day_bootstrap(day, delta),
                        "brier_change_vs_minutes": float(incremental.mean()),
                        "incremental_paired_days_95": paired_day_bootstrap(day, incremental),
                        "lines": {f"{sign} {threshold:g}": probability_metrics(
                            {">=": np.greater_equal, ">": np.greater, "<": np.less, "=": np.equal}[sign](actual, threshold),
                            discrete_probability(distribution, threshold, sign))
                                  for threshold, sign in sorted(comparisons)}}
    return scores


def _marginal_calibration(fit, development, calibration, held, stat, features):
    """Fit maps on dates that were used neither to train the mean nor its residual distribution."""
    outcome = f"actual_{stat}"
    columns = tuple(dict.fromkeys((*_player_columns(stat, context=False), *features)))
    fit_mean = _player_fit(fit, outcome, columns)
    residuals = development[outcome].to_numpy(dtype=float) - fit_mean(development)
    version = f"phase45-calibration-{stat}"

    def score_inputs(frame):
        rows = frame.loc[frame[outcome].notna()]
        survival = empirical_survival(fit_mean(rows), residuals)
        observations = rows[outcome].to_numpy(dtype=float)
        lines = LINES[stat]
        return (np.concatenate([survival(line) for line in lines]),
                np.concatenate([observations >= line for line in lines]),
                np.tile(rows.game_date.to_numpy(), len(lines)))

    split = pd.Timestamp("2026-03-30")
    train_p, train_y, train_days = score_inputs(calibration.loc[calibration.game_date.lt(split)])
    validation_p, validation_y, validation_days = score_inputs(calibration.loc[calibration.game_date.ge(split)])
    p, y, day = score_inputs(held)
    trials = {"raw": calibration_diagnostics(y, p)}
    selection = {"raw": float(np.mean((validation_p - validation_y) ** 2))}
    for method in METHODS:
        try:
            model = fit_calibrator(method, train_p, train_y, train_days, model_version=version)
        except ValueError as error:
            trials[method] = {"status": "unavailable", "reason": str(error)}
            continue
        before = model.apply(validation_p, model_version=version, observation_dates=validation_days)
        prediction = model.apply(p, model_version=version, observation_dates=day)
        selection[method] = float(np.mean((before - validation_y) ** 2))
        delta = (prediction - y) ** 2 - (p - y) ** 2
        trials[method] = calibration_diagnostics(y, prediction) | {
            "paired_brier_change": float(delta.mean()),
            "paired_interval": paired_day_bootstrap(day, delta, confidence=1 - .05 / len(METHODS)),
        }
    return {"method_selected_before_test": min(selection, key=selection.get), "validation_brier": selection,
            "test_thresholds": list(LINES[stat]), "test_distinct_dates": len(set(day)), "methods": trials}


def benchmark(root, derived, *, minutes=None, cutoff=None):
    """Evaluate on independent later dates and keep the backfilled-data limitation explicit."""
    started = perf_counter()
    cutoff = timestamp(cutoff or utc_now())
    frame, view = _sample_frame(root, minutes, cutoff)
    stats = derived.copy()
    stats["game_date"] = pd.to_datetime(stats.game_date)
    profile = opportunity_profiles(stats, frame, strict=False)
    frame = pd.concat([frame, profile], axis=1)
    frame, zones = _shot_context(frame, read_advanced(view, "shots", cutoff))
    fields = tuple(name for name in profile if name.startswith("opportunity_"))
    groups = {"box": (), "minutes": MINUTE_CONTEXT, "rotation": (*MINUTE_CONTEXT, *ROTATION),
              "opponent_role": (*MINUTE_CONTEXT, *OPPONENT), "opportunity": (*MINUTE_CONTEXT, *fields),
              "court_zones": (*MINUTE_CONTEXT, *zones),
              "combined": (*MINUTE_CONTEXT, *fields, *OPPONENT, *ROTATION, *zones)}
    dates = pd.to_datetime(frame.game_date)
    fit = frame.loc[dates.between(*FIT)]
    develop = frame.loc[dates.between(*DEVELOP)]
    calibrate = frame.loc[dates.between(*CALIBRATE)]
    held = frame.loc[dates.between(*HOLDOUT)]
    supported = held.opportunity_games.ge(5) & held.opportunity_minutes.ge(50)
    test = held.loc[supported].copy()
    if min(map(len, (fit, develop, calibrate, test))) < 100:
        raise ValueError("Insufficient history or opportunity coverage for matched chronological analysis")
    groups = {label: tuple(name for name in features if name in fit and fit[name].notna().any()) for label, features in groups.items()}
    results = {}
    with threadpool_limits(limits=2):
        for stat, line in PRIMARY.items():
            target = f"actual_{stat}"
            if target not in test or test[target].notna().sum() < 100:
                continue
            cases = test.loc[test[target].notna()]
            candidates = _target_models(fit, develop, calibrate, cases, stat, groups)
            results[stat] = {"primary_line": line, "variants": _score(cases, stat, candidates)}
            if stat in CALIBRATION_TARGETS:
                results[stat]["calibration"] = _marginal_calibration(fit, develop, calibrate, cases, stat, groups["combined"])
    actual_receipt = pd.to_datetime(derived.available_at, utc=True, format="mixed", errors="coerce")
    first_receipt = actual_receipt.min()
    return {"recipe": "phase45-opportunity-ablation-1", "release_status": "experimental",
            "fit_days": FIT, "dispersion_selection_days": DEVELOP, "interval_calibration_days": CALIBRATE,
            "holdout_days": HOLDOUT, "fit_cases": len(fit), "dispersion_cases": len(develop),
            "calibration_cases": len(calibrate), "all_holdout_cases": len(held), "matched_cases": len(test),
            "matched_dates": int(test.game_date.nunique()), "feature_groups": groups, "categories": results,
            "first_proved_local_receipt": first_receipt.isoformat() if pd.notna(first_receipt) else None,
            "scope": "Retrospective event-date reconstruction of backfilled files. Same-day or later observations excluded. "
                     "Local availability at historical cutoff cannot be established. Strict live features require actual receipts.",
            "elapsed_seconds": perf_counter() - started, "threads": 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--opportunities", type=Path, required=True)
    parser.add_argument("--minutes", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.root, pd.read_parquet(args.opportunities), minutes=args.minutes)
    atomic_bytes(args.output, json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2).encode())
    print(args.output)


if __name__ == "__main__":
    main()
