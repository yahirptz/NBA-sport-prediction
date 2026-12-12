"""Compare coherent opportunity/efficiency distributions on an untouched archived season."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, utc_now
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import regression_metrics
from src.phase42.model_benchmark import _player_columns, _player_fit
from src.phase42.models import TEAM_FEATURES, team_design, team_history
from src.phase44.calibration import METHODS, calibration_diagnostics, fit_calibrator
from src.phase44.minutes import archival_features


VERSION = "component-counts-1"
ATTEMPTS = ("fg2a", "fg3a", "fta")
MAKES = ("fg2m", "fg3m", "ftm")
COUNTS = ("oreb", "dreb", "ast", "stl", "blk", "tov")
LINES = {
    "pts": (10, 15, 20, 25, 30), "reb": (3, 5, 8, 10), "ast": (2, 3, 5, 8),
    "fta": (2, 3, 5, 7), "ftm": (1, 2, 4, 6), "fg3a": (2, 4, 6, 8), "fg3m": (1, 2, 3, 4),
    "fg2a": (3, 6, 9), "fg2m": (2, 4, 6), "fgm": (3, 5, 8), "fga": (5, 10, 15),
    "oreb": (1, 2, 3), "dreb": (2, 4, 6), "stl": (1, 2), "blk": (1, 2), "tov": (1, 2, 3),
    "pts_reb_ast": (15, 25, 35, 45), "pts_reb": (15, 25, 35), "pts_ast": (15, 25, 35),
    "reb_ast": (5, 8, 12), "stl_blk": (1, 2, 3), "minutes": (15, 20, 25, 30, 35),
}
OPPONENT_FEATURES = [field for field in TEAM_FEATURES if field.endswith(("pace", "defense", "offense", "fta_rate"))]


def _labels(frame):
    return pd.concat([frame, (frame.actual_fga - frame.actual_fg3a).rename("actual_fg2a"),
                      (frame.actual_fgm - frame.actual_fg3m).rename("actual_fg2m")], axis=1)


def _feature_columns(frame, stat):
    base = _player_columns(stat, context=True)
    return tuple(dict.fromkeys(field for field in (*base, *OPPONENT_FEATURES, "minutes_mean")
                               if field in frame and frame[field].notna().any()))


def _finite_column(frame, stat, default):
    return np.nan_to_num(frame.reindex(columns=[stat])[stat].to_numpy(dtype=float), nan=default)


def _conversion(frame, attempts, makes, rate):
    """Shrink recent observed makes per attempt to an earlier fitted population rate."""
    if attempts == "fg2a":
        a = _finite_column(frame, "mean_fga_10", 0) - _finite_column(frame, "mean_fg3a_10", 0)
        m = _finite_column(frame, "mean_fgm_10", 0) - _finite_column(frame, "mean_fg3m_10", 0)
    else:
        a = _finite_column(frame, f"mean_{attempts}_10", 0)
        m = _finite_column(frame, f"mean_{makes}_10", 0)
    effective_games = np.minimum(_finite_column(frame, "games_prior", 0), 10.)
    return np.clip((np.maximum(m, 0) * effective_games + 25 * rate) /
                   (np.maximum(a, 0) * effective_games + 25), .001, .999)


@dataclass
class ComponentModel:
    predictors: dict
    prior_efficiencies: dict
    overdispersion: dict

    @classmethod
    def fit(cls, fit, calibration):
        predictors, efficiencies, dispersion = {}, {}, {}
        for stat in (*ATTEMPTS, *COUNTS):
            target = f"actual_{stat}"
            columns = _feature_columns(fit, stat)
            predictors[stat] = _player_fit(fit, target, columns)
            rate = predictors[stat](calibration)
            observed = calibration[target].to_numpy(dtype=float)
            valid = np.isfinite(observed)
            extra = np.sum(((observed[valid] - rate[valid]) ** 2 - rate[valid]))
            scale = np.sum(rate[valid] ** 2)
            dispersion[stat] = float(np.clip(extra / scale, 0, 4)) if scale > 0 else 0
        for a, m in zip(ATTEMPTS, MAKES, strict=True):
            valid = fit[[f"actual_{a}", f"actual_{m}"]].dropna()
            attempts, makes = valid.sum()
            efficiencies[m] = (float(makes) + .5) / (float(attempts) + 1)
        return cls(predictors, efficiencies, dispersion)

    def sample(self, frame, *, samples=400, seed=2026, overdispersed=True, propagate_minutes=True):
        generator = np.random.default_rng(seed)
        center = _finite_column(frame, "minutes_mean", 20.)
        lower = _finite_column(frame, "minutes_lower", np.nan)
        upper = _finite_column(frame, "minutes_upper", np.nan)
        sd = np.where(np.isfinite(lower + upper) & (upper >= lower), (upper - lower) / 2.5631, 5.)
        durations = generator.normal(center[:, None], sd[:, None], size=(len(frame), samples))
        minutes = np.clip(durations, 0.01, 48)
        exposure = minutes / np.maximum(center[:, None], 1.) if propagate_minutes else 1.
        output = {}
        for stat, model in self.predictors.items():
            expected = np.maximum(0., model(frame)[:, None] * exposure)
            if overdispersed and self.overdispersion[stat] > .001:
                shape = 1 / self.overdispersion[stat]
                expected = generator.gamma(shape, expected / shape, size=minutes.shape)
            output[stat] = generator.poisson(expected, size=minutes.shape).astype(np.int32)
        for a, m in zip(ATTEMPTS, MAKES, strict=True):
            rate = _conversion(frame, a, m, self.prior_efficiencies[m])
            output[m] = generator.binomial(output[a], rate[:, None]).astype(np.int32)
        return _derive(output) | {"minutes": minutes}


def _derive(stats):
    """Derive totals from the same discrete draws so arithmetic holds in every draw."""
    pts = 2 * stats["fg2m"] + 3 * stats["fg3m"] + stats["ftm"]
    reb = stats["oreb"] + stats["dreb"]
    ast = stats["ast"]
    return stats | {"pts": pts, "reb": reb, "fgm": stats["fg2m"] + stats["fg3m"],
                    "fga": stats["fg2a"] + stats["fg3a"], "pts_reb_ast": pts + reb + ast,
                    "pts_reb": pts + reb, "pts_ast": pts + ast, "reb_ast": reb + ast,
                    "stl_blk": stats["stl"] + stats["blk"]}


def threshold_probability(draws, line, operator):
    comparisons = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal,
                   "=": np.equal, "==": np.equal}
    if draws.ndim != 2 or not draws.shape[1] or operator not in comparisons or not np.isfinite(line):
        raise ValueError("A supported line and nonempty draw matrix are required")
    return comparisons[operator](draws, line).mean(axis=1)


def _probabilities(draws, frame, definitions):
    output = {}
    for stat, lines in definitions.items():
        actual = frame[f"actual_{stat}"].to_numpy(dtype=float)
        valid = np.isfinite(actual)
        output[stat] = {line: {"p": threshold_probability(draws[stat], line, ">=")[valid],
                               "y": (actual[valid] >= line).astype(int),
                               "dates": frame.game_date.to_numpy()[valid]} for line in lines}
    return output


def _residual_chance(expected, residuals, lines):
    known = np.sort(residuals[np.isfinite(residuals)])
    if not known.size:
        raise ValueError("The comparator requires earlier verified regression residuals")
    return {line: (len(known) - np.searchsorted(known, line - expected, side="left") + .5) / (len(known) + 1)
            for line in lines}


def _join_lines(conditions, mask=None):
    filtered = []
    for record in conditions.values():
        keep = np.ones(len(record["p"]), dtype=bool) if mask is None else mask(record["dates"])
        filtered.append({key: values[keep] for key, values in record.items()})
    return {key: np.concatenate([record[key] for record in filtered]) for key in ("p", "y", "dates")}


def _calibration_trials(calibration, test, validation_from, artifacts):
    report = {}
    for stat, conditions in test.items():
        train = _join_lines(calibration[stat], lambda date: date < validation_from)
        validate = _join_lines(calibration[stat], lambda date: date >= validation_from)
        held = _join_lines(conditions)
        report[stat] = {"raw": calibration_diagnostics(held["y"], held["p"])}
        models = {}
        scores = {"raw": calibration_diagnostics(validate["y"], validate["p"]).get("brier", np.inf)}
        for method in METHODS:
            try:
                model = fit_calibrator(method, train["p"], train["y"], train["dates"], model_version=VERSION)
            except ValueError as error:
                report[stat][method] = {"status": "unavailable", "reason": str(error)}
                continue
            models[method] = model
            trial = model.apply(validate["p"], model_version=VERSION, observation_dates=validate["dates"])
            scores[method] = calibration_diagnostics(validate["y"], trial).get("brier", np.inf)
            calibrated = model.apply(held["p"], model_version=VERSION, observation_dates=held["dates"])
            delta = (held["y"] - calibrated) ** 2 - (held["y"] - held["p"]) ** 2
            report[stat][method] = calibration_diagnostics(held["y"], calibrated) | {
                "paired_brier_delta": float(delta.mean()),
                "paired_date_interval": paired_day_bootstrap(held["dates"], delta, confidence=1 - .05 / len(METHODS))}
        choice = min(scores, key=scores.get)
        report[stat].update(validation_brier={key: value for key, value in scores.items() if np.isfinite(value)},
                            validation_winner=choice, calibration_observations=len(train["p"]),
                            distinct_calibration_dates=len(set(train["dates"])))
        if choice in models and artifacts is not None:
            models[choice].save(Path(artifacts) / f"{stat}-{choice}.json")
    return report


def benchmark(root, minutes_path, *, cutoff, samples=400, artifacts=None):
    """Run all candidates once with fixed fit, calibration and final reconstruction dates."""
    started = perf_counter()
    feature_matrix = archival_features(root, cutoff)
    design = team_design(team_history(ParquetStore(root).view(), cutoff))
    if not design.empty:
        feature_matrix = feature_matrix.merge(design[["game_id", *OPPONENT_FEATURES]], on="game_id", how="left", validate="m:1")
    minutes = pd.read_parquet(minutes_path, columns=["game_id", "player_id", "minutes_mean", "minutes_lower", "minutes_upper",
                                                    "minutes_fit_through"])
    frame = _labels(feature_matrix.merge(minutes, on=["game_id", "player_id"], validate="1:1"))
    date = pd.to_datetime(frame.game_date).dt.normalize()
    trained = pd.to_datetime(frame.minutes_fit_through).dt.normalize()
    if date.le(trained).any() or trained.isna().any():
        raise ValueError("Every minutes estimate must be fitted exclusively on earlier dates")
    frame["game_date"] = date
    fit = frame.loc[date.lt("2026-03-01") & date.ge("2024-10-22")]
    dispersion = frame.loc[date.between("2026-03-01", "2026-03-15")]
    calibrate = frame.loc[date.between("2026-03-16", "2026-04-12")]
    held = frame.loc[date.between("2026-10-20", "2026-11-29")]
    if min(map(len, (fit, dispersion, calibrate, held))) < 200:
        raise ValueError("Insufficient archive rows for distinct fit, dispersion, calibration, and test intervals")
    definitions = {stat: lines for stat, lines in LINES.items() if f"actual_{stat}" in held and held[f"actual_{stat}"].notna().any()}
    with threadpool_limits(limits=2):
        model = ComponentModel.fit(fit, dispersion)
        # One chronological distribution per case. The same set of draws scores every threshold.
        estimates = model.sample(held, samples=samples)
        poisson = model.sample(held, samples=samples, overdispersed=False, propagate_minutes=False)
        scores = _probabilities(estimates, held, definitions)
        reference = _probabilities(poisson, held, definitions)
        calibrating = _probabilities(model.sample(calibrate, samples=samples), calibrate, definitions)
        results = {}
        for stat in definitions:
            actual = held[f"actual_{stat}"].to_numpy(dtype=float)
            direct = _player_fit(fit, f"actual_{stat}", _feature_columns(fit, stat))
            point = direct(held)
            residuals = calibrate[f"actual_{stat}"].to_numpy(dtype=float) - direct(calibrate)
            lo, hi = np.nanquantile(residuals, [.1, .9])
            low, high = np.quantile(estimates[stat], [.1, .9], axis=1)
            simulated = estimates[stat].mean(axis=1)
            ok = np.isfinite(actual)
            delta = abs(simulated[ok] - actual[ok]) - abs(point[ok] - actual[ok])
            comparator = _residual_chance(point[ok], residuals, definitions[stat])
            results[stat] = {
                "recent_average": regression_metrics(actual, _finite_column(held, f"mean_{stat}_10", np.nan)),
                "direct_ridge": regression_metrics(actual, point, lower=np.maximum(point + lo, 0), upper=np.maximum(point + hi, 0)),
                "components": regression_metrics(actual, simulated, lower=low, upper=high),
                "paired_mae_delta": float(delta.mean()),
                "paired_mae_interval": paired_day_bootstrap(held.game_date.to_numpy()[ok], delta, confidence=1 - .05 / len(definitions)),
                "thresholds": {line: {"components": calibration_diagnostics(case["y"], case["p"]),
                                      "direct_ridge_residuals": calibration_diagnostics(case["y"], comparator[line]),
                                      "poisson_fixed_minutes_comparator": calibration_diagnostics(case["y"], reference[stat][line]["p"])}
                               for line, case in scores[stat].items()},
            }
        calibration = _calibration_trials(calibrating, scores, np.datetime64("2026-03-30"), artifacts)
    return {"version": VERSION, "status": "shadow_research", "runtime_seconds": perf_counter() - started,
            "fit_window": ["2024-10-22", "2026-02-28"], "dispersion_window": ["2026-03-01", "2026-03-15"],
            "calibration_window": ["2026-03-16", "2026-04-12"],
            "test_window": ["2026-10-20", "2026-11-29"], "fit_rows": len(fit),
            "dispersion_rows": len(dispersion), "calibration_rows": len(calibrate),
            "test_rows": len(held), "test_dates": int(held.game_date.nunique()),
            "samples_per_player": samples, "conditional_on_participation": True, "overtime": "minutes limited to regulation",
            "dispersion": model.overdispersion, "tracked_opportunities": "Unavailable; box counts are observed target proxies",
            "statistical_categories": results, "calibration": calibration}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--minutes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--samples", type=int, default=400)
    args = parser.parse_args()
    if not 100 <= args.samples <= 800:
        parser.error("Use 100–800 draws per appearance to bound CPU and memory")
    result = benchmark(args.root, args.minutes, cutoff=utc_now(), samples=args.samples, artifacts=args.artifacts)
    atomic_bytes(args.output, json.dumps(result, sort_keys=True, indent=2, allow_nan=False).encode())
    print(args.output)


if __name__ == "__main__":
    main()
