"""Auditable integer distributions and matched chronological player experiments."""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase1.validation import TEAM_IDS
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import TrainingConfig, probability_metrics, regression_metrics
from src.phase44.calibration import ProbabilityCalibrator, fit_calibrator
from src.phase44.components import LINES
from src.phase44.minutes import archival_features, fit_minute_quantiles, project_minute_quantiles
from src.phase45.marginals import PRIMARY
from src.phase45.opportunities import opportunity_profiles


RECIPE = "phase46_discrete_player_v1"
FIT = ("2025-11-01", "2026-02-20")
RESIDUALS = ("2026-02-21", "2026-02-28")
SELECT = ("2026-03-01", "2026-03-15")
CALIBRATE = ("2026-03-16", "2026-04-12")
TEST = ("2026-10-20", "2026-11-29")
MIN_PRIOR = 5
MIN_EVENTS = 40
MIN_TEST_ROWS = 300
MIN_DATES = 15
MIN_BRIER_CHANGE = .001
ROLE = ("prior_team_minutes_5", "prior_team_games", "changed_team", "workload_minutes_7d", "days_rest",
        "mean_started_10", "back_to_back")
NEAR = {"pts": ("fga", "fg3a", "fta"), "fg3m": ("fg3a",), "ftm": ("fta",),
        "fta": ("fga", "fg3a"), "reb": ("oreb", "dreb"), "ast": ("fga", "tov")}
OPPORTUNITIES = {
    "reb": ("opponent_missed_fga", "team_missed_fga", "player_rebounds"),
    "oreb": ("team_missed_fga",), "dreb": ("opponent_missed_fga",), "ast": ("teammate_fgm",),
    "fta": ("player_fga", "team_fta", "opponent_fta"), "pts": ("player_fga", "player_fg3a", "player_fta"),
}
COMPONENT_TARGETS = {"pts", "reb", "fg3m", "fg3a", "fg2m", "fg2a", "ftm", "fta", "fgm", "fga", "oreb", "dreb",
                     "pts_reb_ast", "pts_reb", "pts_ast", "reb_ast"}


@dataclass(frozen=True)
class CountDistribution:
    """One normalized nonnegative integer PMF per appearance."""

    mass: np.ndarray

    def __post_init__(self):
        mass = np.asarray(self.mass, dtype=float)
        if (mass.ndim != 2 or not mass.shape[1] or not np.isfinite(mass).all() or (mass < 0).any()
                or not np.allclose(mass.sum(axis=1), 1, atol=1e-9, rtol=0)):
            raise ValueError("A count distribution requires normalized nonnegative integer-indexed mass")
        object.__setattr__(self, "mass", mass)

    @classmethod
    def from_draws(cls, draws):
        draws = np.asarray(draws, dtype=float)
        if not (draws.ndim == 2 and draws.size and np.isfinite(draws).all()
                and (draws >= 0).all() and np.equal(draws, np.rint(draws)).all()):
            raise ValueError("Count draws must be finite nonnegative integers")
        extent = int(draws.max()) + 1
        keys = np.arange(draws.shape[0])[:, None] * extent + draws.astype(int)
        mass = np.bincount(keys.ravel(), minlength=draws.shape[0] * extent).reshape(-1, extent)
        return cls(mass / draws.shape[1])

    def probabilities(self, line):
        """Return strict under, exact integer push and strict over."""
        if not math.isfinite(line):
            raise ValueError("Threshold must be finite")
        lower = min(self.mass.shape[1], max(0, math.ceil(line)))
        lower_mass = self.mass[:, :lower].sum(axis=1).clip(0., 1.)
        exact = (self.mass[:, int(line)] if float(line).is_integer() and 0 <= line < self.mass.shape[1]
                 else np.zeros(len(self.mass)))
        return {"under": lower_mass, "push": exact, "over": np.maximum(0., 1. - lower_mass - exact)}

    def chance(self, line, operator):
        p = self.probabilities(line)
        match operator:
            case ">":
                return p["over"]
            case "<":
                return p["under"]
            case ">=":
                return (p["over"] + p["push"]).clip(0., 1.)
            case "<=":
                return (p["under"] + p["push"]).clip(0., 1.)
            case "=" | "==":
                return p["push"]
        raise ValueError("Unsupported threshold operator")

    def summary(self):
        cdf = self.mass.cumsum(axis=1)
        lo, median, hi = ((cdf >= q).argmax(axis=1) for q in (.1, .5, .9))
        return self.mass @ np.arange(self.mass.shape[1]), lo, median, hi

    def calibrated(self, calibrator, dates, version):
        if calibrator is None:
            return self
        survivors = 1. - self.mass.cumsum(axis=1)[:, :-1]
        if not survivors.size:
            return self
        survivors = survivors.clip(0., 1.)
        values = calibrator.apply(survivors.ravel(), model_version=version,
                                  observation_dates=np.repeat(np.asarray(dates), survivors.shape[1])).reshape(survivors.shape)
        values = np.where(survivors > 0, values, 0.)
        values = np.where(survivors < 1, values, 1.)
        edges = np.column_stack((np.ones(len(values)), values, np.zeros(len(values))))
        mass = np.maximum(0., -np.diff(edges, axis=1))
        return CountDistribution(mass / mass.sum(axis=1, keepdims=True))


def component_draws(attempts, conversions, *, oreb, dreb, assists, seed=46):
    """Create matched shooting and counting draws with exact basketball identities."""
    keys = ("fg2a", "fg3a", "fta")
    source = {key: np.asarray(attempts[key]) for key in keys}
    oreb, dreb, assists = map(np.asarray, (oreb, dreb, assists))
    shape = source["fg2a"].shape
    for values in [*source.values(), oreb, dreb, assists]:
        if (values.shape != shape or values.ndim != 2 or not np.isfinite(values).all() or (values < 0).any()
                or not np.equal(values, np.rint(values)).all()):
            raise ValueError("Every component requires matching nonnegative integer draws")
    rng = np.random.default_rng(seed)
    made = {}
    for key in keys:
        chance = np.asarray(conversions[key], dtype=float)
        if (chance.shape != (shape[0],) or not np.isfinite(chance).all() or ((chance < 0) | (chance > 1)).any()):
            raise ValueError("Every conversion probability must be in [0, 1]")
        made[key[:-1] + "m"] = rng.binomial(source[key].astype(int), chance[:, None])
    pts = 2 * made["fg2m"] + 3 * made["fg3m"] + made["ftm"]
    reb = oreb + dreb
    return source | made | {"pts": pts, "reb": reb, "oreb": oreb, "dreb": dreb, "ast": assists, "pts_reb_ast": pts + reb + assists,
                            "pts_reb": pts + reb, "pts_ast": pts + assists, "reb_ast": reb + assists,
                            "fga": source["fg2a"] + source["fg3a"], "fgm": made["fg2m"] + made["fg3m"]}


def _columns(target, *, role=False, opportunity=False, minutes=None):
    out = ["home", "games_prior", "mean_minutes_10", f"last_{target}", f"season_{target}",
           f"ewm_{target}_10", f"mean_{target}_10"]
    if role:
        out.extend([*ROLE, *(f"mean_{stat}_10" for stat in NEAR.get(target, ()))])
    if opportunity:
        out.extend(["opportunity_games", "opportunity_minutes",
                    *(f"opportunity_{name}_per_minute" for name in OPPORTUNITIES.get(target, ()))])
    if minutes:
        out.append(minutes)
    return out


def _numeric(frame, columns):
    result = frame.reindex(columns=columns).replace([np.inf, -np.inf], np.nan)
    return result.to_numpy(dtype=float)


def _point_fit(frame, target, columns):
    y = frame[f"actual_{target}"].to_numpy(dtype=float)
    frame = frame.loc[np.isfinite(y)]
    matrix = _numeric(frame, columns)
    fill = frame.reindex(columns=columns).replace([np.inf, -np.inf], np.nan).median().fillna(0).to_numpy(dtype=float)
    matrix = np.where(np.isfinite(matrix), matrix, fill)
    center, scale = matrix.mean(axis=0), matrix.std(axis=0)
    scale[scale == 0] = 1.
    model = Ridge(alpha=40.).fit((matrix - center) / scale, y[np.isfinite(y)])
    return {"columns": columns, "fill": fill.tolist(), "center": center.tolist(), "scale": scale.tolist(),
            "weights": model.coef_.tolist(), "intercept": float(model.intercept_)}


def _means(model, frame):
    value = _numeric(frame, model["columns"])
    filled = np.where(np.isfinite(value), value, model["fill"])
    return np.maximum(0., (filled - model["center"]) / model["scale"] @ model["weights"] + model["intercept"])


def _fit_recipe(fit, residuals, target, columns, family):
    model = _point_fit(fit, target, columns)
    estimates = _means(model, residuals)
    actual = residuals[f"actual_{target}"].to_numpy(dtype=float)
    known = np.isfinite(actual)
    errors = actual[known] - estimates[known]
    overdispersion = (np.sum(errors ** 2 - estimates[known]) / max(.01, np.sum(estimates[known] ** 2)))
    return model | {"family": family, "residuals": np.sort(errors).tolist() if family == "empirical" else [],
                    "dispersion": float(np.clip(overdispersion, 0., 2.)) if family == "negative_binomial" else 0.}


def project_distribution(recipe, frame):
    mean = _means(recipe, frame)
    family = recipe["family"]
    if family == "empirical":
        residuals = np.asarray(recipe["residuals"])
        extent = max(1, int(math.ceil(mean.max() + residuals.max() + 1)))
        cdf = np.searchsorted(residuals, np.arange(extent)[None, :] + .5 - mean[:, None]) / len(residuals)
    else:
        alpha = recipe["dispersion"]
        law = nbinom(1. / alpha, 1. / (1. + alpha * mean)) if alpha > 1e-5 else poisson(mean)
        extent = max(1, int(np.rint(law.ppf(1 - 1e-10).max())) + 1)
        cdf = law.cdf(np.arange(extent)[:, None]).T
    cdf[:, -1] = 1.
    mass = np.maximum(0., np.diff(cdf, axis=1, prepend=0.))
    return CountDistribution(mass / mass.sum(axis=1, keepdims=True))


def _sample_components(fit, residuals, test, *, n=512):
    """Sample shooting attempts and makes with common integer draws for derived categories."""
    rng = np.random.default_rng(46)
    fits = {target: _fit_recipe(fit, residuals, target, _columns(target, role=True), "negative_binomial")
            for target in ("fga", "fg3a", "fta", "oreb", "dreb", "ast")}
    draws = {}
    for target in ("fga", "fta", "oreb", "dreb", "ast"):
        recipe = fits[target]
        mu, alpha = _means(recipe, test)[:, None], recipe["dispersion"]
        if alpha > 1e-5:
            draws[target] = rng.negative_binomial(1. / alpha, 1. / (1. + alpha * mu), (len(test), n))
        else:
            draws[target] = rng.poisson(mu, (len(test), n))
    # Attempt mix is conditional on total FGA, so three-point attempts never exceed total attempts.
    three_point_share = np.divide(_means(fits["fg3a"], test), np.maximum(_means(fits["fga"], test), .01)).clip(0, 1)
    attempts = {"fta": draws["fta"], "fg3a": rng.binomial(draws["fga"], three_point_share[:, None])}
    attempts["fg2a"] = draws["fga"] - attempts["fg3a"]
    conversion = {}
    for attempt, make in (("fta", "ftm"), ("fg3a", "fg3m"), ("fg2a", "fg2m")):
        act = fit[f"actual_{attempt}"]
        made = fit[f"actual_{make}"]
        recent = test[f"mean_{attempt}_10"]
        recent_make = test[f"mean_{make}_10"]
        prior = (made.sum() + 1.) / (act.sum() + 2.)
        conversion[attempt] = ((recent_make.fillna(0.) * 10 + 35 * prior) /
                               (recent.fillna(0.) * 10 + 35)).to_numpy().clip(.001, .999)
    values = component_draws(attempts, conversion, oreb=draws["oreb"], dreb=draws["dreb"], assists=draws["ast"])
    return {name: CountDistribution.from_draws(values[name]) for name in COMPONENT_TARGETS}


def _split(frame, window):
    return frame.loc[frame.game_date.between(*window)].copy()


def _add_two_point(frame):
    return frame.assign(actual_fg2a=(frame.actual_fga - frame.actual_fg3a).clip(lower=0),
                        actual_fg2m=(frame.actual_fgm - frame.actual_fg3m).clip(lower=0),
                        mean_fg2a_10=(frame.mean_fga_10 - frame.mean_fg3a_10).clip(lower=0),
                        mean_fg2m_10=(frame.mean_fgm_10 - frame.mean_fg3m_10).clip(lower=0))


def prepare_frame(root, opportunity_rows=None, *, cutoff=None):
    cutoff = timestamp(cutoff or utc_now())
    archive = archival_features(root, cutoff)
    frame = archive.loc[archive.game_date.between(FIT[0], TEST[1]) & archive.games_prior.ge(MIN_PRIOR)].reset_index(drop=True)
    if opportunity_rows is None:
        from src.phase45.store import read_saved

        opportunity_rows, _ = read_saved(ParquetStore(root).view(), cutoff=cutoff)
    team = frame.team.map(TEAM_IDS | {"SAS": TEAM_IDS["SAN"]})
    profile = opportunity_profiles(opportunity_rows, frame[["game_date", "player_id"]].assign(team_id=team), strict=False)
    frame = pd.concat([frame, profile], axis=1).copy()
    model = fit_minute_quantiles(archive.loc[archive.game_date.lt(FIT[0])], TrainingConfig(threads=2))
    gradient = project_minute_quantiles(model, frame).minutes_median
    return _add_two_point(frame.assign(gradient_minutes_prior=gradient,
                                       blended_minutes_prior=.5 * (gradient + frame.mean_minutes_10)))


def _score_lines(model, rows, target, lines):
    observed = rows[f"actual_{target}"].to_numpy(dtype=float)
    point, lower, _, upper = model.summary()
    summary = {"projection": regression_metrics(observed, point, lower=lower, upper=upper), "thresholds": {}}
    for line in lines:
        comparisons = [(line, ">="), (line, "="), (line - .5, ">"), (line - .5, "<")]
        for threshold, direction in comparisons:
            outcome = {"=": np.equal, ">=": np.greater_equal, ">": np.greater, "<": np.less}[direction](observed, threshold)
            values = model.chance(threshold, direction)
            positive = values >= .5
            true_positive = (positive & outcome).sum()
            summary["thresholds"][f"{direction} {threshold:g}"] = probability_metrics(outcome, values) | {
                "precision": float(true_positive / positive.sum()) if positive.any() else None,
                "recall": float(true_positive / outcome.sum()) if outcome.any() else None,
            }
    return summary


def _paired(before, after, rows, target, lines):
    y = rows[f"actual_{target}"].to_numpy(dtype=float)
    differences = np.column_stack([(after.chance(line, ">=") - (y >= line)) ** 2 -
                                   (before.chance(line, ">=") - (y >= line)) ** 2 for line in lines]).mean(axis=1)
    return {"brier_change": float(differences.mean()), "paired_days_95": paired_day_bootstrap(rows.game_date, differences),
            "pooled_conditions_per_appearance": len(lines)}


def _calibrate(target, recipe, rows, lines, version):
    raw = project_distribution(recipe, rows)
    p = np.concatenate([raw.chance(line, ">=") for line in lines])
    measured = rows[f"actual_{target}"].to_numpy(dtype=float)
    y = np.concatenate([measured >= line for line in lines])
    dates = np.tile(rows.game_date.to_numpy(), len(lines))
    return fit_calibrator("platt", p, y, dates, model_version=version)


def benchmark(frame):
    """Select a family on earlier dates, calibrate on disjoint observations and compare later tests."""
    started = perf_counter()
    groups = {name: _split(frame, window) for name, window in
              (("fit", FIT), ("residuals", RESIDUALS), ("select", SELECT), ("calibration", CALIBRATE), ("test", TEST))}
    if min(map(len, groups.values())) < 200:
        raise ValueError("The player distribution benchmark needs five distinct, sufficiently supported periods")
    report, eligible = {}, {}
    with threadpool_limits(limits=2):
        grouped_components = _sample_components(groups["fit"], groups["residuals"], groups["test"])
        for target, primary in (PRIMARY | {"fg2a": 6, "fg2m": 4}).items():
            fit, residuals, select, calibration, test = (
                rows.loc[rows[f"actual_{target}"].notna()] for rows in groups.values())
            if min(map(len, (fit, residuals, select, calibration, test))) < 200:
                continue
            options = {
                "box_empirical": (_columns(target), "empirical"),
                "roles_empirical": (_columns(target, role=True), "empirical"),
                "count_poisson": (_columns(target, role=True), "poisson"),
                "count_negative_binomial": (_columns(target, role=True), "negative_binomial"),
            }
            models = {name: _fit_recipe(fit, residuals, target, columns, family)
                      for name, (columns, family) in options.items()}
            nominal = tuple(sorted({*LINES[target], primary}))
            # Select a family on the development interval before consulting later
            # calibration outcomes. Retain only supported calibration lines for release.
            selection_lines = tuple(line for line in nominal if
                                    min(select[f"actual_{target}"].ge(line).sum(),
                                        select[f"actual_{target}"].lt(line).sum()) >= MIN_EVENTS)
            supported_lines = tuple(line for line in selection_lines if
                                    min(calibration[f"actual_{target}"].ge(line).sum(),
                                        calibration[f"actual_{target}"].lt(line).sum()) >= MIN_EVENTS)
            if primary not in supported_lines:
                continue
            raw_box = project_distribution(models["box_empirical"], test)
            select_box = project_distribution(models["box_empirical"], select)
            choices = {name: project_distribution(recipe, select) for name, recipe in models.items()}
            ranking = {name: _paired(select_box, distribution, select, target, selection_lines)["brier_change"]
                       for name, distribution in choices.items()}
            choice = min(ranking, key=ranking.get)
            model = models[choice]
            version = f"{RECIPE}:{target}:{choice}"
            calibration_map = _calibrate(target, model, calibration, supported_lines, version)
            raw = project_distribution(model, test)
            calibrated = raw.calibrated(calibration_map, test.game_date, version)
            comparisons = {name: _score_lines(project_distribution(spec, test), test, target, nominal)
                           for name, spec in models.items()}
            comparisons["calibrated_choice"] = _score_lines(calibrated, test, target, nominal)
            if target in grouped_components and test.index.equals(groups["test"].index):
                comparisons["joint_components"] = _score_lines(grouped_components[target], test, target, nominal)
            minutes = {}
            for name in ("gradient_minutes_prior", "blended_minutes_prior"):
                spec = _fit_recipe(fit, residuals, target, _columns(target, role=True, minutes=name), "empirical")
                candidate = project_distribution(spec, test)
                ref = project_distribution(models["roles_empirical"], test)
                minutes[name] = _score_lines(candidate, test, target, (primary,)) | _paired(ref, candidate, test, target, (primary,))
            opportunity = None
            if target in OPPORTUNITIES:
                parts = [rows.loc[rows.opportunity_games.ge(5) & rows.opportunity_minutes.ge(50)]
                         for rows in (fit, residuals, test)]
                if min(map(len, parts)) >= 150:
                    left, gaps, held = parts
                    reference = _fit_recipe(left, gaps, target, _columns(target, role=True), "empirical")
                    more = _fit_recipe(left, gaps, target, _columns(target, role=True, opportunity=True), "empirical")
                    before, after = (project_distribution(candidate, held) for candidate in (reference, more))
                    opportunity = {"test_rows": len(held), **_paired(before, after, held, target, (primary,))}
            comparison = _paired(raw_box, calibrated, test, target, supported_lines)
            line_checks = {}
            for line in supported_lines:
                earlier = _paired(select_box, choices[choice], select, target, (line,))["brier_change"]
                held = _paired(raw_box, calibrated, test, target, (line,))
                positive = int(test[f"actual_{target}"].ge(line).sum())
                cal_positive = int(calibration[f"actual_{target}"].ge(line).sum())
                line_checks[str(line)] = {"selection_brier_change": earlier, "historical_holdout": held,
                                         "calibration_events": cal_positive, "calibration_non_events": len(calibration) - cal_positive,
                                         "test_events": positive, "test_non_events": len(test) - positive}
            capture_lines = [line for line in supported_lines if
                             line_checks[str(line)]["selection_brier_change"] < 0 and
                             line_checks[str(line)]["historical_holdout"]["brier_change"] <= 0 and
                             min(line_checks[str(line)]["test_events"], line_checks[str(line)]["test_non_events"]) >= MIN_EVENTS]
            interval = comparison["paired_days_95"]
            qualified = (choice != "box_empirical" and len(test) >= MIN_TEST_ROWS and test.game_date.nunique() >= MIN_DATES
                         and interval["upper"] is not None and interval["upper"] < 0.
                         and comparison["brier_change"] <= -MIN_BRIER_CHANGE and bool(capture_lines))
            capture_supported = target not in {"fg2a", "fg2m"}
            gate = ("passed_for_shadow_only" if capture_supported else "research_only_target_scope") if qualified else (
                "insufficient_historical_comparative_evidence")
            details = {"historical_gate": gate,
                       "selected_earlier": choice, "selection_brier_vs_box": ranking, "primary_threshold": primary,
                       "tested_thresholds": list(nominal), "eligible_thresholds": list(supported_lines),
                       "threshold_checks": line_checks, "shadow_thresholds": capture_lines if qualified and capture_supported else [],
                       "fit_rows": len(fit), "calibration_rows": len(calibration), "test_rows": len(test),
                       "test_dates": int(test.game_date.nunique()), "comparisons": comparisons, "minutes": minutes,
                       "opportunity_ablation": opportunity, "paired_against_box": comparison,
                       "calibration_change": _paired(raw, calibrated, test, target, supported_lines)}
            report[target] = details
            if qualified and capture_supported:
                eligible[target] = {"model": model, "comparator": models["box_empirical"], "version_key": version,
                                    "calibration": asdict(calibration_map), "thresholds": capture_lines,
                                    "historical": {key: details[key] for key in ("selected_earlier", "test_rows", "test_dates",
                                                                                "paired_against_box", "primary_threshold",
                                                                                "threshold_checks")}}
    return {"recipe": RECIPE, "scope": "Earlier archival appearances with later event-date inputs. Live shadow capture uses actual receipts.",
            "windows": {"fit": FIT, "residuals": RESIDUALS, "selection": SELECT, "calibration": CALIBRATE, "holdout": TEST},
            "release_status": "shadow_candidates_only", "categories": report, "shadow_categories": sorted(eligible),
            "elapsed_seconds": perf_counter() - started, "cpu_threads": 2}, eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--opportunities", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, help="Private local candidate bundle pending explicit shadow staging")
    args = parser.parse_args()
    opportunity_rows = pd.read_parquet(args.opportunities) if args.opportunities else None
    with threadpool_limits(limits=2):
        frame = prepare_frame(args.root, opportunity_rows)
        report, candidates = benchmark(frame)
    atomic_bytes(args.output, json.dumps(report, allow_nan=False, ensure_ascii=False).encode())
    if args.candidates:
        atomic_bytes(args.candidates, json.dumps(candidates, allow_nan=False, ensure_ascii=False).encode())
    print(json.dumps({"report": str(args.output), "shadow_categories": report["shadow_categories"],
                      "elapsed_seconds": report["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
