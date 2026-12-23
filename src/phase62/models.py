"""Chronological research comparison of player classifiers, ensembles and calibration."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import TrainingConfig, TrainingUnavailable, _estimator, _package, probability_metrics
from src.phase61.benchmark import END, KEY, SPLIT, START, THRESHOLDS, _archive


RECIPE = "phase62-expanding-classification-v1"
THRESHOLD = dict(THRESHOLDS) | {"pts_reb_ast": 28}
ORIGINAL_APPROACHES = ("selected", "logistic", "forest", "boosting", "tree", "mlp", "historical_hit_rate")
OPTIONAL_APPROACHES = {
    "xgboost": {"n_estimators": 80, "max_depth": 4, "learning_rate": .06, "subsample": .8},
    "lightgbm": {"n_estimators": 80, "num_leaves": 18, "learning_rate": .06},
    "catboost": {"iterations": 80, "depth": 4, "learning_rate": .06},
}
CALIBRATION = ("sigmoid", "isotonic")


def date_folds(frame, first_holdout, *, folds=3, min_fit_dates=15, calibration_dates=12, weighting_dates=12):
    """Return disjoint expanding-fit, weighting, calibration and untouched test masks."""
    if min(folds, min_fit_dates, calibration_dates, weighting_dates) < 1:
        raise ValueError("Walk-forward date floors must be positive")
    days = pd.to_datetime(frame["game_date"], errors="raise").dt.normalize()
    ordered = pd.Index(days.dropna().unique()).sort_values()
    held = ordered[ordered >= pd.Timestamp(first_holdout)]
    for test in np.array_split(held, folds):
        if test.empty:
            continue
        early = ordered[ordered < test[0]]
        if len(early) < min_fit_dates + calibration_dates + weighting_dates:
            continue
        calibrate = early[-calibration_dates:]
        weight = early[-(calibration_dates + weighting_dates):-calibration_dates]
        fit = early[:-(calibration_dates + weighting_dates)]
        yield {name: days.isin(group).to_numpy() for name, group in
               (("fit", fit), ("weights", weight), ("calibration", calibrate), ("test", test))}


def _model_factories():
    config = TrainingConfig(seed=62, threads=1)
    models = {
        "rolling_regularized_logistic": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                                                StandardScaler(),
                                                                LogisticRegression(C=.25, max_iter=300, random_state=62)),
        "rolling_random_forest": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                                        RandomForestClassifier(n_estimators=64, max_depth=9,
                                                                               min_samples_leaf=18, n_jobs=1,
                                                                               max_features=.65, random_state=62)),
        "rolling_gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15,
                                                                             min_samples_leaf=35, learning_rate=.06,
                                                                             l2_regularization=2, random_state=62,
                                                                             early_stopping=False),
    }
    skipped = {}
    for name, params in OPTIONAL_APPROACHES.items():
        try:
            _package(name)
        except TrainingUnavailable:
            skipped[name] = "Optional native package is not importable in this environment"
        else:
            models[f"rolling_{name}"] = lambda name=name, params=params: _estimator(name, "classification", params, config)
    return models, skipped


def optimal_weights(probabilities, outcome):
    """Fit a convex combination on an earlier, separately identified date block."""
    matrix, actual = np.asarray(probabilities, dtype=float), np.asarray(outcome, dtype=float)
    initial = np.ones(matrix.shape[1], dtype=float) / matrix.shape[1]
    estimate = minimize(lambda weights: np.mean((matrix @ weights - actual) ** 2), initial,
                        jac=lambda weights: 2 * (matrix @ weights - actual) @ matrix / len(actual),
                        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1},
                        bounds=[(0., 1.)] * len(initial), method="SLSQP", options={"ftol": 1e-10, "maxiter": 100})
    if not estimate.success:
        return initial
    candidate = np.clip(estimate.x, 0, 1)
    return candidate / candidate.sum()


def _logit(prob):
    clipped = np.clip(prob, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def predict_calibration(training, outcomes, test, method):
    train, actual, held = [np.asarray(values) for values in (training, outcomes, test)]
    if len(train) < 150 or np.unique(actual).size != 2 or np.ptp(train) < 1e-7:
        return np.full(len(held), np.nan)
    if method == "sigmoid":
        return LogisticRegression(C=10., max_iter=200).fit(_logit(train), actual).predict_proba(_logit(held))[:, 1]
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=.0001, y_max=.9999).fit(train, actual).predict(held)
    raise ValueError("Unknown calibration method")


def _metric(rows, method, reference):
    selected = rows.dropna(subset=[method])
    if selected.empty:
        return {"n": 0}
    result = probability_metrics(selected.actual, selected[method])
    y = selected.actual.to_numpy()
    prob = selected[method].to_numpy()
    positive = prob >= .5
    true = (positive & (y == 1)).sum()
    result.update(precision=float(true / positive.sum()) if positive.any() else None,
                  recall=float(true / (y == 1).sum()) if (y == 1).any() else None,
                  dates=int(selected.game_date.nunique()))
    for bucket in result["reliability"]:
        mask = (prob >= bucket["lower"]) & ((prob < bucket["upper"]) | (bucket["upper"] == 1.))
        interval = paired_day_bootstrap(selected.game_date.to_numpy()[mask], y[mask])
        bucket.update(observed_rate_day_interval=[interval["lower"], interval["upper"]],
                      dates=int(selected.loc[mask, "game_date"].nunique()))
    matched = selected.dropna(subset=[reference])
    if not matched.empty:
        delta = (matched[method] - matched.actual)**2 - (matched[reference] - matched.actual)**2
        interval = paired_day_bootstrap(matched.game_date, delta.to_numpy())
        result.update(paired_reference=reference, paired_rows=len(matched), brier_delta=float(delta.mean()),
                      paired_day_interval=[interval["lower"], interval["upper"]])
    return result


def _forecast_report(rows, reference):
    metrics = {column: _metric(rows, column, reference) for column in rows if column not in {"game_date", "actual"}}
    complete = {key: item for key, item in metrics.items() if item["n"] == len(rows) and item["n"]}
    rank = sorted(complete, key=lambda key: (complete[key]["brier"], key))
    return {"rows": len(rows), "dates": int(rows.game_date.nunique()), "approaches": metrics,
            "lowest_observed_brier": rank[0] if rank else None}


def _fields(frame, groups, target):
    stats = tuple(dict.fromkeys((target, "pts", "reb", "ast", "minutes")))
    fields = [
        "home", "games_prior", *(f"mean_{stat}_{window}" for stat in stats for window in (3, 10, 20)),
        *(f"season_{stat}" for stat in stats), *(f"hit_{stat}_10" for stat in stats),
        *(field for family in groups.values() for field in family),
    ]
    return [field for field in dict.fromkeys(fields) if field in frame and pd.api.types.is_numeric_dtype(frame[field])]


def _date_span(frame):
    return {"rows": len(frame), "dates": int(frame.game_date.nunique()),
            "first": pd.Timestamp(frame.game_date.min()).date().isoformat(),
            "last": pd.Timestamp(frame.game_date.max()).date().isoformat()}


def historical_trials(frame, groups, predictions, *, first_holdout, folds=3, models=None):
    if frame.empty:
        return {}
    factories = models or _model_factories()[0]
    result = {}
    for market, line in THRESHOLD.items():
        rows = frame.dropna(subset=[f"actual_{market}"]).copy()
        rows["actual"] = rows[f"actual_{market}"].ge(line).astype(int)
        fields = _fields(rows, groups, market)
        frozen = Path(predictions) / f"{market}.parquet"
        names = []
        if frozen.is_file():
            saved = pd.read_parquet(frozen, columns=[*KEY, "outcome", *ORIGINAL_APPROACHES])
            names = [f"frozen_{name}" for name in ORIGINAL_APPROACHES]
            saved = saved.rename(columns=dict(zip(ORIGINAL_APPROACHES, names, strict=True)))
            rows = rows.merge(saved, on=KEY, how="inner", validate="1:1")
            if not rows.actual.eq(rows.outcome).all():
                raise ValueError(f"Verified labels differ from the frozen {market} reference on matched games")
        if rows.duplicated(KEY).any():
            raise ValueError(f"Duplicate player-games in chronological {market} evaluation")
        slices, details = [], []
        for fold in date_folds(rows, first_holdout, folds=folds):
            split = {name: rows.loc[mask] for name, mask in fold.items()}
            train = split["fit"]
            if train.actual.nunique() < 2:
                continue
            use = [field for field in fields if train[field].notna().any()]
            p = {name: cut[names].copy() for name, cut in split.items() if name != "fit"}
            for name, factory in factories.items():
                fitted = factory().fit(train[use], train.actual)
                for phase, predicted in p.items():
                    predicted[name] = fitted.predict_proba(split[phase][use])[:, 1]
            for phase, predicted in p.items():
                predicted["historical_training_rate"] = float(train.actual.mean())
            members = list(factories)
            weights = optimal_weights(p["weights"][members], split["weights"].actual)
            for predicted in p.values():
                predicted["equal_rolling_ensemble"] = predicted[members].mean(axis=1)
                predicted["weighted_rolling_ensemble"] = predicted[members].to_numpy() @ weights
            calibrated = ["weighted_rolling_ensemble", *[name for name in ("frozen_selected",) if name in names]]
            for key in calibrated:
                valid = p["calibration"][key].notna()
                for method in CALIBRATION:
                    p["test"][f"{key}_{method}"] = predict_calibration(
                        p["calibration"].loc[valid, key], split["calibration"].loc[valid, "actual"], p["test"][key], method)
            slices.append(p["test"].join(split["test"][["game_date", "actual"]]))
            details.append({name: _date_span(cut) for name, cut in split.items()}
                           | {"weights": dict(zip(members, weights.tolist(), strict=True))})
        if not slices:
            result[market] = {"status": "insufficient_samples", "threshold_gte": line}
            continue
        held = pd.concat(slices, ignore_index=True)
        reference = "frozen_selected" if "frozen_selected" in names else "historical_training_rate"
        result[market] = {"status": "historical_only", "threshold_gte": line, "features": fields, "folds": details,
                          "market_reference": reference, **_forecast_report(held, reference)}
    return result


def shrink_missing(probability, missing, *, weight=.75):
    """Shrink uncertain forecasts toward 50% uniformly; the held-out set estimates skill."""
    probability = np.asarray(probability, dtype=float)
    return np.where(missing, .5 + weight * (probability - .5), probability)


def _locked_rows(path, at):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return pd.read_sql_query("""
            WITH valid AS (
              SELECT g.game_id,g.game_date,p.player_id,p.target,p.probability,e.outcome AS actual,
                     p.model_version,b.evaluated_at,s.created_at,pl.availability,
                     json_extract(pl.player, '$.context_features.lineup_status') AS lineup,
                     ROW_NUMBER() OVER (PARTITION BY g.game_id,p.player_id,p.target
                                        ORDER BY julianday(b.evaluated_at) DESC,b.id DESC,p.id DESC) AS latest
                FROM games g JOIN snapshots s ON s.id=g.official_snapshot_id
                JOIN predictions p ON p.payload_id=s.payload_id
                JOIN players pl ON pl.payload_id=p.payload_id AND pl.player_id=p.player_id
                JOIN evaluation_batches b ON b.game_id=g.game_id
                JOIN evaluations e ON e.batch_id=b.id AND e.prediction_id=p.id
               WHERE g.game_id LIKE '002%' AND p.kind='model' AND p.comparison='>='
                 AND ((p.target='pts' AND p.threshold=20) OR (p.target='reb' AND p.threshold=5)
                      OR (p.target='ast' AND p.threshold=3))
                 AND s.stage='final' AND julianday(s.created_at)<julianday(s.scheduled_tipoff_at)
                 AND julianday(s.cutoff_at)<=julianday(s.created_at)
                 AND (g.actual_tipoff_at IS NULL OR julianday(s.created_at)<julianday(g.actual_tipoff_at))
                 AND julianday(b.evaluated_at)>julianday(s.created_at) AND julianday(b.evaluated_at)<=julianday(?)
                 AND e.status='evaluated' AND e.outcome IN (0,1) AND p.probability BETWEEN 0 AND 1
            ) SELECT * FROM valid WHERE latest=1
        """, db, params=(at.isoformat(),))


def locked_replay(path, at):
    if not path.is_file():
        return {"status": "no_prediction_ledger", "new_prospective_candidate_outcomes": 0}
    saved = _locked_rows(path, at)
    days = sorted(saved.game_date.unique())
    if len(days) < 12:
        return {"status": "insufficient_dates", "forecast_dates": len(days), "new_prospective_candidate_outcomes": 0}
    start = days[max(8, int(.55 * len(days)))]
    result = {}
    for market, rows in saved.groupby("target", sort=True):
        rows = rows.assign(
            created_at=pd.to_datetime(rows.created_at, format="mixed", utc=True),
            evaluated_at=pd.to_datetime(rows.evaluated_at, format="mixed", utc=True),
            missing_context=~rows.availability.isin(("confirmed_available", "confirmed_unavailable"))
            | ~rows.lineup.isin(("projected", "confirmed")),
        )
        scores, details = [], []
        for fold in date_folds(rows, start, folds=2, min_fit_dates=2, calibration_dates=5, weighting_dates=1):
            held = rows.loc[fold["test"]].copy()
            earlier = rows.loc[fold["calibration"] & rows.evaluated_at.lt(held.created_at.min())]
            p = held.probability.to_numpy()
            observed = held[["game_date", "actual", "missing_context"]].assign(
                production=p, production_fixed_uncertainty_shrink=shrink_missing(p, held.missing_context))
            for method in CALIBRATION:
                observed[f"production_{method}"] = predict_calibration(earlier.probability, earlier.actual, p, method)
            scores.append(observed)
            details.append({"test": _date_span(held), "calibration_rows_known_before_first_forecast": len(earlier)})
        if not scores:
            continue
        aligned = pd.concat(scores, ignore_index=True)
        missing = aligned.pop("missing_context")
        result[market] = _forecast_report(aligned, "production") | {
            "folds": details, "captured_games": int(rows.game_id.nunique()),
            "production_model_versions": sorted(rows.model_version.dropna().unique().tolist()),
            "missing_context_rows": int(missing.sum()),
            "missing_context_only": _forecast_report(aligned.loc[missing], "production"),
        }
    return {"status": "replay_of_locked_production_only", "holdout_from": str(start),
            "new_prospective_candidate_outcomes": 0,
            "uncertainty_shrinkage": "75% of the original distance from 0.5 when lineup or authoritative availability was unconfirmed",
            "markets": result}


def benchmark(root, *, predictions="results/predictions", start=START, split=SPLIT, end=END, now=None, folds=3):
    at = timestamp(now or utc_now())
    if not pd.Timestamp(start) < pd.Timestamp(split) <= pd.Timestamp(end):
        raise ValueError("Use an ordered historical start, holdout start and end")
    started = perf_counter()
    models, unavailable = _model_factories()
    with threadpool_limits(limits=1):
        frame, groups, minutes_folds, coverage = _archive(ParquetStore(root).view(), at, start, split, end)
        history = historical_trials(frame, groups, predictions, first_holdout=split, folds=folds, models=models)
        locked = locked_replay(Path(root) / "predictions.sqlite3", at)
    return {
        "recipe": RECIPE, "evaluated_at": at.isoformat(), "external_requests": 0, "promotion": "research_only",
        "historical_window": {"start": start, "holdout_from": split, "end": end}, "historical": history,
        "locked_publication_replay": locked, "unavailable_approaches": unavailable, "archive_coverage": coverage,
        "projected_minutes_fit_folds": minutes_folds, "runtime_seconds": perf_counter() - started,
        "scope": "One fixed >= line per market, conditional on playing. No production candidate was published by this benchmark.",
        "timing": "Historical views use earlier game dates with historical backfills. Locked replay uses actual saved pregame probabilities."
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folds", type=int, default=3)
    args = parser.parse_args(argv)
    report = benchmark(args.root, predictions=args.predictions, folds=args.folds)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        atomic_bytes(args.output, output.encode())
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
