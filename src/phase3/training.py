"""Bounded CPU training, chronological evaluation, and model adapters."""
from dataclasses import asdict, dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from itertools import product
from pathlib import Path
import platform
from time import monotonic

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor, VotingClassifier, VotingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, log_loss, mean_absolute_error,
                             median_absolute_error, r2_score, roc_auc_score, root_mean_squared_error)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from src.phase1.storage import utc_now
from src.phase3.dataset import (ADVANCED, BASELINE_STATS, CONTEXT_FEATURES, FEATURE_COLUMNS, FEATURE_SCHEMA, HIT_TARGETS,
                                TrainingDataset, select_features)
from src.preprocess import TARGETS
from src.upcoming import load_options

SUPPORTED_TARGETS = BASELINE_STATS
FAMILIES = ("logistic", "ridge", "tree", "forest", "gradient", "hist_gradient", "mlp", "extra_trees", "ensemble",
            "quantile", "xgboost", "lightgbm", "catboost")
OPTIONAL = {
    "xgboost": ("XGBClassifier", "XGBRegressor"),
    "lightgbm": ("LGBMClassifier", "LGBMRegressor"),
    "catboost": ("CatBoostClassifier", "CatBoostRegressor"),
}
EPSILON = 1e-6
BOUNDED_REGRESSION = {"double_double", "triple_double", "ft_pct"}


class TrainingUnavailable(ValueError):
    """Reliable data or a requested optional dependency is unavailable."""


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    threads: int = 2
    max_train_rows: int = 25_000
    min_fit_rows: int = 50
    min_eval_rows: int = 20
    search_trials: int = 1
    train_seasons: int | None = None
    recency_half_life_days: int | None = None
    train_fraction: float = .60
    calibration_fraction: float = .12
    validation_fraction: float = .13
    holdout_from: str | None = None
    selection_from: str | None = None
    calibration_dates: int | None = None
    max_seconds: float = 60.
    min_calibration_rows: int = 100
    min_context_rows: int = 100
    interval_coverage: float = .80
    importance_repeats: int = 0
    minutes_folds: int = 3

    def __post_init__(self):
        fractions = self.train_fraction, self.calibration_fraction, self.validation_fraction
        if not (all(0 < fraction < 1 for fraction in fractions) and sum(fractions) < 1):
            raise ValueError("Each chronological partition needs a positive allocation")
        if (min(self.threads, self.max_train_rows, self.min_fit_rows, self.min_eval_rows, self.search_trials,
                self.minutes_folds, self.min_calibration_rows, self.min_context_rows) < 1
                or not np.isfinite(self.max_seconds) or self.max_seconds <= 0
                or not 0 < self.interval_coverage < 1
                or self.calibration_dates is not None and self.calibration_dates < 1
                or self.train_seasons is not None and self.train_seasons < 1
                or self.recency_half_life_days is not None and self.recency_half_life_days < 1):
            raise ValueError("Invalid training budget or minimum sample")


@dataclass
class FitResult:
    bundle: dict
    manifest: dict
    sample: pd.DataFrame
    validation: pd.DataFrame
    test: dict


def _package(name):
    try:
        return import_module(name)
    except Exception as error:
        # Optional native packages can raise their own loader errors on import.
        raise TrainingUnavailable(f"Optional dependency {name} is unavailable: {error}") from error


def model_registry():
    """Report successfully importable package versions and supported task types."""
    rows = []
    for algorithm in FAMILIES:
        tasks = (["classification"] if algorithm == "logistic" else ["regression"] if algorithm in {"ridge", "quantile"}
                 else ["classification", "regression"])
        release, error = sklearn.__version__, None
        if algorithm in OPTIONAL:
            try:
                package = _package(algorithm)
                release = package.__version__
            except TrainingUnavailable as exc:
                release, error = None, str(exc)
        rows.append(dict(algorithm=algorithm, tasks=tasks, available=error is None, version=release, reason=error))
    return rows


def chronological_split(dates, config=TrainingConfig()):
    """Keep whole calendar dates in fit, calibration, selection, and final test."""
    dates = pd.to_datetime(dates).dt.normalize()
    unique = pd.Index(dates.dropna().unique()).sort_values()
    fractions = np.cumsum([config.train_fraction, config.calibration_fraction, config.validation_fraction])
    if config.selection_from:
        selection = unique[unique >= pd.Timestamp(config.selection_from)]
        early = unique[unique < pd.Timestamp(config.selection_from)]
        fit_boundary = (len(early) - config.calibration_dates if config.calibration_dates is not None
                        else int(len(early) * config.train_fraction / fractions[1]))
        if fit_boundary < 1:
            raise TrainingUnavailable("Insufficient observed dates before calibration")
        if config.holdout_from:
            holdout = pd.Timestamp(config.holdout_from)
            validate, test = selection[selection < holdout], selection[selection >= holdout]
        else:
            eval_boundary = int(len(selection) * config.validation_fraction / (1 - fractions[1]))
            validate, test = selection[:eval_boundary], selection[eval_boundary:]
        segments = [early[:fit_boundary], early[fit_boundary:], validate, test]
    elif config.holdout_from:
        development = unique[unique < pd.Timestamp(config.holdout_from)]
        test = unique[unique >= pd.Timestamp(config.holdout_from)]
        bounds = [int(len(development) * fraction / fractions[-1]) for fraction in fractions[:2]]
        segments = [development[:bounds[0]], development[bounds[0]:bounds[1]], development[bounds[1]:], test]
    else:
        bounds = [int(len(unique) * fraction) for fraction in fractions]
        segments = [unique[:bounds[0]], unique[bounds[0]:bounds[1]], unique[bounds[1]:bounds[2]], unique[bounds[2]:]]
    if any(segment.empty for segment in segments):
        raise TrainingUnavailable("Need four disjoint chronological date partitions")
    return tuple(np.flatnonzero(dates.isin(segment).to_numpy()) for segment in segments)


def walk_forward(dates, folds=3):
    """Yield index positions whose training dates are strictly before forecast dates."""
    if folds < 1:
        raise ValueError("One or more folds are required")
    days = pd.to_datetime(dates).dt.normalize()
    unique = pd.Index(days.dropna().unique()).sort_values()
    if len(unique) < 2:
        return
    chunks = np.array_split(unique, min(folds + 1, len(unique)))
    for index, chunk in enumerate(chunks[1:], start=1):
        yield (np.flatnonzero(days.lt(chunk[0]).to_numpy()), np.flatnonzero(days.isin(chunk).to_numpy()))


def _params(algorithm, config):
    rng = np.random.default_rng(config.seed)
    options = {
        "logistic": {"C": (.05, .2, 1., 4.)}, "ridge": {"alpha": (.5, 3., 15., 50.)},
        "tree": {"max_depth": (4, 7, 10), "min_samples_leaf": (25, 50, 100)},
        "forest": {"n_estimators": (32, 56, 80), "max_depth": (8, 12), "max_features": (.4, .7, 1.)},
        "extra_trees": {"n_estimators": (32, 56, 80), "max_depth": (8, 12), "max_features": (.4, .7, 1.)},
        "gradient": {"n_estimators": (40, 70, 100), "max_depth": (2, 3, 4), "learning_rate": (.04, .08), "subsample": (.75, 1.)},
        "hist_gradient": {"max_iter": (55, 80, 110), "max_leaf_nodes": (12, 18, 25),
                          "learning_rate": (.045, .075, .1), "l2_regularization": (1., 4.)},
        "mlp": {"hidden_layer_sizes": ((24,), (32, 12)), "alpha": (.01, .05), "learning_rate_init": (.001, .003)},
        "xgboost": {"n_estimators": (60, 100, 140), "max_depth": (3, 5), "learning_rate": (.04, .08),
                    "subsample": (.7, 1.), "colsample_bytree": (.7, 1.), "reg_lambda": (1., 4.)},
        "lightgbm": {"n_estimators": (60, 100, 140), "num_leaves": (14, 24), "learning_rate": (.04, .08),
                     "subsample": (.75, 1.), "colsample_bytree": (.7, 1.), "reg_lambda": (1., 4.)},
        "catboost": {"iterations": (60, 100, 140), "depth": (4, 6), "learning_rate": (.04, .08), "l2_leaf_reg": (2., 6.)},
        "quantile": {"n_estimators": (35, 60, 90), "max_depth": (2, 3), "learning_rate": (.04, .08)},
        "ensemble": {"weights": ((1, 1), (1, 2), (2, 1))},
    }[algorithm]
    combinations = list(product(*options.values()))
    trials = min(config.search_trials, len(combinations))
    selected = [0, *rng.choice(np.arange(1, len(combinations)), size=trials - 1, replace=False)]
    return [dict(zip(options, combinations[index], strict=True)) for index in selected]


def _estimator(algorithm, task, parameters, config):
    classification = task == "classification"
    if algorithm in OPTIONAL:
        package = _package(algorithm)
        estimator = getattr(package, OPTIONAL[algorithm][not classification])
        extra = {
            "xgboost": dict(random_state=config.seed, n_jobs=config.threads, tree_method="hist", device="cpu"),
            "lightgbm": dict(random_state=config.seed, n_jobs=config.threads, verbosity=-1, subsample_freq=1),
            "catboost": dict(random_seed=config.seed, thread_count=config.threads, verbose=False, allow_writing_files=False),
        }[algorithm]
        return estimator(**(extra | parameters))
    if algorithm in {"logistic", "ridge", "quantile"}:
        if algorithm == "logistic" and classification:
            return LogisticRegression(max_iter=250, random_state=config.seed, **parameters)
        if algorithm == "ridge" and not classification:
            return Ridge(**parameters)
        if algorithm == "quantile" and not classification:
            return GradientBoostingRegressor(loss="quantile", alpha=.5, random_state=config.seed, **parameters)
        raise TrainingUnavailable(f"{algorithm} does not support {task}")
    if algorithm == "ensemble":
        members = [("linear", _estimator("logistic" if classification else "ridge", task, {}, config)),
                   ("trees", _estimator("hist_gradient", task, {"max_iter": 50}, config))]
        vote = VotingClassifier if classification else VotingRegressor
        return vote(members, n_jobs=1, **parameters, **({"voting": "soft"} if classification else {}))
    families = {
        "tree": (DecisionTreeClassifier, DecisionTreeRegressor, {}),
        "forest": (RandomForestClassifier, RandomForestRegressor, {"n_jobs": config.threads, "min_samples_leaf": 20}),
        "extra_trees": (ExtraTreesClassifier, ExtraTreesRegressor, {"n_jobs": config.threads, "min_samples_leaf": 18}),
        "gradient": (GradientBoostingClassifier, GradientBoostingRegressor, {}),
        "hist_gradient": (HistGradientBoostingClassifier, HistGradientBoostingRegressor, {"early_stopping": False}),
        "mlp": (MLPClassifier, MLPRegressor, {"max_iter": 85, "early_stopping": False}),
    }
    classifier, regressor, extra = families[algorithm]
    return (classifier if classification else regressor)(random_state=config.seed, **(extra | parameters))


def _pipeline(algorithm, task, columns, params, config):
    categorical = [name for name in columns if name == "opponent"]
    numeric = [name for name in columns if name not in categorical]
    numeric_steps = [SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)]
    if algorithm in {"logistic", "ridge", "mlp", "ensemble"}:
        numeric_steps.append(StandardScaler())
    transforms = [("numeric", make_pipeline(*numeric_steps), numeric)]
    if categorical:
        transforms.append(("category", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical))
    return make_pipeline(ColumnTransformer(transforms), _estimator(algorithm, task, params, config))


def _matrix(frame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Incompatible feature schema; missing {sorted(missing)}")
    result = frame.loc[:, list(columns)].copy()
    if "opponent" in result:
        result["opponent"] = result.opponent.astype(object).where(result.opponent.notna(), "unknown")
    return result


def _score_prediction(estimator, frame, task):
    if task == "regression":
        return np.maximum(0, estimator.predict(frame))
    if list(estimator.classes_) != [0, 1]:
        raise ValueError("Expected binary classes ordered [0, 1]")
    values = np.asarray(estimator.predict_proba(frame))[:, 1]
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Estimator produced invalid probabilities")
    return values


def _logit(values):
    probability = np.clip(values, EPSILON, 1 - EPSILON)
    return np.log(probability / (1 - probability)).reshape(-1, 1)


def _calibrated(calibrator, kind, values):
    if kind == "sigmoid":
        return calibrator.predict_proba(_logit(values))[:, 1]
    if kind == "isotonic":
        return calibrator.predict(values)
    return values


def predict_bundle(bundle, frame, *, raw=False):
    """Validate and score the recorded model schema in its original column order."""
    features = _matrix(frame, bundle["feature_columns"])
    if minute_model := bundle.get("minutes_estimator"):
        features["projected_minutes"] = _score_prediction(
            minute_model, features.loc[:, bundle["minutes_columns"]], "regression")
    score = _score_prediction(bundle["estimator"], features, bundle["task"])
    if bundle["task"] == "regression" and bundle.get("target") in BOUNDED_REGRESSION:
        score = np.minimum(1., score)
    if bundle["task"] == "classification" and not raw:
        score = _calibrated(bundle.get("calibrator"), bundle.get("calibration", "raw"), score)
    if not np.isfinite(score).all() or (bundle["task"] == "classification" and ((score < 0).any() or (score > 1).any())):
        raise ValueError("Model produced invalid predictions")
    return score


def projection(bundle, frame):
    """Return expected and calibrated residual-based conditional interval arrays."""
    if bundle["task"] != "regression":
        raise ValueError("A projection requires a regression artifact")
    expected = predict_bundle(bundle, frame)
    residuals = bundle.get("residual_quantiles")
    if residuals is None:
        return {"expected": expected, "lower": None, "median": None, "upper": None}
    lower, median, upper = (np.maximum(expected + residuals[name], 0.) for name in ("lower", "median", "upper"))
    if bundle.get("target") in BOUNDED_REGRESSION:
        lower, median, upper = (np.minimum(1., values) for values in (lower, median, upper))
    return dict(expected=expected, lower=lower, median=median, upper=upper)


def probability_metrics(outcome, predicted, bins=10):
    """Evaluate proper probability scoring and empirical reliability."""
    y, p = np.asarray(outcome), np.asarray(predicted, dtype=float)
    known = np.isfinite(y) & np.isfinite(p)
    y, p = y[known].astype(int), p[known]
    if not len(y):
        return {"n": 0}
    if not np.isin(y, [0, 1]).all() or (p < 0).any() or (p > 1).any() or bins < 1:
        raise ValueError("Calibration evaluation requires binary outcomes and probabilities")
    predicted_class = p >= .5
    binary = len(np.unique(y)) > 1
    reliability = []
    keys = np.minimum((p * bins).astype(int), bins - 1)
    for idx in range(bins):
        selected = keys == idx
        if selected.any():
            reliability.append(dict(lower=idx / bins, upper=(idx + 1) / bins, n=int(selected.sum()),
                                    forecast=float(p[selected].mean()), actual=float(y[selected].mean())))
    with threadpool_limits(limits=1):
        slope, intercept = None, None
        if binary and np.ptp(p) > EPSILON:
            fit = LogisticRegression(C=100., max_iter=150).fit(_logit(p), y)
            slope, intercept = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    return {
        "n": len(y), "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)) if binary else None,
        "accuracy": float(accuracy_score(y, predicted_class)),
        "f1": float(f1_score(y, predicted_class, zero_division=0)) if y.any() or predicted_class.any() else None,
        "ece": float(sum(row["n"] * abs(row["forecast"] - row["actual"]) for row in reliability) / len(y)),
        "calibration_slope": slope, "calibration_intercept": intercept, "reliability": reliability,
    }


def regression_metrics(outcome, predicted, *, lower=None, upper=None):
    y, p = np.asarray(outcome, dtype=float), np.asarray(predicted, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    if not mask.any():
        return {"n": 0}
    y, p = y[mask], p[mask]
    all_rows = {
        "n": len(y), "mae": float(mean_absolute_error(y, p)), "rmse": float(root_mean_squared_error(y, p)),
        "median_absolute_error": float(median_absolute_error(y, p)), "bias": float(np.mean(p - y)),
        "r2": float(r2_score(y, p)) if len(y) > 1 and np.ptp(y) > 0 else None,
    }
    if lower is not None and upper is not None:
        lo, hi = np.asarray(lower, dtype=float)[mask], np.asarray(upper, dtype=float)[mask]
        all_rows |= dict(interval_coverage=float(((lo <= y) & (y <= hi)).mean()),
                         interval_width=float((hi - lo).mean()))
    return all_rows


def _fit(estimator, matrix, targets, dates, config):
    kwargs = {}
    if config.recency_half_life_days:
        age = (dates.max() - dates).dt.days.to_numpy()
        weight = np.exp2(-age / config.recency_half_life_days)
        kwargs = {f"{estimator.steps[-1][0]}__sample_weight": weight}
    with threadpool_limits(limits=config.threads):
        return estimator.fit(matrix, targets, **kwargs)


def oof_minutes(frame, columns, config=TrainingConfig()):
    """Fit a different minutes model for each strictly later historical fold."""
    ordered = _matrix(frame, columns)
    by_date = frame.game_date
    outcomes = frame.actual_minutes
    projections = np.full(len(frame), np.nan)
    sources = []
    for train, predicted in walk_forward(by_date, config.minutes_folds):
        train = train[outcomes.iloc[train].notna().to_numpy()]
        if len(train) < config.min_fit_rows:
            continue
        model = _pipeline("ridge", "regression", columns, {"alpha": 15.}, config)
        _fit(model, ordered.iloc[train], outcomes.iloc[train], by_date.iloc[train], config)
        with threadpool_limits(limits=config.threads):
            projections[predicted] = _score_prediction(model, ordered.iloc[predicted], "regression")
        sources.append(dict(trained_through=_iso_end(by_date.iloc[train].max()),
                            forecast_from=_iso_start(by_date.iloc[predicted].min()),
                            forecast_through=_iso_end(by_date.iloc[predicted].max()),
                            samples=len(predicted)))
    return projections, sources


def _iso_start(value):
    return pd.Timestamp(value).normalize().tz_localize("UTC").isoformat()


def _iso_end(value):
    return (pd.Timestamp(value).normalize().tz_localize("UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).isoformat()


def _calibration_trials(estimator, calib, actual_calib, validate, actual_validate, config):
    raw = _score_prediction(estimator, validate, "classification")
    methods = {"raw": (None, probability_metrics(actual_validate, raw))}
    if len(actual_calib) < config.min_calibration_rows or actual_calib.nunique() < 2:
        return "raw", methods
    pred = _score_prediction(estimator, calib, "classification")
    if np.ptp(pred) <= EPSILON:
        return "raw", methods
    sigmoid = LogisticRegression(C=1.).fit(_logit(pred), actual_calib)
    methods["sigmoid"] = (sigmoid, probability_metrics(actual_validate, _calibrated(sigmoid, "sigmoid", raw)))
    if len(actual_calib) >= 2 * config.min_calibration_rows:
        isotonic = IsotonicRegression(y_min=EPSILON, y_max=1 - EPSILON, out_of_bounds="clip").fit(pred, actual_calib)
        methods["isotonic"] = (isotonic, probability_metrics(actual_validate, _calibrated(isotonic, "isotonic", raw)))
    reference = methods["raw"][1]
    better = [kind for kind in methods if kind != "raw" and methods[kind][1]["brier"] < reference["brier"] - EPSILON
              and methods[kind][1]["log_loss"] <= reference["log_loss"] + EPSILON]
    best = min(better, key=lambda kind: methods[kind][1]["brier"]) if better else "raw"
    return best, methods


def _limits(frame, fit, config):
    dates = frame.game_date
    if config.train_seasons:
        available = sorted(frame.iloc[fit].season.unique())[-config.train_seasons:]
        fit = fit[frame.iloc[fit].season.isin(available).to_numpy()]
    if len(fit) > config.max_train_rows:
        # Uniformly subsample within the fit window instead of narrowing it to recent dates.
        fit = fit[np.linspace(0, len(fit) - 1, config.max_train_rows, dtype=int)]
    return fit


def _baseline(frame, outcome, target, task, threshold, fit):
    values = {}
    if task == "classification":
        prevalence = float(outcome.iloc[fit].mean())
        values["majority"] = np.full(len(frame), prevalence)
        if HIT_TARGETS.get(target) == threshold:
            hits = frame.get(f"hit_{target}_10")
            if hits is not None:
                values["recent_hit_rate"] = hits.fillna(prevalence).to_numpy()
        averages = frame.get(f"mean_{target}_10")
        if averages is not None:
            values["historical_average"] = np.where(averages.notna(), averages.ge(threshold), prevalence)
    else:
        for name, source in (("previous_game", f"last_{target}"), ("recent_average", f"mean_{target}_10"),
                             ("season_average", f"season_{target}"), ("weighted_average", f"ewm_{target}_10")):
            if source in frame:
                values[name] = pd.to_numeric(frame[source], errors="coerce").to_numpy()
    return values


def _regression_clip(values, target):
    return np.minimum(1., values) if target in BOUNDED_REGRESSION else values


def _prepare_minutes(frame, matrix, fit, config):
    base_columns = list(matrix)
    oof, chronology = oof_minutes(frame.iloc[fit], base_columns, config)
    full = _pipeline("ridge", "regression", base_columns, {"alpha": 15.}, config)
    actual = frame.actual_minutes.iloc[fit]
    observed = actual.notna().to_numpy()
    minute_train = fit[observed]
    if len(minute_train) < config.min_fit_rows or np.isfinite(oof).sum() < config.min_fit_rows:
        raise TrainingUnavailable("Insufficient chronological out-of-fold minutes examples")
    _fit(full, matrix.iloc[minute_train], frame.actual_minutes.iloc[minute_train], frame.game_date.iloc[minute_train], config)
    with threadpool_limits(limits=config.threads):
        matrix["projected_minutes"] = _score_prediction(full, matrix, "regression")
    matrix.loc[matrix.index[fit], "projected_minutes"] = oof
    return full, fit[np.isfinite(oof)], chronology


def _coverage(frame, columns, fit, evaluation, config):
    if not len(columns):
        raise ValueError("No registered model features were selected")
    for group in (
        [name for name in columns if name.startswith("injury_")],
        [name for name in columns if "teammate" in name],
        [name for name in columns if name == "expected_starter"],
    ):
        if not group:
            continue
        supported = [frame.iloc[index][group].notna().any(axis=1).sum() for index in (fit, evaluation)]
        if min(supported) < config.min_context_rows:
            raise TrainingUnavailable(f"Insufficient timestamped context in fit/validation for {group[0]}: {supported}")


def fit_candidate(dataset, target, *, task="regression", algorithm="hist_gradient", threshold=None, columns=None,
                  comparator=None, config=TrainingConfig()):
    """Fit actual labels only and keep paired evaluation evidence for deployment."""
    start = monotonic()
    if algorithm not in FAMILIES or task not in {"classification", "regression"}:
        raise ValueError("Unknown model algorithm or task")
    if target not in SUPPORTED_TARGETS:
        raise TrainingUnavailable(f"No supported outcome label for {target}")
    if task == "classification" and (threshold is None or not np.isfinite(threshold) or threshold < 0):
        raise ValueError("Classification requires a finite nonnegative threshold")
    source = dataset.frame if isinstance(dataset, TrainingDataset) else dataset
    actual_col = f"actual_{target}"
    if source.empty or actual_col not in source or "game_date" not in source:
        raise TrainingUnavailable(f"No verified labels for {target}")
    labels = pd.to_numeric(source[actual_col], errors="coerce")
    source = source.loc[np.isfinite(labels) & labels.ge(0)].copy()
    source = source.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    source["game_date"] = pd.to_datetime(source.game_date).dt.normalize()
    if source.duplicated(["game_id", "player_id"]).any():
        raise ValueError("Training examples must represent unique player-games")
    outcome = pd.to_numeric(source[actual_col], errors="coerce").astype(float)
    if task == "classification":
        outcome = outcome.ge(threshold).astype(int)
    fit, calib, validate, test = chronological_split(source.game_date, config)
    fit = _limits(source, fit, config)
    if len(fit) < config.min_fit_rows or min(len(calib), len(validate), len(test)) < config.min_eval_rows:
        raise TrainingUnavailable("Insufficient fit, calibration, validation, or held-out samples")
    requested = tuple(select_features(target=target) if columns is None else columns)
    if len(set(requested)) != len(requested) or not set(requested).issubset(set(FEATURE_COLUMNS) | {"projected_minutes"}):
        raise ValueError("Only registered point-in-time features are valid model inputs")
    if "projected_minutes" in requested and target == "minutes":
        raise ValueError("A minutes model cannot use its own projected minutes")
    feature_columns = [name for name in requested if name != "projected_minutes"]
    _coverage(source, feature_columns, fit, validate, config)
    matrix = _matrix(source, feature_columns)
    minute_model, minute_folds = None, []
    if "projected_minutes" in requested:
        minute_model, fit, minute_folds = _prepare_minutes(source, matrix, fit, config)
    if task == "classification" and outcome.iloc[fit].nunique() < 2:
        raise TrainingUnavailable("The fit sample needs both observed outcome classes")

    model_columns = list(matrix)
    trials = []
    selected = None
    with threadpool_limits(limits=config.threads):
        for params in _params(algorithm, config):
            if monotonic() - start >= config.max_seconds:
                break
            duration = monotonic()
            estimator = _pipeline(algorithm, task, model_columns, params, config)
            _fit(estimator, matrix.iloc[fit], outcome.iloc[fit], source.game_date.iloc[fit], config)
            prediction = _score_prediction(estimator, matrix.iloc[validate], task)
            if task == "classification":
                score = float(brier_score_loss(outcome.iloc[validate], prediction))
            else:
                score = float(mean_absolute_error(outcome.iloc[validate], _regression_clip(prediction, target)))
            trials.append(dict(parameters=params, validation_loss=score, seconds=monotonic() - duration))
            if selected is None or score < selected[0]:
                selected = score, estimator, params
    if selected is None:
        raise TrainingUnavailable("Training budget expired before a candidate could fit")
    _, estimator, chosen_params = selected
    bundle = dict(estimator=estimator, feature_columns=feature_columns, feature_schema=FEATURE_SCHEMA, task=task,
                  target=target, threshold=float(threshold) if threshold is not None else None,
                  minutes_estimator=minute_model, minutes_columns=feature_columns, algorithm=algorithm,
                  point_statistic="median" if algorithm == "quantile" else "mean")
    samples = {name: index for name, index in (("calibration", calib), ("validation", validate), ("test", test))}
    reports = dict()
    with threadpool_limits(limits=config.threads):
        if task == "classification":
            calibration, methods = _calibration_trials(estimator, matrix.iloc[calib], outcome.iloc[calib],
                                                        matrix.iloc[validate], outcome.iloc[validate], config)
            bundle.update(calibration=calibration, calibrator=methods[calibration][0])
            reports["calibration_comparison"] = {name: entry[1] for name, entry in methods.items()}
        else:
            prediction = _regression_clip(_score_prediction(estimator, matrix.iloc[calib], task), target)
            residuals = outcome.iloc[calib].to_numpy() - prediction
            margin = (1 - config.interval_coverage) / 2
            limits = np.quantile(residuals, (margin, .5, 1 - margin))
            bundle["residual_quantiles"] = dict(zip(("lower", "median", "upper"), limits.tolist(), strict=True))
            bundle["interval_coverage"] = config.interval_coverage
        comparisons = _baseline(source, outcome, target, task, threshold, fit)
        paired = {}
        metrics = probability_metrics if task == "classification" else regression_metrics
        for part, positions in samples.items():
            given = source.iloc[positions].copy()
            actual = outcome.iloc[positions].to_numpy()
            forecast = predict_bundle(bundle, given)
            details = projection(bundle, given) if task == "regression" else {}
            interval = {key: details[key] for key in ("lower", "upper")} if details else {}
            reports[part] = metrics(actual, forecast, **interval)
            if target == "minutes" and task == "regression" and "mean_minutes_10" in given:
                workload = pd.to_numeric(given.mean_minutes_10, errors="coerce").to_numpy()
                parts = {"under_15": workload < 15, "15_to_24": (workload >= 15) & (workload < 25),
                         "25_or_more": workload >= 25, "unknown": ~np.isfinite(workload)}
                reports[part]["by_recent_minutes_band"] = {
                    name: metrics(actual[mask], forecast[mask], lower=details["lower"][mask],
                                  upper=details["upper"][mask]) for name, mask in parts.items()
                }
            reports[f"{part}_baselines"] = {}
            for name, values in comparisons.items():
                baseline = values[positions]
                valid = np.isfinite(baseline)
                reports[f"{part}_baselines"][name] = metrics(actual, baseline) | {
                    "candidate_on_same_rows": metrics(actual[valid], forecast[valid]),
                    "coverage": float(valid.mean()),
                }
            if task == "classification":
                reports[f"{part}_raw"] = metrics(actual, predict_bundle(bundle, given, raw=True))
            if comparator is not None:
                champion = np.asarray(comparator(given), dtype=float)
                if champion.shape != forecast.shape:
                    raise ValueError("Paired champion output does not match the validation sample")
                valid = np.isfinite(champion)
                reports[f"{part}_champion"] = metrics(actual, champion) | {
                    "candidate_on_same_rows": metrics(actual[valid], forecast[valid]),
                    "coverage": float(valid.mean()),
                }
            else:
                champion = np.full(len(forecast), np.nan)
            paired[part] = pd.DataFrame({
                "date": given.game_date.map(_iso_start).to_numpy(), "game_id": given.game_id.to_numpy(),
                "player_id": given.player_id.to_numpy(), "actual": actual, "candidate": forecast, "champion": champion,
                "model_name": algorithm, "target": target,
            })
            if details:
                paired[part]["candidate_lower"] = details["lower"]
                paired[part]["candidate_upper"] = details["upper"]
    key = f"classification:{target}:{float(threshold):g}" if task == "classification" else f"regression:{target}"
    manifest = dict(
        target_key=key, target=target, task=task, threshold=bundle["threshold"], algorithm=algorithm,
        feature_columns=feature_columns, feature_schema=FEATURE_SCHEMA, dataset_version=getattr(dataset, "version", None),
        training_cutoff=getattr(dataset, "cutoff", None), training_rows=len(fit), seed=config.seed,
        trained_at=utc_now().isoformat(), train_start=_iso_start(source.game_date.iloc[fit].min()),
        trained_through=_iso_end(source.game_date.iloc[fit].max()),
        calibration_start=_iso_start(source.game_date.iloc[calib].min()),
        calibration_end=_iso_end(source.game_date.iloc[calib].max()),
        validation_start=_iso_start(source.game_date.iloc[validate].min()),
        validation_end=_iso_end(source.game_date.iloc[validate].max()),
        test_start=_iso_start(source.game_date.iloc[test].min()), test_end=_iso_end(source.game_date.iloc[test].max()),
        parameters=chosen_params, hyperparameter_trials=trials, training_configuration=asdict(config),
        calibration=bundle.get("calibration", "residual_interval"), minute_folds=minute_folds, metrics=reports,
        preprocessing="fit-only median imputation/missing indicators; unknown-safe opponent encoding",
        software={"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                  "pandas": pd.__version__}, duration_seconds=monotonic() - start,
        validation_coverage=1.0, point_statistic=bundle["point_statistic"],
    )
    if algorithm in OPTIONAL:
        try:
            manifest["software"][algorithm] = version(algorithm)
        except PackageNotFoundError:
            pass
    if config.importance_repeats:
        sample = validate[:min(1500, len(validate))]
        with threadpool_limits(limits=config.threads):
            result = permutation_importance(estimator, matrix.iloc[sample], outcome.iloc[sample],
                                            scoring="neg_brier_score" if task == "classification" else "neg_mean_absolute_error",
                                            n_repeats=config.importance_repeats, random_state=config.seed, n_jobs=1)
        manifest["permutation_importance"] = dict(zip(model_columns, result.importances_mean.tolist(), strict=True))
    manifest["duration_seconds"] = monotonic() - start
    sample = _matrix(source.iloc[validate[:32]], feature_columns)
    return FitResult(bundle, manifest, sample, paired["validation"], reports["test"])


def frozen_comparator(target, directory=Path("models")):
    """Return the unchanged academic score only after its model-selection period."""
    options, _ = load_options(Path(directory), names=("selected",))
    if "selected" not in options or target not in options["selected"]:
        return None
    bundle = options["selected"][target]

    def score(frame):
        values = np.full(len(frame), np.nan)
        permitted = pd.to_datetime(frame.game_date).gt(bundle["selected_through"]).to_numpy()
        if permitted.any():
            frame = _matrix(frame, bundle["columns"])
            values[permitted] = bundle["model"].predict_proba(frame.iloc[permitted])[:, 1]
        return values

    return score


def reference_regression(target):
    """Configuration-free comparator for a regression target without a deployed model."""
    def score(frame):
        for column in (f"ewm_{target}_10", f"mean_{target}_10", f"season_{target}", f"last_{target}"):
            if column in frame:
                vector = pd.to_numeric(frame[column], errors="coerce").to_numpy()
                if np.isfinite(vector).any():
                    return vector
        return np.full(len(frame), np.nan)

    return score


def benchmark(dataset, *, config=TrainingConfig(), models=Path("models"), extensive=False):
    """Compare candidate families, feature groups and windows against fixed temporal splits."""
    cases = [
        ("classification", "pts", "hist_gradient", "academic", (10,), None, None),
        ("classification", "pts", "logistic", "player", (5, 10), None, None),
        ("classification", "pts", "extra_trees", "combined", (5, 10, 20), None, None),
        ("classification", "pts", "hist_gradient", "combined", (3, 5, 10), None, None),
        ("classification", "pts", "hist_gradient", "combined", (15, 20, 30), None, None),
        ("classification", "pts", "hist_gradient", "matchup", (5, 10, 20), None, None),
        ("classification", "pts", "hist_gradient", "workload", (5, 10, 20), None, None),
        ("classification", "pts", "hist_gradient", "advanced", (5, 10, 20), None, None),
        ("classification", "pts", "hist_gradient", "injury", (5, 10, 20), None, None),
        ("classification", "pts", "hist_gradient", "lineup", (5, 10, 20), None, None),
        ("classification", "pts", "hist_gradient", "teammate", (5, 10, 20), None, None),
        ("classification", "pts", "hist_gradient", "projected_minutes", (5, 10, 20), None, None),
        ("classification", "pts", "hist_gradient", "combined", (5, 10, 20), 3, None),
        ("classification", "pts", "hist_gradient", "combined", (5, 10, 20), 2, None),
        ("classification", "pts", "hist_gradient", "combined", (5, 10, 20), None, 365),
        ("classification", "reb", "hist_gradient", "combined", (5, 10, 20), None, None),
        ("classification", "reb", "hist_gradient", "combined", (15, 20, 30), None, None),
        ("classification", "ast", "hist_gradient", "combined", (5, 10, 20), None, None),
        ("classification", "ast", "hist_gradient", "combined", (3, 5, 10), None, None),
        ("regression", "minutes", "ridge", "workload", (5, 10, 20), None, None),
        ("regression", "minutes", "hist_gradient", "workload", (3, 5, 10, 20), None, None),
        ("regression", "pts", "hist_gradient", "projected_minutes", (5, 10, 20), None, None),
        ("regression", "reb", "hist_gradient", "combined", (5, 10, 20), None, None),
        ("regression", "ast", "hist_gradient", "combined", (5, 10, 20), None, None),
    ]
    if extensive:
        cases.extend(("classification", "pts", algorithm, "combined", (5, 10, 20), None, None)
                     for algorithm in ("tree", "forest", "gradient", "mlp", "ensemble", *OPTIONAL))
        cases.extend(("regression", target, algorithm, "combined", (5, 10, 20), None, None)
                     for target, algorithm in (("pts", "quantile"), ("fg3m", "hist_gradient"),
                         ("stl", "hist_gradient"), ("blk", "hist_gradient"), ("tov", "hist_gradient"),
                         ("fga", "hist_gradient"), ("fta", "hist_gradient"), ("pts_reb_ast", "hist_gradient")))
    references = {target: frozen_comparator(target, models) for target in TARGETS}
    report = []
    benchmark_started = monotonic()
    for task, target, algorithm, group, windows, seasons, half_life in cases:
        identifier = dict(task=task, target=target, algorithm=algorithm, features=group, lookbacks=list(windows),
                          train_seasons=seasons, recency_half_life_days=half_life)
        if monotonic() - benchmark_started >= config.max_seconds:
            report.append(identifier | {"status": "skipped", "reason": "benchmark time budget reached"})
            continue
        changes = asdict(config) | {"train_seasons": seasons, "recency_half_life_days": half_life,
                                   "max_seconds": max(1., config.max_seconds - (monotonic() - benchmark_started))}
        try:
            if group == "advanced":
                frame = dataset.frame if isinstance(dataset, TrainingDataset) else dataset
                observed = frame[[f"mean_{field}_10" for field in ADVANCED]].notna().any(axis=1).sum()
                if observed < config.min_context_rows:
                    raise TrainingUnavailable(f"Only {observed} rows have point-in-time advanced box score inputs")
            result = fit_candidate(dataset, target, task=task, algorithm=algorithm,
                                   threshold=TARGETS[target] if task == "classification" else None,
                                   columns=select_features(group, windows, target=target),
                                   comparator=references.get(target) if task == "classification" else reference_regression(target),
                                   config=TrainingConfig(**changes))
        except TrainingUnavailable as error:
            report.append(identifier | {"status": "skipped", "reason": str(error)})
            continue
        manifest = result.manifest
        report.append(identifier | {"status": "evaluated", "time_seconds": manifest["duration_seconds"],
                                    "training_observations": manifest["training_rows"], "calibration": manifest["calibration"],
                                    "periods": {name: manifest[name] for name in
                                                ("train_start", "trained_through", "validation_start", "validation_end",
                                                 "test_start", "test_end")}, "metrics": manifest["metrics"],
                                    "feature_importance": manifest.get("permutation_importance")})
    return dict(dataset_version=getattr(dataset, "version", None), experiments=report,
                elapsed_seconds=monotonic() - benchmark_started, config=asdict(config))
