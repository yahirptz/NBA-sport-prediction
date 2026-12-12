"""Read-only minutes forecasts, chronological replay and availability evaluation."""
import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from numbers import Real
from pathlib import Path
import resource
import sqlite3
import sys
import time
import zlib

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase3.dataset import IDENTITY, _forward_labels, build_features, regular_box_coordinates
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import (TrainingConfig, TrainingUnavailable, _fit, _pipeline, model_registry,
                                 probability_metrics, regression_metrics, walk_forward)
from src.phase42.model_benchmark import _player_columns

ROLE_COLUMNS = (
    "home", "games_prior", "last_minutes", "season_minutes", "prev_season_minutes", "ewm_minutes_10",
    "mean_minutes_3", "mean_minutes_5", "mean_minutes_10", "mean_minutes_20", "mean_started_10",
    "days_rest", "back_to_back", "team_days_rest", "changed_team", "prior_team_minutes_5",
    "prior_team_games", "workload_minutes_7d", "prior_games_7d", "mean_fga_10", "mean_tov_10",
)
BASELINE_NAMES = ("season_mean", "recent_10_mean", "weighted_recent_mean")
FAMILIES = {
    "phase43_ridge": ("ridge", {"alpha": 40.}),
    "role_ridge": ("ridge", {"alpha": 15.}),
    "recency_weighted_role_ridge": ("ridge", {"alpha": 15.}),
    "random_forest": ("forest", {"n_estimators": 36, "max_depth": 8, "max_features": .7}),
    "extra_trees": ("extra_trees", {"n_estimators": 40, "max_depth": 9, "max_features": .85}),
    "hist_gradient": ("hist_gradient", {"max_iter": 72, "max_leaf_nodes": 18, "l2_regularization": 4.}),
    "ridge_tree_ensemble": ("ensemble", {"weights": (2, 1)}),
    "xgboost": ("xgboost", {"n_estimators": 60, "max_depth": 3, "learning_rate": .06}),
    "lightgbm": ("lightgbm", {"n_estimators": 60, "num_leaves": 14, "learning_rate": .06}),
    "catboost": ("catboost", {"iterations": 60, "depth": 4, "learning_rate": .06}),
}
THRESHOLD_GROUPS = ("up_to_15", "15_to_27", "over_27", "limited_history")
KEY = ["game_id", "player_id"]
LEVELS = (.1, .5, .9)
MAX_MINUTES = 78.
ARCHIVE_START = "2023-10-24"
CALIBRATION_FROM = "2026-01-01"
SELECTION_FROM = "2026-02-15"
FINAL_CALIBRATION_FROM = "2026-03-16"
HOLDOUT_FROM = "2026-10-20"
HOLDOUT_THROUGH = "2026-11-29"


def archival_features(root, cutoff):
    """Reconstruct date-ordered predictors from immutable regular-season seed boxes."""
    boxes, _ = regular_box_coordinates(ParquetStore(root).view())
    if boxes.empty:
        return pd.DataFrame(columns=[*IDENTITY, "actual_minutes"])
    days = pd.to_datetime(boxes.game_date.astype("string").str.slice(0, 10), errors="coerce")
    local_day = timestamp(cutoff).tz_convert("America/Chicago").date()
    visible = (days + pd.Timedelta(days=1, hours=6)).dt.tz_localize("America/New_York").le(timestamp(cutoff))
    seed = boxes.loc[boxes.revision.eq("seed") & boxes.played.eq(True) & visible & days.lt(pd.Timestamp(local_day))]
    seed = seed.reset_index(drop=True)
    return _forward_labels(build_features(seed), seed, "historical")


def _role(frame):
    recent, games = frame.mean_minutes_10, frame.games_prior.fillna(0)
    return np.select([games.lt(5) | recent.isna(), recent.le(15), recent.le(27)],
                     ["limited_history", "up_to_15", "15_to_27"], default="over_27")


def _model_columns(name):
    return _player_columns("minutes", context=True) if name == "phase43_ridge" else ROLE_COLUMNS


def _train_rows(frame, config):
    valid = frame.loc[frame.actual_minutes.between(0, MAX_MINUTES)].sort_values("game_date", kind="stable")
    if len(valid) > config.max_train_rows:
        cutoff = valid.game_date.iloc[-config.max_train_rows]
        valid = valid.loc[valid.game_date.gt(cutoff)]
    if len(valid) < config.min_fit_rows:
        raise TrainingUnavailable("Insufficient verified minutes examples")
    return valid


def _fit_point(name, frame, config):
    """Fit one predeclared candidate using a bounded number of previous dates."""
    fit = _train_rows(frame, config)
    if name in BASELINE_NAMES:
        return None, float(fit.actual_minutes.mean())
    algorithm, parameters = FAMILIES[name]
    if name == "recency_weighted_role_ridge":
        config = TrainingConfig(seed=config.seed, threads=config.threads, recency_half_life_days=140)
    columns = _model_columns(name)
    if name == "phase43_ridge":
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              StandardScaler(), Ridge(**parameters))
    else:
        model = _pipeline(algorithm, "regression", columns, parameters, config)
    return _fit(model, fit[list(columns)], fit.actual_minutes, fit.game_date, config), None


def _point(model, fallback, name, frame):
    if name in BASELINE_NAMES:
        columns = {"season_mean": "season_minutes", "recent_10_mean": "mean_minutes_10",
                   "weighted_recent_mean": "ewm_minutes_10"}
        raw = (frame[columns[name]].fillna(frame.mean_minutes_10).fillna(frame.prev_season_minutes)
               .fillna(fallback).to_numpy(dtype=float))
    else:
        raw = model.predict(frame[list(_model_columns(name))])
    return np.clip(raw, 0, MAX_MINUTES)


@dataclass(frozen=True)
class MinutesDistribution:
    """Calibrated empirical residual distributions, partially pooled across minute roles."""

    pooled: np.ndarray
    by_role: dict
    shrink: int = 80

    @classmethod
    def fit(cls, calibration, raw, *, shrink=80):
        residual = calibration.actual_minutes.to_numpy(dtype=float) - np.asarray(raw)
        roles = _role(calibration)
        known = np.isfinite(residual)
        if int(known.sum()) < 30 or shrink < 1:
            raise TrainingUnavailable("Insufficient earlier residuals for minute prediction intervals")
        values = np.sort(residual[known])
        return cls(values, {key: np.sort(residual[known & (roles == key)]) for key in THRESHOLD_GROUPS}, shrink)

    def _support(self, group):
        local = self.by_role[group]
        weight = len(local) / (len(local) + self.shrink)
        # Form the empirical mixture itself. Averaging its quantiles would
        # misstate interval mass, particularly for irregular bench minutes.
        values = np.concatenate([self.pooled, local])
        weights = np.full(len(values), (1 - weight) / len(self.pooled))
        if len(local):
            weights[len(self.pooled):] = weight / len(local)
        order = np.argsort(values, kind="stable")
        return values[order], np.cumsum(weights[order])

    def predict(self, frame, raw, *, maximum=MAX_MINUTES):
        """Return a coherent distribution summary conditional on participating."""
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (len(frame),) or not np.isfinite(raw).all() or not np.isfinite(maximum) or maximum <= 0:
            raise ValueError("Each player needs a finite minute forecast and game-duration cap")
        roles = _role(frame)
        output = np.full((len(frame), 7), np.nan)
        anchor = frame.mean_minutes_10.to_numpy(dtype=float)
        for group in THRESHOLD_GROUPS:
            match = roles == group
            if not match.any():
                continue
            support, cum = self._support(group)
            p = raw[match]
            low, median, high = np.clip(p[:, None] + support[np.searchsorted(cum, LEVELS)], 0, maximum).T
            # Integrate the actual capped mixture without allocating a
            # player-by-calibration-example draw matrix.
            mean = _capped_mean(support, cum, p, maximum)
            recent = anchor[match]
            reduce_below = recent - 5
            expand_above = recent + 5
            reduced = _prob_below(support, cum, reduce_below - p)
            expanded = 1 - _prob_below(support, cum, expand_above - p, side="right")
            reduced = np.where(reduce_below <= 0, 0., np.where(reduce_below > maximum, 1., reduced))
            expanded = np.where(expand_above >= maximum, 0., np.where(expand_above < 0, 1., expanded))
            overtime = 1 - _prob_below(support, cum, 48. - p, side="right") if maximum > 48 else np.zeros(len(p))
            output[match] = np.column_stack([mean, median, low, high, np.where(np.isfinite(recent), reduced, np.nan),
                                            np.where(np.isfinite(recent), expanded, np.nan), overtime])
        return pd.DataFrame(output, index=frame.index,
                            columns=["minutes_mean", "minutes_median", "minutes_lower", "minutes_upper",
                                     "minutes_reduced_probability", "minutes_expanded_probability",
                                     "minutes_over_48_probability"])


def _prob_below(support, cum, value, *, side="left"):
    return np.r_[0., cum][np.searchsorted(support, value, side=side)].clip(0., 1.)


def _capped_mean(support, cum, center, maximum):
    mass = np.diff(np.r_[0., cum])
    integral = np.r_[0., np.cumsum(support * mass)]
    left = np.searchsorted(support, -center)
    right = np.searchsorted(support, maximum - center, side="right")
    endpoints = np.r_[0., cum]
    return np.clip(integral[right] - integral[left] + center * (endpoints[right] - endpoints[left])
                   + maximum * (1 - endpoints[right]), 0., maximum)


def fit_minute_quantiles(train, config):
    columns = list(ROLE_COLUMNS)
    fit_design = train[columns]
    models = []
    for quantile in LEVELS:
        model = _pipeline("hist_gradient", "regression", columns, {"loss": "quantile", "quantile": quantile,
                          "max_iter": 60, "max_leaf_nodes": 14, "l2_regularization": 4.}, config)
        models.append(_fit(model, fit_design, train.actual_minutes, train.game_date, config))
    return models


def project_minute_quantiles(models, test):
    test_design = test[list(ROLE_COLUMNS)]
    projections = [model.predict(test_design) for model in models]
    bounds = np.sort(np.clip(np.column_stack(projections), 0, MAX_MINUTES), axis=1)
    return pd.DataFrame({"minutes_lower": bounds[:, 0], "minutes_median": bounds[:, 1], "minutes_upper": bounds[:, 2],
                         "minutes_mean": bounds[:, 1]}, index=test.index)


def _quantile_projection(fit, test, config):
    return project_minute_quantiles(fit_minute_quantiles(_train_rows(fit, config), config), test)


def _grade(frame, projection):
    actual = frame.actual_minutes.to_numpy(dtype=float)
    output = regression_metrics(actual, projection.minutes_mean, lower=projection.minutes_lower,
                                upper=projection.minutes_upper)
    for level, column in zip(LEVELS, ("minutes_lower", "minutes_median", "minutes_upper"), strict=True):
        distance = actual - projection[column].to_numpy(dtype=float)
        output[f"pinball_{level:g}"] = float(np.maximum(level * distance, (level - 1) * distance).mean())
    return output


def _evaluate_projection(frame, projection):
    groups = _role(frame)
    diagnostics = {"summary": _grade(frame, projection), "roles": {}}
    for group in THRESHOLD_GROUPS:
        match = groups == group
        if match.any():
            diagnostics["roles"][group] = _grade(frame.loc[match], projection.loc[match])
    if "minutes_reduced_probability" in projection:
        recent = frame.mean_minutes_10
        reduced = frame.actual_minutes.lt(recent - 5).where(recent.notna()).to_numpy(dtype=float, na_value=np.nan)
        expanded = frame.actual_minutes.gt(recent + 5).where(recent.notna()).to_numpy(dtype=float, na_value=np.nan)
        diagnostics["reduced_minutes"] = probability_metrics(
            reduced, projection.minutes_reduced_probability)
        diagnostics["expanded_minutes"] = probability_metrics(
            expanded, projection.minutes_expanded_probability)
    return diagnostics


def expanding_projection(frame, config=TrainingConfig(), *, folds=6, first_date="2024-10-22",
                         final_holdout=HOLDOUT_FROM):
    """Generate fixed-policy features only from labels in strictly earlier folds."""
    name = "role_ridge"
    before = frame.loc[frame.game_date.lt(final_holdout)].sort_values("game_date", kind="stable").reset_index(drop=True)
    after = frame.loc[frame.game_date.ge(final_holdout)].reset_index(drop=True)
    pieces, proof = [], []
    boundaries = list(walk_forward(before.game_date, folds))
    if not after.empty:
        boundaries.append((np.arange(len(before)), None))
    with threadpool_limits(limits=config.threads):
        for past, held in boundaries:
            prior = before.iloc[past]
            test = after if held is None else before.iloc[held]
            test = test.loc[test.game_date.ge(first_date)]
            dates = pd.Index(prior.game_date.unique()).sort_values()
            if len(dates) < 8 or test.empty:
                continue
            cal_date = dates[-min(30, max(4, len(dates) // 5))]
            train, cal = prior.loc[prior.game_date.lt(cal_date)], prior.loc[prior.game_date.ge(cal_date)]
            model, fallback = _fit_point(name, train, config)
            fitted = MinutesDistribution.fit(cal, _point(model, fallback, name, cal))
            projected = fitted.predict(test, _point(model, fallback, name, test))
            label = "final_holdout" if held is None else "oof"
            through = dates[-1].date().isoformat()
            pieces.append(test[[*KEY, "game_date"]].join(projected).assign(minute_group=label, minutes_fit_through=through))
            proof.append({"kind": label, "fit_through": train.game_date.max().date().isoformat(),
                          "calibration_from": cal_date.date().isoformat(), "labels_through": through,
                          "first_predicted": test.game_date.min().date().isoformat(),
                          "last_predicted": test.game_date.max().date().isoformat(), "rows": len(test)})
    return (pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(), proof)


def minutes_benchmark(frame, config=TrainingConfig(), *, availability=None, optional=None):
    """Compare prespecified model families and retain the untouched final outcomes."""
    optional = model_registry() if optional is None else optional
    blocked = {row["algorithm"]: row["reason"] for row in optional if not row["available"]}
    start = time.monotonic()
    initial = frame.loc[frame.game_date.between(ARCHIVE_START, CALIBRATION_FROM, inclusive="left")]
    cal = frame.loc[frame.game_date.between(CALIBRATION_FROM, SELECTION_FROM, inclusive="left")]
    selection = frame.loc[frame.game_date.between(SELECTION_FROM, FINAL_CALIBRATION_FROM, inclusive="left")]
    fit = frame.loc[frame.game_date.between(ARCHIVE_START, FINAL_CALIBRATION_FROM, inclusive="left")]
    validation = frame.loc[frame.game_date.between(FINAL_CALIBRATION_FROM, HOLDOUT_FROM, inclusive="left")]
    test = frame.loc[frame.game_date.between(HOLDOUT_FROM, HOLDOUT_THROUGH)]
    if min(map(len, (initial, cal, selection, fit, validation, test))) == 0:
        raise TrainingUnavailable("The minutes benchmark requires all prescribed chronological windows")
    reports, predictions = {}, {}
    with threadpool_limits(limits=config.threads):
        for name in (*BASELINE_NAMES, *FAMILIES, "gradient_quantiles"):
            algorithm = FAMILIES[name][0] if name in FAMILIES else name
            if algorithm in blocked:
                reports[name] = {"status": "unavailable", "reason": blocked[algorithm]}
                continue
            started = time.monotonic()
            if name == "gradient_quantiles":
                development = _quantile_projection(initial, selection, config)
                final = _quantile_projection(fit, test, config)
            else:
                model, fallback = _fit_point(name, initial, config)
                distribution = MinutesDistribution.fit(cal, _point(model, fallback, name, cal))
                development = distribution.predict(selection, _point(model, fallback, name, selection))
                model, fallback = _fit_point(name, fit, config)
                distribution = MinutesDistribution.fit(validation, _point(model, fallback, name, validation))
                final = distribution.predict(test, _point(model, fallback, name, test))
            reports[name] = {"status": "historically_evaluated", "selection": _evaluate_projection(selection, development),
                             "holdout": _evaluate_projection(test, final), "elapsed_seconds": time.monotonic() - started}
            predictions[name] = final
    # Select first on the development data, then inspect the untouched season.
    winner = min(predictions, key=lambda name: reports[name]["selection"]["summary"]["mae"])
    benchmark = predictions["weighted_recent_mean"].minutes_mean.to_numpy()
    actual = test.actual_minutes.to_numpy(dtype=float)
    for name, result in predictions.items():
        difference = abs(result.minutes_mean - actual) - abs(benchmark - actual)
        reports[name]["paired_mae_delta_vs_weighted_recent"] = float(difference.mean())
        reports[name]["paired_date_95pct"] = paired_day_bootstrap(test.game_date, difference)
    if availability is not None:
        participation, minutes = availability
        prospective = minutes
    else:
        participation, prospective = {}, None
    summary = {"status": "shadow_experiment", "production_promotion": False,
               "selection_winner": winner, "models": reports, "availability": participation,
               "prospective_minutes": prospective, "dates": {key: [segment.game_date.min().date().isoformat(),
                   segment.game_date.max().date().isoformat(), len(segment)] for key, segment in
                   (("fit", fit), ("calibration", validation), ("selection", selection), ("heldout", test))},
               "maximum_fit_rows": config.max_train_rows, "threads": config.threads,
               "elapsed_seconds": time.monotonic() - start,
               "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
               "conditional_on_participation": True, "interval_nominal_coverage": .8,
               "quantile_point_statistic": "median",
               "scope": "Final comparison on the local 2026–27 archive extension after Spring 2026 model selection. "
                        "Only immutable earlier-date seed boxes contribute to predictors. Historical replay does not "
                        "establish when public tracking, injury or lineup reports were available."}
    return summary


def _actual_participation(players, records):
    """Treat absence from a final box or a different team as unresolved."""
    columns = ["game_id", "player_id", "team_id", "revision"]
    actual = (players.reindex(columns=[*columns, "played", "minutes"]).drop_duplicates(columns, keep="last")
              .rename(columns={"revision": "box_revision", "minutes": "actual_minutes"}))
    return records.merge(actual, on=["game_id", "player_id", "team_id", "box_revision"], how="left", validate="m:1")


def _availability_scores(frame):
    known = frame.loc[frame.played.notna()].sort_values("game_date")
    by_state = []
    for status, group in known.groupby("availability", dropna=False):
        played = group.played.astype(bool)
        by_state.append({"designation": status, "n": len(group), "played": int(played.sum()),
                         "rate": float(played.mean())})
    result = {"roster_records": len(frame), "verified_participation": len(known), "unresolved": len(frame) - len(known),
              "by_status": by_state, "dates": int(known.game_date.nunique()), "out_of_sample": None}
    dates = pd.Index(known.game_date.unique()).sort_values()
    if len(dates) < 8:
        return result | {"status": "insufficient_independent_dates", "minimum_dates": 8}
    boundary = dates[max(5, len(dates) - max(3, len(dates) // 3))]
    test = known.loc[known.game_date.ge(boundary)]
    fit = known.loc[known.game_date.lt(boundary) & known.evaluated_at.lt(test.cutoff_at.min())]
    if len(fit) < 100 or len(test) < 40 or fit.game_date.nunique() < 5 or fit.played.nunique() < 2:
        return result | {"status": "insufficient_prior_confirmed_labels"}
    base = (fit.played.astype(bool).sum() + 1) / (len(fit) + 2)
    groups = fit.assign(y=fit.played.astype(bool)).groupby("availability").y.agg(["sum", "count"])
    probabilities = ((groups["sum"] + 24 * base) / (groups["count"] + 24)).to_dict()
    actual = test.played.to_numpy(dtype=int)
    prediction = test.availability.map(probabilities).fillna(base).to_numpy(dtype=float)
    result["out_of_sample"] = {"from": str(boundary), "fit_rows": len(fit), "test_rows": len(test),
                               "pooled_rate": probability_metrics(actual, np.full(len(test), base)),
                               "designation_rate": probability_metrics(actual, prediction)}
    return result | {"status": "shadow_experiment"}


def _official_minutes_projections(root, rows):
    fields = ["snapshot_id", "game_id", "player_id", "game_date", "actual_minutes", "historical_minutes"]
    references = rows[fields].copy()
    phase3 = []
    for row in rows.itertuples(index=False):
        for projection in row.captured.get("phase3_projections", {}).get("regression:minutes", []):
            if projection.get("expected") is not None:
                phase3.append({"snapshot_id": row.snapshot_id, "game_id": row.game_id, "player_id": row.player_id,
                               "name": f'phase3_{projection.get("role", "unknown")}',
                               "model_version": projection.get("version"), **{field: projection.get(field)
                               for field in ("expected", "lower", "upper")}})
    phase4 = []
    path = Path(root) / "phase4" / "analyses.sqlite3"
    if path.is_file() and not references.empty:
        snapshot_ids = references.snapshot_id.unique().tolist()
        markers = ",".join("?" for _ in snapshot_ids)
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for snapshot_id, game_id, body in db.execute(
                    f"SELECT snapshot_id, game_id, body FROM analyses WHERE snapshot_id IN ({markers})", snapshot_ids):
                capture = json.loads(zlib.decompress(body))
                for player in capture.get("players", []):
                    distribution = player.get("minutes") or {}
                    if distribution.get("mean") is not None:
                        phase4.append({"snapshot_id": snapshot_id, "game_id": game_id, "player_id": player["player_id"],
                                       "name": "phase4_saved_distribution",
                                       "model_version": player.get("model_version"),
                                       "expected": distribution["mean"], "lower": distribution.get("lower"),
                                       "upper": distribution.get("upper")})
    matched = [item for item in (*phase3, *phase4) if all(
        isinstance(item.get(field), Real) and np.isfinite(item[field]) for field in ("expected", "lower", "upper"))]
    if not matched:
        return {}
    source = references.merge(pd.DataFrame(matched), on=fields[:3], how="inner", validate="1:m")
    results = {}
    for (name, version), group in source.groupby(["name", "model_version"], dropna=False):
        held = group.dropna(subset=["actual_minutes", "historical_minutes"])
        delta = abs(held.expected - held.actual_minutes) - abs(held.historical_minutes - held.actual_minutes)
        key = f"{name}:{version}" if pd.notna(version) else name
        results[key] = {"model_version": str(version) if pd.notna(version) else None,
                         "dates": sorted(held.game_date.unique()),
                         "score": regression_metrics(held.actual_minutes, held.expected, lower=held.lower, upper=held.upper),
                         "matched_recent_minutes": regression_metrics(held.actual_minutes, held.historical_minutes),
                         "paired_date_95pct": paired_day_bootstrap(held.game_date, delta)}
    return results


def prospective_minutes(root, cutoff):
    """Evaluate saved own-history projections and official availability on verified revisions."""
    path = Path(root) / "predictions.sqlite3"
    if not path.is_file():
        return {"status": "unavailable"}, {"status": "unavailable"}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = pd.read_sql_query("""
            SELECT g.game_id, g.game_date, s.id AS snapshot_id, s.cutoff_at, pl.player_id, pl.team_id, pl.availability,
                   pl.player, b.box_revision, b.evaluated_at
              FROM games g JOIN snapshots s ON s.id=g.official_snapshot_id
              JOIN players pl ON pl.payload_id=s.payload_id
              JOIN evaluation_batches b ON b.id=(
                SELECT MAX(e.id) FROM evaluation_batches e
                WHERE e.game_id=g.game_id AND julianday(e.evaluated_at)<=julianday(?))
             WHERE s.stage='final' AND julianday(s.created_at)<julianday(s.scheduled_tipoff_at)
               AND julianday(s.cutoff_at)<julianday(s.scheduled_tipoff_at)
               AND (g.actual_tipoff_at IS NULL OR julianday(s.created_at)<julianday(g.actual_tipoff_at))
            """, db, params=(timestamp(cutoff).isoformat(),))
    if rows.empty:
        return {"status": "unavailable"}, {"status": "unavailable"}
    players = ParquetStore(root).view().read("players")
    rows = _actual_participation(players, rows)
    rows[["cutoff_at", "evaluated_at"]] = rows[["cutoff_at", "evaluated_at"]].apply(
        lambda s: pd.to_datetime(s, utc=True, format="mixed"))
    rows["captured"] = [json.loads(value).get("context_features") or {} for value in rows.player]
    rows["historical_minutes"] = [capture.get("recent_minutes_mean_10") for capture in rows.captured]
    rows["historical_minutes"] = pd.to_numeric(rows.historical_minutes, errors="coerce")
    valid = rows.loc[rows.played.eq(True) & rows.actual_minutes.notna() & rows.historical_minutes.notna()]
    return _availability_scores(rows), {"status": "genuine_prospective_reference", "dates": sorted(valid.game_date.unique()),
            "saved_recent_minutes": regression_metrics(valid.actual_minutes, valid.historical_minutes),
            "models": _official_minutes_projections(root, valid),
            "excluded": len(rows) - len(valid), "source": "Exact official roster and original minutes projections"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projections", type=Path, help="Optional locally cached OOF research features")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-fit-rows", type=int, default=25_000)
    args = parser.parse_args()
    cutoff = timestamp(utc_now())
    config = TrainingConfig(threads=args.threads, max_train_rows=args.max_fit_rows)
    frame = archival_features(args.root, cutoff)
    if args.projections:
        projections, provenance = expanding_projection(frame, config)
        atomic_bytes(args.projections, projections.to_parquet(index=False))
    else:
        provenance = []
    report = minutes_benchmark(frame, config, availability=prospective_minutes(args.root, cutoff))
    report["cutoff"] = cutoff.isoformat()
    report["oof_folds"] = provenance
    atomic_bytes(args.output, (json.dumps(report, indent=2, default=str, allow_nan=False) + "\n").encode())
    print(args.output)


if __name__ == "__main__":
    main()
