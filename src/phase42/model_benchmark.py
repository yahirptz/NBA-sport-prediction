"""Reproducible historical comparisons of the Phase 4.2 research models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase1.validation import TEAM_IDS
from src.phase3.dataset import build_dataset
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import probability_metrics, regression_metrics
from src.phase42.models import BASIC_FEATURES, TEAM_FEATURES, _fit_density, _matrix, _samples, team_design, team_history

PLAYER_TARGETS = ("pts", "reb", "oreb", "dreb", "ast", "fg3m", "fg3a", "ftm", "fta", "ft_pct", "fgm", "fga",
                  "stl", "blk", "tov", "minutes", "pts_reb_ast", "pts_reb", "pts_ast", "reb_ast", "stl_blk")
SPECIALIZED_LINES = {"ftm": (2, 4, 6), "fta": (3, 5, 7), "double_double": (1,), "triple_double": (1,)}
PLAYER_CONTEXT = ("opponent_points_allowed_10", "opponent_rebounds_allowed_10", "opponent_assists_allowed_10",
                  "days_rest", "back_to_back", "prior_team_minutes_5", "workload_minutes_7d")
POSITIVE = {"home_score": (1, 0), "away_score": (0, 1), "margin": (1, -1), "total": (1, 1)}
LINES = {"home_moneyline": ("margin", 0), "home_minus_4.5": ("margin", 4.5), "home_plus_4.5": ("margin", -4.5),
         "home_minus_3": ("margin", 3), "game_total_225.5": ("total", 225.5), "game_total_220": ("total", 220),
         "home_total_110.5": ("home_score", 110.5), "away_total_110.5": ("away_score", 110.5)}


def _paired_dates(source, actual, candidate, baseline, *, binary=False):
    known = np.isfinite(actual) & np.isfinite(candidate) & np.isfinite(baseline)
    if not known.any():
        return {}
    observed = np.asarray(actual)[known]
    difference = (candidate[known] - observed, baseline[known] - observed)
    loss = difference[0] ** 2 - difference[1] ** 2 if binary else abs(difference[0]) - abs(difference[1])
    return {"n": int(known.sum()), "candidate_minus_baseline": float(np.mean(loss)),
            "paired_day_cluster_95pct": paired_day_bootstrap(np.asarray(source)[known], loss)}


def _elo(prior, test):
    outcomes = prior.sort_values("available_at", kind="stable").to_dict("records")
    ratings, place, probabilities = {}, 0, []

    def chance(game):
        h = ratings.get(game["home_team_id"], 1500.)
        a = ratings.get(game["away_team_id"], 1500.)
        home_strength = 0. if game.get("neutral_site") else 62.
        return 1. / (1. + 10. ** ((a - h - home_strength) / 400.))

    for game in test.to_dict("records"):
        while place < len(outcomes) and outcomes[place]["available_at"] <= game["feature_cutoff"]:
            past = outcomes[place]
            adjustment = 20. * (int(past["home_pts"] > past["away_pts"]) - chance(past))
            for team, step in ((past["home_team_id"], adjustment), (past["away_team_id"], -adjustment)):
                ratings[team] = ratings.get(team, 1500.) + step
            place += 1
        probabilities.append(chance(game))
    return np.asarray(probabilities)


def _team_scores(observed, dates, predictions, residuals, samples, seed):
    project = {name: [] for name in POSITIVE}
    thresholds = {name: [] for name in LINES}
    for idx, score in enumerate(predictions):
        draws = _samples(score, residuals, samples, seed + idx)
        outcome = {key: draws @ np.asarray(weights) for key, weights in POSITIVE.items()}
        for name, values in outcome.items():
            low, high = np.quantile(values, [.10, .90])
            project[name].append((values.mean(), low, high))
        for name, (field, threshold) in LINES.items():
            values = outcome[field]
            thresholds[name].append((float(np.mean(values > threshold)), float(np.mean(values == threshold))))
    score_report = {}
    for name, values in project.items():
        point, low, high = np.asarray(values).T
        score_report[name] = regression_metrics(observed[name], point, lower=low, upper=high)
    condition_report, probabilities = {}, {}
    for name, values in thresholds.items():
        field, level = LINES[name]
        probability, pushes = np.asarray(values).T
        actual = observed[field]
        probabilities[name] = probability
        condition_report[name] = probability_metrics(actual > level, probability) | {
            "mean_push_probability": float(pushes.mean()), "observed_push_rate": float(np.mean(actual == level)),
            "events": len(dates),
        }
    return {"projection": score_report, "conditions": condition_report}, probabilities


def team_benchmark(history, *, start, end, samples=1_000, seed=42):
    design = team_design(history)
    if design.empty:
        return {"status": "unavailable", "reason": "no valid team matchups"}
    begin, finish = pd.Timestamp(start), pd.Timestamp(end)
    held = design.loc[design.game_date.between(begin, finish)].copy()
    if held.empty:
        return {"status": "unavailable", "reason": "no team fixtures in the selected holdout"}
    prior = design.loc[design.game_date.lt(begin) & design.available_at.lt(held.feature_cutoff.min())]
    dates = sorted(prior.game_date.unique())
    if len(dates) < 30:
        return {"status": "unavailable", "reason": "insufficient fit and calibration dates"}
    train_end = dates[int(len(dates) * .8)]
    observed = {key: held[["home_pts", "away_pts"]].to_numpy(dtype=float) @ np.asarray(weights) for key, weights in POSITIVE.items()}
    results, probabilities = {}, {}
    for name, columns in (("score_history_ridge", BASIC_FEATURES), ("team_rates_rest_ridge", TEAM_FEATURES)):
        model, fill, residuals, trained = _fit_density(prior, train_end, columns)
        matrix = _matrix(held, columns, fill)
        report, probability = _team_scores(observed, held.game_date, model.predict(matrix), residuals[-1200:], samples, seed)
        results[name] = report | {"trained_through": trained, "calibration_games": len(residuals)}
        probabilities[name] = probability
    fast = _elo(history, held)
    y = observed["margin"] > 0
    results["elo"] = {"conditions": {"home_moneyline": probability_metrics(y, fast)}}
    paired = {}
    for name, (field, line) in LINES.items():
        paired[name] = _paired_dates(held.game_date, observed[field] > line, probabilities["team_rates_rest_ridge"][name],
                                      probabilities["score_history_ridge"][name], binary=True)
    return {"status": "historically_evaluated_research", "window": [start, end], "fit_games": int(prior.game_date.lt(train_end).sum()),
            "holdout_games": len(held), "holdout_dates": int(held.game_date.nunique()), "eligible_revisions": len(history),
            "coverage": len(held) / max(1, int(history.game_date.between(begin, finish).sum())), "simulation_samples": samples,
            "calibration_first_date": pd.Timestamp(train_end).date().isoformat(), "models": results,
            "paired_advanced_minus_basic_brier": paired}


def _player_fit(train, label, columns, *, classification=False, line=None):
    y = pd.to_numeric(train[label], errors="coerce").to_numpy(dtype=float)
    known = np.flatnonzero(np.isfinite(y))
    if len(known) < 30:
        raise ValueError("Insufficient verified fitted player outcomes")
    if classification:
        y = y >= line
        if len(np.unique(y[known])) != 2:
            raise ValueError("Both forecast classes are required during fit")
    frame = train.iloc[known]
    fill = frame.reindex(columns=columns).median().fillna(0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=150) if classification else Ridge(alpha=40))
    with threadpool_limits(limits=2):
        model.fit(_matrix(frame, columns, fill), y[known])

    def predict(values):
        design = _matrix(values, columns, fill)
        if classification:
            return model.predict_proba(design)[:, 1]
        return np.clip(model.predict(design), 0, 1 if label == "actual_ft_pct" else None)

    return predict


def _player_columns(target, context=False):
    features = ["home", "games_prior", "prior_team_games", "mean_minutes_10", f"last_{target}", f"mean_{target}_10",
                f"ewm_{target}_10", f"season_{target}"]
    opportunities = {
        "pts": ("fga", "fg3a", "fta", "ft_pct"), "ftm": ("fta", "fga", "ft_pct"), "fta": ("fga", "ftm", "ft_pct"),
        "ft_pct": ("fta", "ftm"), "fg3m": ("fg3a", "fga"), "reb": ("oreb", "dreb"), "oreb": ("reb", "fga"),
        "dreb": ("reb", "oreb"), "ast": ("tov", "fga"), "blk": ("reb", "stl"), "stl": ("blk", "tov"), "tov": ("ast", "fga"),
    }
    if context:
        features += [*PLAYER_CONTEXT, *(f"mean_{stat}_10" for stat in opportunities.get(target, ())), "mean_started_10"]
    return tuple(dict.fromkeys(features))


def _chronological_minutes(fit, other):
    dates = sorted(fit.game_date.unique())
    set_index = np.array_split(np.arange(len(dates)), 5)
    estimate = np.full(len(fit), np.nan)
    columns = _player_columns("minutes", context=True)
    folds = []
    for fold in set_index[1:]:
        if not len(fold):
            continue
        before, after = dates[fold[0]], dates[fold[-1]]
        early, period = fit.game_date.lt(before), fit.game_date.between(before, after)
        if early.sum() < 30 or not period.any():
            continue
        estimate[period.to_numpy()] = _player_fit(fit.loc[early], "actual_minutes", columns)(fit.loc[period])
        folds.append({"trained_through": fit.loc[early, "game_date"].max().date().isoformat(),
                      "first_predicted": pd.Timestamp(before).date().isoformat(), "rows": int(period.sum())})
    all_fit = _player_fit(fit, "actual_minutes", columns)
    return [fit.assign(projected_minutes=estimate), *(frame.assign(projected_minutes=all_fit(frame)) for frame in other)], folds


def _shared_slices(frame, start, end):
    dates = sorted(frame.loc[frame.game_date.lt(start), "game_date"].unique())
    if len(dates) < 25:
        raise ValueError("Insufficient training dates for player ablation")
    boundary = pd.Timestamp(dates[int(len(dates) * .8)])
    return frame.loc[frame.game_date.lt(boundary)].copy(), frame.loc[frame.game_date.between(boundary, start, inclusive="left")].copy(), frame.loc[
        frame.game_date.between(start, end)].copy()


def _classification_trial(fit, validation, held, target, line):
    actual = held[f"actual_{target}"].to_numpy(dtype=float)
    known = np.isfinite(actual)
    result = {}
    try:
        p = _player_fit(fit, f"actual_{target}", _player_columns(target, context=True), classification=True, line=line)
    except ValueError as error:
        return {"status": "unavailable", "reason": str(error)}
    raw = p(held)
    result["dedicated_logistic"] = probability_metrics(actual[known] >= line, raw[known])
    base_label = {("ftm", 4): "hit_ftm_10", ("fta", 5): "hit_fta_10"}.get((target, line))
    if base_label:
        baseline = held[base_label].to_numpy(dtype=float)
        result["recent_hit_rate"] = probability_metrics(actual[known] >= line, baseline[known])
    if target in {"double_double", "triple_double"}:
        baseline = held[f"ewm_{target}_10"].to_numpy(dtype=float)
        result["empirical_binary_rate"] = probability_metrics(actual[known] >= line, baseline[known])
    observed = pd.to_numeric(validation[f"actual_{target}"], errors="coerce").to_numpy(dtype=float)
    observed_known = np.isfinite(observed)
    labels = observed[observed_known] >= line
    if len(labels) >= 100 and len(np.unique(labels)) == 2:
        prop = p(validation)[observed_known]
        transform = lambda values: np.log(np.clip(values, 1e-5, 1 - 1e-5) / np.clip(1 - values, 1e-5, 1))[:, None]
        with threadpool_limits(limits=2):
            calibrator = LogisticRegression(C=8, max_iter=150).fit(transform(prop), labels)
        result["heldout_platt_trial"] = probability_metrics(actual[known] >= line, calibrator.predict_proba(transform(raw[known]))[:, 1])
    return result


def _lagged_zones(frame, shots, index, prefix):
    is_rim = shots.zone.eq("restricted_area")
    is_corner = shots.zone.isin(("left_corner_three", "right_corner_three"))
    flags = shots.assign(attempts=1, rim=is_rim.astype(int), corner=is_corner.astype(int),
                         rim_made=(is_rim & shots.made.eq(True)).astype(int),
                         corner_made=(is_corner & shots.made.eq(True)).astype(int))
    measures = ["attempts", "rim", "corner", "rim_made", "corner_made"]
    totals = flags.groupby([index, "game_date", "game_id"], as_index=False)[measures].sum().sort_values([index, "game_date", "game_id"])
    window = totals.groupby(index, sort=False)[measures].rolling(12, min_periods=5).sum().reset_index(level=0, drop=True)
    totals[prefix + "sample"] = window.attempts
    totals[prefix + "rim_share"] = window.rim / window.attempts.where(window.attempts.gt(0))
    totals[prefix + "corner_share"] = window.corner / window.attempts.where(window.attempts.gt(0))
    totals[prefix + "rim_accuracy"] = window.rim_made / window.rim.where(window.rim.gt(0))
    totals[prefix + "corner_accuracy"] = window.corner_made / window.corner.where(window.corner.gt(0))
    features = [name for name in totals if name.startswith(prefix)]
    return pd.merge_asof(frame.sort_values("game_date"), totals[[index, "game_date", *features]].sort_values("game_date"),
                         on="game_date", by=index, allow_exact_matches=False), features


def shot_location_ablation(frame, shots, start, end):
    """Explore real earlier-game zone patterns without claiming archived forecasts."""
    if shots.empty:
        return {"status": "unavailable", "reason": "no validated located shots"}
    fields = ["game_id", "game_date", "player_id", "opponent_id", "zone", "made", "retrieved_at"]
    shots = shots.loc[shots.zone.notna(), fields].copy()
    shots["game_date"] = pd.to_datetime(shots.game_date.astype("string").str[:10], format="%Y-%m-%d", errors="coerce")
    shots = shots.dropna(subset=["game_date", "player_id", "opponent_id"])
    if shots.empty:
        return {"status": "unavailable", "reason": "no valid team/player shot alignment"}
    shots = shots.astype({"player_id": "int64", "opponent_id": "int64"})
    first, last = shots.game_date.min(), min(shots.game_date.max(), pd.Timestamp(end))
    split = max(pd.Timestamp(start), first + (last - first) * .50).normalize()
    rows = frame.loc[frame.game_date.between(first, last)].copy()
    rows["opponent_id"] = rows.opponent.map(TEAM_IDS | {"SAS": TEAM_IDS["SAN"]})
    rows = rows.dropna(subset=["opponent_id"]).astype({"player_id": "int64", "opponent_id": "int64"})
    located, offense = _lagged_zones(rows, shots, "player_id", "player_zone_")
    located, defense = _lagged_zones(located, shots, "opponent_id", "opponent_zone_")
    supported = located.player_zone_sample.ge(24) & located.opponent_zone_sample.ge(150)
    fit, held = located.loc[supported & located.game_date.lt(split)], located.loc[supported & located.game_date.ge(split)]
    report = {"source_games": int(shots.game_id.nunique()), "located_shots": len(shots), "fit_rows": len(fit), "holdout_rows": len(held),
              "release_status": "experimental retrospective", "heldout_from": split.date().isoformat(),
              "earliest_local_retrieval": str(shots.retrieved_at.min()),
              "scope": "strictly earlier observed game dates with archive rows collected later; historical availability unverified"}
    if min(len(fit), len(held)) < 300:
        return report | {"status": "unavailable", "reason": "insufficient earlier-shot and held-out player coverage"}
    base = _player_columns("pts", context=True)
    ordinary = _player_fit(fit, "actual_pts", base)(held)
    only_offense = _player_fit(fit, "actual_pts", (*base, *offense))(held)
    both = _player_fit(fit, "actual_pts", (*base, *offense, *defense))(held)
    target = held.actual_pts.to_numpy(dtype=float)
    return report | {"status": "historical_reconstruction", "same_rows": len(held),
                     "box_context": regression_metrics(target, ordinary), "add_offensive_zones": regression_metrics(target, only_offense),
                     "add_offense_and_defense_zones": regression_metrics(target, both),
                     "paired_zone_vs_box_mae": _paired_dates(held.game_date, target, both, ordinary)}


def player_benchmark(view, *, start, end, cutoff, shots=None):
    dataset = build_dataset(view, cutoff, include_operational=False)
    prepared = dataset.frame
    if prepared.empty:
        return {"status": "unavailable", "reason": "no archival seed labels"}
    prepared = prepared.loc[prepared.games_prior.ge(5)].copy()
    fit, validation, held = _shared_slices(prepared, pd.Timestamp(start), pd.Timestamp(end))
    if held.empty:
        return {"status": "unavailable", "reason": "no player labels on holdout dates"}
    (fit_minutes, validation_minutes, held_minutes), minute_folds = _chronological_minutes(fit, (validation, held))
    report, points = {}, {}
    for target in PLAYER_TARGETS:
        column = f"actual_{target}"
        actual = held[column].to_numpy(dtype=float)
        reference = held[f"mean_{target}_10"].to_numpy(dtype=float)
        details = {"recent_average": regression_metrics(actual, reference)}
        for name, contextual in (("history_ridge", False), ("team_context_ridge", True)):
            columns = _player_columns(target, context=contextual)
            predict = _player_fit(fit, column, columns)
            estimated = predict(held)
            residuals = validation[column].to_numpy(dtype=float) - predict(validation)
            low_gap, high_gap = np.nanquantile(residuals, [.1, .9])
            bounds = (0, 1) if target == "ft_pct" else (0, None)
            details[name] = regression_metrics(actual, estimated, lower=np.clip(estimated + low_gap, *bounds),
                                                upper=np.clip(estimated + high_gap, *bounds))
            if contextual:
                points[target] = estimated
                details["paired_context_vs_recent_mae"] = _paired_dates(held.game_date, actual, estimated, reference)
        if target in {"pts", "ftm", "fta", "ast", "reb", "fg3m"}:
            columns = (*_player_columns(target, context=True), "projected_minutes")
            known = fit_minutes.projected_minutes.notna()
            model = _player_fit(fit_minutes.loc[known], column, columns)
            estimate = model(held_minutes)
            errors = validation_minutes[column].to_numpy(dtype=float) - model(validation_minutes)
            low, high = np.nanquantile(errors, [.1, .9])
            details["minutes_oof_ridge"] = regression_metrics(actual, estimate, lower=np.maximum(0, estimate + low),
                                                               upper=np.maximum(0, estimate + high))
        report[target] = details
    minutes = pd.to_numeric(held.mean_minutes_10, errors="coerce")
    by_role = {}
    for name, mask in (("under_15", minutes.lt(15)), ("15_to_24", minutes.between(15, 25, inclusive="left")),
                       ("25_or_more", minutes.ge(25))):
        by_role[name] = regression_metrics(held.loc[mask, "actual_minutes"], points["minutes"][mask.to_numpy()])
    component_ftm = points["fta"] * points["ft_pct"]
    component_points = 2 * np.maximum(0, points["fgm"] - points["fg3m"]) + 3 * np.minimum(points["fgm"], points["fg3m"]) + component_ftm
    report["ftm"]["opportunities_x_conversion"] = regression_metrics(held.actual_ftm, component_ftm)
    report["pts"]["scoring_components"] = regression_metrics(held.actual_pts, component_points)
    report["minutes"]["by_recent_minutes_band"] = by_role
    classification = {f"{target}:{line}": _classification_trial(fit, validation, held, target, line)
                      for target, levels in SPECIALIZED_LINES.items() for line in levels}
    return {"status": "historically_evaluated_research", "window": [start, end], "fit_rows": len(fit),
            "calibration_rows": len(validation), "holdout_players": int(held.player_id.nunique()), "holdout_rows": len(held),
            "holdout_dates": int(held.game_date.nunique()), "holdout_coverage": len(held) / max(1, int(dataset.frame.game_date.between(start, end).sum())),
            "regression": report, "classification": classification, "minutes_oof_folds": minute_folds,
            "shot_location_ablation": shot_location_ablation(prepared, shots, start, end) if shots is not None else {"status": "unavailable"},
            "scope": "archived same-day-excluded played box scores; no retrospective injury/tracking inputs"}


def model_benchmark(root, *, cutoff, start="2025-10-21", end="2026-04-12", samples=1_000, shot_root=None):
    from src.phase42.advanced import read_advanced

    cutoff = timestamp(cutoff)
    view = ParquetStore(root).view()
    shot_view = ParquetStore(shot_root).view() if shot_root else view
    return {"recorded_at": cutoff.isoformat(), "team": team_benchmark(team_history(view, cutoff), start=start, end=end, samples=samples),
            "player": player_benchmark(view, start=start, end=end, cutoff=cutoff, shots=read_advanced(shot_view, "shots", cutoff))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--start", default="2025-10-21")
    parser.add_argument("--end", default="2026-04-12")
    parser.add_argument("--samples", type=int, default=1_000)
    parser.add_argument("--shot-root", type=Path, help="Read a separate verified shot archive without modifying it")
    arguments = parser.parse_args()
    if not 100 <= arguments.samples <= 10_000 or pd.Timestamp(arguments.start) >= pd.Timestamp(arguments.end):
        parser.error("Use a chronological date range and at least 100 and at most 10,000 team simulations per game")
    result = model_benchmark(arguments.root, cutoff=utc_now(), start=arguments.start, end=arguments.end, samples=arguments.samples,
                             shot_root=arguments.shot_root)
    target = arguments.root / "phase42" / "model-benchmark.json"
    atomic_bytes(target, json.dumps(result, sort_keys=True, allow_nan=False, ensure_ascii=False, default=str, indent=2).encode())
    print(str(target))


if __name__ == "__main__":
    main()
