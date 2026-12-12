"""Shadow team forecast benchmark with point-in-time opponent-adjusted ratings."""
import argparse
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase3.training import probability_metrics
from src.phase42.model_benchmark import LINES, POSITIVE, _elo, _paired_dates, _team_scores
from src.phase42.models import (
    BASIC_FEATURES, TEAM_FEATURES, _box_rates, _fit_density, _matrix, _samples, team_design, team_history,
)


SIDES = ("home", "away")
RATINGS = ("adjusted_offense", "adjusted_defense", "adjusted_pace")
ADJUSTED_FEATURES = tuple(f"{side}_{name}" for side in SIDES for name in RATINGS) + (
    "league_scoring_rate", "league_possession_rate",
)
RATING_HALF_LIFE = 85
RATING_STEP = .065
LEAGUE_STEP = .002
HOME_RATE_ADVANTAGE = 2.6


@dataclass(frozen=True)
class _Rating:
    day: pd.Timestamp
    offense: float = 0.
    defense: float = 0.
    pace: float = 0.

    def at(self, day):
        # Once a past observation is released late it enters at its discounted
        # weight. Existing ratings never travel back to the game's earlier day.
        carry = .5 ** (max(0, (day - self.day).days) / RATING_HALF_LIFE)
        return _Rating(day, self.offense * carry, self.defense * carry, self.pace * carry)


def _box_inputs(history):
    if history.empty:
        return []
    live = _box_rates(history)
    live["game_date"] = pd.to_datetime(live.game_date).dt.normalize()
    live["ready_at"] = pd.to_datetime(live.available_at, utc=True)
    following_day = (live.game_date + pd.Timedelta(days=1)).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    live.loc[live.ready_at.lt(following_day), "ready_at"] = following_day
    fields = ["game_id", "game_date", "ready_at", "home_team_id", "away_team_id",
              "home_pts", "away_pts", "neutral_site", "pace"]
    return live[fields].dropna(subset=["game_date", "ready_at"]).sort_values(["ready_at", "game_id"]).to_dict("records")


def adjusted_team_features(history, queries):
    """Build ratings from completed, available boxes only, in publication order.

    Offense and defense update together from each side's deviation from its
    opponent-adjusted expected points per 100 possessions. Positive defensive
    ratings signify more points allowed. Pace uses the same box possession
    formula as Phase 4.2. Individual game effects are shrunk by a small update,
    clipped for outliers, and decayed toward league averages over calendar time.
    """
    features = []
    if queries.empty:
        return pd.DataFrame(columns=["game_id", *ADJUSTED_FEATURES])
    published = iter(_box_inputs(history))
    current = next(published, None)
    ratings, league_points, league_pace = {}, 112., 99.
    for query in queries.sort_values(["feature_cutoff", "game_id"], kind="stable").to_dict("records"):
        cutoff = timestamp(query["feature_cutoff"])
        day = pd.Timestamp(query["game_date"]).normalize()
        while current is not None and current["ready_at"] < cutoff:
            game = current
            current = next(published, None)
            if game["game_date"] >= day or not isfinite(pace := game["pace"]):
                continue
            release_day = pd.Timestamp(game["ready_at"].tz_convert("America/New_York").date())
            weight = .5 ** (max(0, (release_day - game["game_date"]).days - 1) / RATING_HALF_LIFE)
            home, away = (game[f"{side}_team_id"] for side in SIDES)
            first = ratings.get(home, _Rating(release_day)).at(release_day)
            second = ratings.get(away, _Rating(release_day)).at(release_day)
            home_rate, away_rate = (100 * game[f"{side}_pts"] / pace for side in SIDES)
            if not all(isfinite(rate) for rate in (home_rate, away_rate)):
                continue
            advantage = 0. if game["neutral_site"] else HOME_RATE_ADVANTAGE
            home_error = home_rate - (league_points + first.offense + second.defense + advantage / 2)
            away_error = away_rate - (league_points + second.offense + first.defense - advantage / 2)
            home_shift, away_shift = np.clip([home_error, away_error], -35, 35) * RATING_STEP * weight
            pace_offset = float(np.clip(pace - league_pace, -20, 20))
            pace_weight = RATING_STEP * weight
            ratings[home] = _Rating(release_day, first.offense + home_shift, first.defense + away_shift,
                                    first.pace + pace_weight * (pace_offset - first.pace))
            ratings[away] = _Rating(release_day, second.offense + away_shift, second.defense + home_shift,
                                    second.pace + pace_weight * (pace_offset - second.pace))
            league_points += LEAGUE_STEP * weight * float(np.clip((home_rate + away_rate) / 2 - league_points, -35, 35))
            league_pace += LEAGUE_STEP * weight * pace_offset
        feature = {"game_id": query["game_id"], "league_scoring_rate": league_points, "league_possession_rate": league_pace}
        for side in SIDES:
            state = ratings.get(query[f"{side}_team_id"], _Rating(day)).at(day)
            feature.update(dict(zip((f"{side}_{name}" for name in RATINGS),
                                    (state.offense, state.defense, state.pace), strict=True)))
        features.append(feature)
    return pd.DataFrame.from_records(features)


def compare_team_forecasts(history, *, start, end, samples=750, seed=42):
    """Evaluate predeclared team ablations on the same fixtures and sampling budget."""
    began = perf_counter()
    design = team_design(history)
    if design.empty:
        raise ValueError("No eligible verified team games")
    features = adjusted_team_features(history, design)
    design = design.merge(features, on="game_id", validate="1:1")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    held = design.loc[design.game_date.between(start, end)]
    if held.empty:
        raise ValueError("No verified games on the selected holdout")
    prior = design.loc[design.game_date.lt(start) & design.available_at.lt(held.feature_cutoff.min())]
    dates = sorted(prior.game_date.unique())
    if len(dates) < 30:
        raise ValueError("Insufficient chronological fit and residual calibration dates")
    train_end = dates[int(.8 * len(dates))]
    observed = {name: held[["home_pts", "away_pts"]].to_numpy(dtype=float) @ np.asarray(weights)
                for name, weights in POSITIVE.items()}
    designs = {"score_history_ridge": BASIC_FEATURES, "team_rates_rest_ridge": TEAM_FEATURES,
               "adjusted_rates_ridge": ("neutral_site", "home_rest", "away_rest", *ADJUSTED_FEATURES),
               "team_and_adjusted_rates_ridge": (*TEAM_FEATURES, *ADJUSTED_FEATURES)}
    results, probabilities, means = {}, {}, {}
    for name, columns in designs.items():
        model, fill, residuals, trained = _fit_density(prior, train_end, columns)
        matrix = _matrix(held, columns, fill)
        estimate = model.predict(matrix)
        pool = residuals[-1200:]
        report, probabilities[name] = _team_scores(observed, held.game_date, estimate, pool, samples, seed)
        game_means = np.array([_samples(score, pool, samples, seed + idx).mean(axis=0)
                               for idx, score in enumerate(estimate)])
        means[name] = {key: game_means @ np.asarray(weights) for key, weights in POSITIVE.items()}
        results[name] = report | {"trained_through": trained, "calibration_games": len(pool)}
    result = observed["margin"] > 0
    elo = _elo(history, held)
    results["elo"] = {"conditions": {"home_moneyline": probability_metrics(result, elo)}}
    results["even_win_probability"] = {"conditions": {"home_moneyline": probability_metrics(result, np.full(len(held), .5))}}

    baseline = "team_rates_rest_ridge"
    paired = {}
    for candidate in ("adjusted_rates_ridge", "team_and_adjusted_rates_ridge"):
        paired[candidate] = {
            "condition_brier": {
                cond: _paired_dates(held.game_date, observed[stat] > line, probabilities[candidate][cond],
                                    probabilities[baseline][cond], binary=True) for cond, (stat, line) in LINES.items()
            },
            "score_mae": {
                name: _paired_dates(held.game_date, observed[name], means[candidate][name], means[baseline][name])
                for name in POSITIVE
            },
            "home_moneyline_vs_elo": _paired_dates(held.game_date, result, probabilities[candidate]["home_moneyline"],
                                                   elo, binary=True),
        }
    return {"status": "shadow_research", "test_window": [start.date().isoformat(), end.date().isoformat()],
            "fit_games": int(prior.game_date.lt(train_end).sum()), "holdout_games": len(held),
            "holdout_dates": int(held.game_date.nunique()), "test_sample_coverage": len(held) / max(
                1, int(history.game_date.between(start, end).sum())),
            "calibration_from": pd.Timestamp(train_end).date().isoformat(),
            "calibration_through": prior.game_date.max().date().isoformat(),
            "simulation_samples": samples, "runtime_seconds": perf_counter() - began,
            "primary_metric": "home_moneyline Brier; additional market and score comparisons are exploratory",
            "data": "Regular-season verified first final revisions, 8 a.m. Eastern feature cutoffs, no market inputs",
            "models": results, "paired_against_team_rates": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--start", default="2026-11-24")
    parser.add_argument("--end", default="2026-12-10")
    parser.add_argument("--cutoff")
    parser.add_argument("--samples", type=int, default=750)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 100 <= args.samples <= 5000 or pd.Timestamp(args.start) >= pd.Timestamp(args.end):
        parser.error("Use an ordered holdout and 100 to 5,000 paired score simulations")
    cutoff = timestamp(args.cutoff) if args.cutoff else timestamp(utc_now())
    history = team_history(ParquetStore(args.root).view(), cutoff)
    result = compare_team_forecasts(history, start=args.start, end=args.end, samples=args.samples)
    atomic_bytes(args.output, json.dumps(result | {"data_cutoff": cutoff.isoformat()}, indent=2, allow_nan=False).encode())
    print(args.output)


if __name__ == "__main__":
    main()
