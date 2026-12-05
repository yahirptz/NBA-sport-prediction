"""Chronological benchmarks over true NBA outcomes without market-return estimates."""
from collections import Counter, defaultdict
from numbers import Integral
from time import perf_counter

import numpy as np
import pandas as pd

from src.evaluate import bootstrap
from src.phase1.features import LEGACY_FINAL_HOUR
from src.phase2.targets import OPERATORS
from src.phase3.distribution import (
    EASTERN, OutcomeDistribution, _local_day, _prepare, _probability_metrics, _projection_metrics,
)
from src.phase4.joint import (
    DEFAULT_SIMULATIONS, MODEL_VERSIONS, PHASE3_METHOD, PHASE4_METHOD, SIMULATION_COUNTS,
    JointAnalysis, PropLeg, _draw_distribution, combination_issues,
)

EVENTS = {
    "points_15_rebounds_5": (("pts", ">=", 15), ("reb", ">=", 5)),
    "points_25_assists_5": (("pts", ">=", 25), ("ast", ">=", 5)),
    "threes_2_points_20_5": (("fg3m", ">=", 2), ("pts", ">", 20.5)),
    "assists_under_4_5_rebounds_6": (("ast", "<", 4.5), ("reb", ">=", 6)),
    "points_20_rebounds_5_assists_3": (("pts", ">=", 20), ("reb", ">=", 5), ("ast", ">=", 3)),
    "pra_over_30_5_rebounds_6_threes_under_2_5": (
        ("pts_reb_ast", ">", 30.5), ("reb", ">=", 6), ("fg3m", "<", 2.5),
    ),
    "steals_1_blocks_1_turnovers_under_2_5": (
        ("stl", ">=", 1), ("blk", ">=", 1), ("tov", "<", 2.5),
    ),
    "minutes_over_25_points_15_rebounds_5_assists_3": (
        ("minutes", ">", 25), ("pts", ">=", 15), ("reb", ">=", 5), ("ast", ">=", 3),
    ),
    "points_20_threes_2_assists_4_turnovers_under_3_5": (
        ("pts", ">=", 20), ("fg3m", ">=", 2), ("ast", ">=", 4), ("tov", "<", 3.5),
    ),
    "points_10_rebounds_4_steals_1_blocks_1": (
        ("pts", ">=", 10), ("reb", ">=", 4), ("stl", ">=", 1), ("blk", ">=", 1),
    ),
}
SELECTION_MENU = (("pts", ">=", 15), ("reb", ">=", 5), ("ast", ">=", 3), ("fg3m", ">=", 2),
                  ("tov", "<", 3.5), ("stl", ">=", 1))
SELECTION_QUALITY = {"min_own_games": 10, "min_probability": .1,
                     "max_donor_interval_width": .5, "max_combinations": 3}
METHODS = (PHASE3_METHOD, "historical_joint", "independence", PHASE4_METHOD, "phase4_simulated")


def _actual(row, legs):
    return int(all(OPERATORS[leg.operator](row[leg.stat], leg.line) for leg in legs))


def selection_candidates(analysis):
    """Reproduce the published fixed-menu selection rule before any labels are read."""
    return analysis.generate(SELECTION_MENU, leg_counts=(2, 3, 4), **SELECTION_QUALITY)


def replay_labels(history, start, end, cutoff, max_queries):
    frame = history.loc[history.day.between(start, end) &
                        (history.available_at.isna() | history.available_at.le(cutoff))]
    total = len(frame)
    if total > max_queries:
        frame = frame.iloc[np.linspace(0, total - 1, max_queries, dtype=int)]
    return frame, total


def forecast_game(model, row):
    # The prior archive embargo keeps same-day and not-yet-observed outcomes out of the model.
    as_of = (row["day"] + pd.Timedelta(hours=LEGACY_FINAL_HOUR)).tz_localize(EASTERN).tz_convert("UTC")
    pregame = {key: row.get(key) for key in ("home", "opponent_id", "opponent")}
    return model.forecast(row["player_id"], cutoff=as_of, context=pregame)


def _score_row(row, legs, result):
    return {"actual": _actual(row, legs), "day": row["day"], "player_id": row["player_id"],
            "legs": len(legs), PHASE3_METHOD: result["phase3_joint"],
            "historical_joint": result["historical_joint"], "independence": result["independence"],
            PHASE4_METHOD: result["model_probability"], "phase4_simulated": result["probability"]}


def _metrics(rows):
    return {method: _probability_metrics([(row["actual"], row[method]) for row in rows]) for method in METHODS}


def _differences(rows):
    days = [row["day"] for row in rows]
    if len(set(days)) < 5:
        return {}
    actual = np.asarray([row["actual"] for row in rows])
    chosen = np.asarray([row["phase4_simulated"] for row in rows])
    differences = {}
    for method in METHODS[:-1]:
        estimate = np.asarray([row[method] for row in rows])
        statistics = bootstrap(days, actual, chosen, estimate, repetitions=399)
        row = next(item for item in statistics if item["metric"] == "brier"
                   and item["comparison"] == "model_minus_baseline")
        differences[method] = {key: val for key, val in row.items() if key not in ("metric", "comparison")}
    return differences


def _record_projection(rows, actual, summary):
    rows.append((actual, summary["mean"], summary["lower"], summary["upper"]))


def _context_comparison(rows):
    details = {}
    estimates = np.asarray(rows, dtype=object)
    if not len(estimates):
        return {}
    days, actual, with_context, role_only = estimates.T
    actual, with_context, role_only = map(lambda values: values.astype(float), (actual, with_context, role_only))
    details["recent_minutes_venue_opponent"] = _probability_metrics(list(zip(actual, with_context)))
    details["recent_minutes_only"] = _probability_metrics(list(zip(actual, role_only)))
    if len(set(days)) >= 5:
        paired = bootstrap(days, actual, with_context, role_only, repetitions=399)
        loss = next(item for item in paired if item["metric"] == "brier" and item["comparison"] == "model_minus_baseline")
        details["brier_difference_with_context_minus_minutes_only"] = {
            key: value for key, value in loss.items() if key not in {"metric", "comparison"}
        }
    return details


def _convergence(fixtures, events, seed):
    report = {}
    for count in SIMULATION_COUNTS:
        started = perf_counter()
        errors = []
        for forecast in fixtures:
            analysis = JointAnalysis(forecast, simulations=count, seed=seed)
            for legs in events:
                estimates = analysis._point_estimates(legs)
                errors.append(abs(estimates["probability"] - estimates["model_probability"]))
        report[str(count)] = {"player_games": len(fixtures), "evaluated_combinations": len(errors),
                              "seconds": perf_counter() - started,
                              "mean_absolute_monte_carlo_error": float(np.mean(errors)) if errors else None,
                              "max_absolute_monte_carlo_error": max(errors, default=None)}
    return report


def benchmark_joint(history, *, start, end, cutoff, max_queries=1_200, simulations=DEFAULT_SIMULATIONS,
                    seed=42, min_history=5, donor_history=None, events=None, assess_selection=True):
    """Score fixed and generated combinations using only donors known at each earlier forecast.

    Labels may use verified later revisions. For donation, supply a separate point-in-time
    revision view frozen at the start of the benchmark when the source has later repairs.
    """
    began = perf_counter()
    if isinstance(max_queries, bool) or not isinstance(max_queries, Integral) or max_queries < 1:
        raise ValueError("Benchmark query count must be a positive integer")
    if simulations not in SIMULATION_COUNTS:
        raise ValueError(f"Choose a simulation count from {SIMULATION_COUNTS}")
    model = OutcomeDistribution.fit(history if donor_history is None else donor_history, cutoff=cutoff,
                                    min_history=min_history)
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if start > end or end >= _local_day(model.cutoff):
        raise ValueError("Use ordered game dates ending before the verified dataset cutoff")
    recipes = {name: tuple(PropLeg.parse(leg) for leg in legs)
               for name, legs in (EVENTS if events is None else events).items()}
    if not recipes or any(combination_issues(legs) for legs in recipes.values()):
        raise ValueError("Benchmark events must each be a mathematically valid two- to four-leg combination")
    source_days = pd.to_datetime(history.game_date.astype("string").str[:10], errors="coerce")
    source_matches = source_days.between(start, end)
    if "played" in history:
        source_matches &= history.played.eq(True)
    labels = model._data if donor_history is None else _prepare(history)
    labels, valid_outcomes = replay_labels(labels, start, end, model.cutoff, max_queries)
    convergence_indices = set(np.linspace(0, len(labels) - 1, min(24, len(labels)), dtype=int))
    fixed = {name: [] for name in recipes}
    selected = []
    by_player = defaultdict(list)
    by_support = defaultdict(list)
    context_rows = []
    fixtures = []
    minutes = defaultdict(list)
    players = Counter()
    forecast_days = set()
    failure_reasons = Counter()
    samples_elapsed = 0
    for index, row in enumerate(labels.to_dict("records")):
        try:
            forecast = forecast_game(model, row)
        except ValueError as error:
            if not str(error).startswith("Insufficient verified history"):
                raise
            failure_reasons["insufficient_verified_history"] += 1
            continue
        samples_began = perf_counter()
        analysis = JointAnalysis(forecast, game_id=row["game_id"], simulations=simulations, seed=seed)
        samples_elapsed += perf_counter() - samples_began
        role_only = _draw_distribution(model.forecast(row["player_id"], cutoff=forecast.cutoff), PHASE4_METHOD)
        players[int(row["player_id"])] += 1
        forecast_days.add(row["day"])
        if index in convergence_indices:
            fixtures.append(forecast)
        support = "5–19" if forecast.own_games < 20 else "20–39" if forecast.own_games < 40 else "40+"
        for name, legs in recipes.items():
            score = _score_row(row, legs, analysis._point_estimates(legs))
            fixed[name].append(score)
            by_player[int(row["player_id"])].append(score)
            by_support[support].append(score)
            context_rows.append((score["day"], score["actual"], score[PHASE4_METHOD],
                                 role_only.joint([(leg.stat, leg.operator, leg.line) for leg in legs])))

        base = forecast.summary("minutes")
        raw = analysis.forecast.summary("minutes")
        widened = analysis.minutes()
        _record_projection(minutes[PHASE3_METHOD], row["minutes"], base)
        _record_projection(minutes[PHASE4_METHOD], row["minutes"], raw)
        _record_projection(minutes["phase4_calibrated"], row["minutes"], widened)
        if widened["calibration_n"] >= 15:
            _record_projection(minutes["phase3_on_calibrated_subset"], row["minutes"], base)
            _record_projection(minutes["phase4_on_calibrated_subset"], row["minutes"], raw)
            _record_projection(minutes["phase4_expansion_on_calibrated_subset"], row["minutes"], widened)

        if assess_selection:
            for result in selection_candidates(analysis):
                legs = tuple(PropLeg.parse(leg) for leg in result["legs"])
                selected.append(_score_row(row, legs, result))

    all_fixed = [row for rows in fixed.values() for row in rows]
    by_leg_count = {str(n): [row for row in all_fixed if row["legs"] == n] for n in (2, 3, 4)}
    player_games = sum(players.values())
    representative_players = Counter(dict(sorted(players.items()))).most_common(12)
    convergence_events = list(recipes.values())[:4]
    return {
        "start": start.date().isoformat(), "end": end.date().isoformat(), "cutoff": model.cutoff.isoformat(),
        "evaluation_scope": "chronological_historical_player_games", "source_outcomes": int(source_matches.sum()),
        "donor_revision_policy": ("separate_as_of_snapshot" if donor_history is not None else "supplied_revisions"),
        "valid_outcomes": valid_outcomes, "sampled": len(labels), "forecasted": player_games,
        "unique_players": len(players), "game_days": len(forecast_days),
        "coverage": player_games / len(labels) if len(labels) else None,
        "skips": dict(failure_reasons), "model_versions": MODEL_VERSIONS, "simulations": simulations,
        "seed": seed, "shared_draw_seconds": samples_elapsed,
        "all": _metrics(all_fixed),
        "by_leg_count": {n: _metrics(rows) for n, rows in by_leg_count.items()},
        "by_event": {name: {"legs": [leg.to_dict() for leg in recipes[name]], "methods": _metrics(rows)}
                     for name, rows in fixed.items()},
        "by_player": {str(player_id): _metrics(by_player[player_id]) for player_id, _ in representative_players},
        "by_history_support": {group: _metrics(rows) for group, rows in by_support.items()},
        "joint_brier_differences": {"all": _differences(all_fixed)} |
        {n: _differences(rows) for n, rows in by_leg_count.items()},
        "context_comparison": _context_comparison(context_rows),
        "minutes": {method: _projection_metrics(rows) for method, rows in minutes.items()},
        "selected": {
            "included": assess_selection, "n": len(selected),
            "player_games_with_selection": len({(row["day"], row["player_id"]) for row in selected}),
            "menu": [PropLeg.parse(leg).to_dict() for leg in SELECTION_MENU],
            "quality_parameters": dict(SELECTION_QUALITY),
            "all": _metrics(selected),
            "by_leg_count": {str(n): _metrics([row for row in selected if row["legs"] == n]) for n in (2, 3, 4)},
        },
        "convergence": _convergence(fixtures, convergence_events, seed),
        "limitations": [
            "Scores are conditional on appearing. No offered prices, prices after pushes or market returns were evaluated.",
            "Context matches the known venue and opponent, with recent minutes inferred from earlier player games.",
            "Historical lineup, teammate availability, and verified playtime projections were unavailable for this replay.",
            "The minutes expansion is a walk-forward experiment and does not guarantee prospective coverage.",
            "The donor interval is an effective-sample-size heuristic. Paired score intervals use game-day clusters.",
        ],
        "seconds": perf_counter() - began,
    }
