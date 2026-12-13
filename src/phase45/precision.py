"""Measure Monte Carlo error on reusable scenario banks and frozen pregame inputs."""
import argparse
from collections import defaultdict
import json
from math import prod, sqrt
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from sys import platform
from time import perf_counter

import numpy as np
from scipy.stats import beta

from src.phase1.storage import ParquetStore, atomic_bytes
from src.phase4.analysis import AnalysisStore
from src.phase42.models import TeamForecast
from src.phase42.service import IntelligenceStore, _seed
from src.phase42.slate import SlateAnalysis, SlateLeg, combination_issues, game_scenarios, observed_totals
from src.phase44.joint import _ReadOnlyLedger


DRAWS = (1_000, 5_000, 10_000, 25_000, 50_000, 100_000)


def _interval(hits, samples, tail):
    lo = float(beta.ppf(tail, hits, samples - hits + 1)) if hits else 0.
    hi = float(beta.ppf(1 - tail, hits + 1, samples - hits)) if hits < samples else 1.
    return lo, hi


def adaptive_precision(analysis, conditions, *, counts=DRAWS, absolute_target=.01, confidence=.95, stop=True):
    """Use a shared bank prefix until Monte Carlo estimates meet a precision target.

    Multiple looks and game groups share the error allowance. These intervals
    describe simulation noise given frozen inputs. They do not cover forecast
    validity, model parameters, availability, or cross-game assumptions.
    """
    counts = tuple(counts)
    if (not counts or any(type(n) is not int or n < 1 for n in counts)
            or not np.isfinite(absolute_target) or not 0 < absolute_target < .5
            or not np.isfinite(confidence) or not 0 < confidence < 1):
        raise ValueError("Supply positive draw counts, finite precision and confidence")
    legs = [SlateLeg.parse(value) for value in conditions]
    if not 1 <= len(legs) <= 5 or len(legs) > 1 and any(combination_issues(legs, analysis.games)):
        raise ValueError("Use one to five compatible, distinct conditions")
    groups = defaultdict(list)
    for leg in legs:
        _, _, (wins, _), _ = analysis._leg(leg)
        groups[leg.game_id].append(wins)
    available = min(len(bucket[0]) for bucket in groups.values())
    looks = sorted({min(n, available) for n in counts})
    tail = (1 - confidence) / (2 * len(groups) * len(looks))
    successes = dict.fromkeys(groups, 0)
    previous, rounds = 0, []
    achieved = False
    for samples in looks:
        for gid, bucket in groups.items():
            wins = np.logical_and.reduce([mask[previous:samples] for mask in bucket])
            successes[gid] += int(wins.sum())
        rates = [count / samples for count in successes.values()]
        p = prod(rates)
        low, high = zip(*(_interval(count, samples, tail) for count in successes.values()), strict=True)
        interval = [prod(low), prod(high)]
        variance = sum(rate * (1 - rate) / samples * prod(rates[:i] + rates[i + 1:])**2
                       for i, rate in enumerate(rates))
        precision = max(p - interval[0], interval[1] - p)
        # Tighten near-zero reporting without requiring an exactly zero-width interval.
        target = min(absolute_target, max(.001, .15 * p))
        rounds.append({"draws_per_game": samples, "probability": p, "sampling_interval": interval,
                       "approx_standard_error": sqrt(variance), "target": target,
                       "hits_by_game": dict(successes), "target_met": precision <= target})
        previous = samples
        if precision <= target and not achieved:
            achieved = True
            first_stable = samples
            if stop:
                break
    return {"scored_draws_per_game": previous, "available_draws_per_game": available,
            "first_stable_draw_count": first_stable if achieved else None,
            "confidence": confidence, "rounds": rounds,
            "interval_scope": "Monte Carlo spread under independent-draw approximation, with a shared allowance for games and looks",
            "input_scope": "Reusable, already constructed frozen scenario banks; adaptive scoring does not retry simulation"}


def _frozen_banks(view, teams, players, saved):
    """Load only immutable source snapshots referenced by a frozen condition."""
    inputs = []
    for gid in saved["game_ids"]:
        snapshot = saved["input_snapshots"][gid]
        team = teams.get(snapshot["team_snapshot"])
        player_snapshot = snapshot.get("player_snapshot")
        player = players.get(player_snapshot) if player_snapshot is not None else None
        if not team:
            raise ValueError("Team snapshot is missing")
        if not player:
            player = team | {"players": []}
        people = {row["player_id"] for row in saved["legs"] if row["game_id"] == gid and row["player_id"]}
        player = player | {"players": [row for row in player["players"] if row["player_id"] in people]}
        inputs.append((team, player, observed_totals(view, player["cutoff_at"])))
    return inputs


def _regenerate(inputs, samples, seed):
    banks = [game_scenarios(player, TeamForecast.from_snapshot(team["team_forecast"]), samples=samples,
                            seed=_seed(seed, team["snapshot_id"]), history=history) for team, player, history in inputs]
    return SlateAnalysis(banks)


def replay_precision(root, *, counts=DRAWS, limit=3):
    """Compare draw budgets using existing precise input snapshots with fixed seeds."""
    if not counts or any(type(n) is not int or not 1 <= n <= 100_000 for n in counts) or not 1 <= limit <= 6:
        raise ValueError("Use one to six frozen records and at most 100,000 draws")
    started = perf_counter()
    view = ParquetStore(root).view()
    teams, players = IntelligenceStore(root), AnalysisStore(root)
    charts, omissions = [], []
    categories = set()
    for record in _ReadOnlyLedger(root).records(mode="shadow"):
        category = record["scope"]
        if category in categories or not record.get("input_snapshots") or not record.get("simulation_seed"):
            continue
        try:
            inputs = _frozen_banks(view, teams, players, record)
            seed = record["simulation_seed"]
            highest = _regenerate(inputs, max(counts), seed)
            prefixes = adaptive_precision(highest, record["legs"], counts=counts, stop=False)
            generated = []
            for n in sorted(set(counts)):
                probabilities, seconds = [], []
                for fixed in (seed, seed + 1, seed + 2):
                    start = perf_counter()
                    analysis = _regenerate(inputs, n, fixed)
                    probabilities.append(analysis.evaluate(record["legs"])["probability"])
                    seconds.append(perf_counter() - start)
                generated.append({"draws_per_game": n, "estimates": probabilities,
                                  "seed_range": max(probabilities) - min(probabilities),
                                  "median_seconds_per_bank_build_and_score": float(np.median(seconds))})
        except (KeyError, ValueError) as error:
            omissions.append({"selection_id": record["id"], "reason": str(error)})
            continue
        categories.add(category)
        charts.append({"selection_id": record["id"], "scope": category, "stored_probability": record["probability"],
                       "original_draw_count": record["simulation_samples"], "snapshot_ids": record["input_snapshots"],
                       "prefix": prefixes, "independent_seed_builds": generated})
        if len(charts) == limit:
            break
    peak = getrusage(RUSAGE_SELF).ru_maxrss / (1024**2 if platform == "darwin" else 1024)
    return {"frozen_forecasts": charts, "omissions": omissions, "process_peak_rss_mib": peak,
            "elapsed_seconds": perf_counter() - started,
            "scope": "Numerical stability of existing snapshots. No forecast or result was written."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--draws", type=int, nargs="+", default=DRAWS)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = replay_precision(args.root, counts=tuple(args.draws), limit=args.limit)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_bytes(args.out, encoded.encode())
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
