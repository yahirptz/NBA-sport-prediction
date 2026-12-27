"""Diagnose full-game simulation errors on the same locked production conditions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase2.ledger import Ledger
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import probability_metrics
from src.phase42.models import _box_rates
from src.phase61.periods import verified_outcomes
from src.phase63.minutes import _bank as minutes_bank, _source as minutes_source, minutes_context
from src.phase63.opportunity import _assemble_bank, _day, _history, _prior, simulate_game
from src.phase63.opportunity_benchmark import _production
from src.phase63.pregame import simulation_roster


RECIPE = "phase64-full-game-component-diagnostics-v1"
STATS = ("minutes", "fga", "fg3a", "fta", "pts", "oreb", "dreb", "reb", "ast")
LINES = {"pts": 20, "reb": 5, "ast": 3}
WEIGHTS = (0., .25, .5, .75, 1.)


def _efg(fgm, fg3m, fga):
    return (fgm + .5 * fg3m) / fga if fga > 0 else None


def _component_scores(group):
    days, outcome, baseline, simulation = zip(*group, strict=True)
    base = np.asarray(baseline) - outcome
    candidate = np.asarray(simulation) - outcome
    delta = abs(candidate) - abs(base)
    return {"rows": len(days), "dates": len(set(days)), "simple_mae": float(abs(base).mean()),
            "simulation_mae": float(abs(candidate).mean()), "simple_bias": float(base.mean()),
            "simulation_bias": float(candidate.mean()), "paired_mae_delta": float(delta.mean()),
            "paired_day_95_interval": paired_day_bootstrap(days, delta, samples=999)}


def _add(items, key, day, actual, baseline, simulation):
    if all(value is not None and np.isfinite(value) for value in (actual, baseline, simulation)):
        items[key].append((day, float(actual), float(baseline), float(simulation)))


def _select_weight(prior):
    actual = np.asarray([row["outcome"] for row in prior])
    base = np.asarray([row["production"] for row in prior])
    difference = np.asarray([row["simulation"] for row in prior]) - base
    return min(WEIGHTS, key=lambda weight: np.mean((base + weight * difference - actual) ** 2))


def walk_forward_blend(rows, *, minimum_dates=5, minimum_rows=100):
    results = []
    for row in sorted(rows, key=lambda entry: (entry["day"], entry["cutoff"])):
        prior = [entry for entry in rows if entry["day"] < row["day"] and entry["observed"] <= row["cutoff"]]
        if len(prior) < minimum_rows or len({entry["day"] for entry in prior}) < minimum_dates:
            continue
        weight = _select_weight(prior)
        estimate = row["production"] + weight * (row["simulation"] - row["production"])
        results.append(row | {"weight": weight, "blend": estimate})
    return results


def _markets(rows, *, variants=("production", "simulation")):
    count = len(rows)
    if not count:
        return {"rows": 0, "dates": 0}
    actual = np.asarray([row["outcome"] for row in rows])
    days = [row["day"] for row in rows]
    metrics = {name: probability_metrics(actual, [row[name] for row in rows]) for name in variants}
    baseline = (np.asarray([row[variants[0]] for row in rows]) - actual) ** 2
    contenders = {}
    for name in variants[1:]:
        delta = (np.asarray([row[name] for row in rows]) - actual) ** 2 - baseline
        contenders[name] = {"delta": float(delta.mean()), "paired_day_95_interval": paired_day_bootstrap(days, delta, samples=999)}
    return {"rows": count, "dates": len(set(days)), "scores": metrics, "brier_change": contenders}


def _measure_components(items, day, game, past, actual, result):
    baseline = past.sort_values("game_date").groupby("player_id", sort=False).tail(10)
    histories = {int(player): rows for player, rows in baseline.groupby("player_id", sort=False) if len(rows) >= 5}
    for row in actual.itertuples(index=False):
        player = int(row.player_id)
        if player not in histories or str(player) not in result.evidence:
            continue
        observed = histories[player]
        estimates = result.evidence[str(player)]
        predicted = estimates["expected"] | {"minutes": estimates["projected_minutes"]}
        for stat in STATS:
            _add(items, stat, day, getattr(row, stat), observed[stat].mean(), predicted[stat]["mean"])
        _add(items, "effective_fg_pct", day, _efg(row.fgm, row.fg3m, row.fga),
             _efg(observed.fgm.sum(), observed.fg3m.sum(), observed.fga.sum()),
             _efg(predicted["fgm"]["mean"], predicted["fg3m"]["mean"], predicted["fga"]["mean"]))


def _duration(group, pair):
    counts = group.groupby("team_id").minutes.sum().reindex([pair.home_team_id, pair.away_team_id])
    if counts.isna().any() or abs(counts.iloc[0] - counts.iloc[1]) > 1:
        return "unconfirmed_duration"
    return "overtime" if counts.min() >= 264 else "regulation" if abs(counts.mean() - 240) <= 2 else "unconfirmed_duration"


def _absence(roster):
    return any(row.get("availability") == "confirmed_unavailable" or
               (row.get("context_features") or {}).get("confirmed_unavailable_teammate_ids")
               for row in roster if "stale_injury_report" not in (row.get("data_warnings") or ()))


def run(root, *, cutoff=None, max_dates=14, samples=384):
    start = perf_counter()
    at = timestamp(cutoff or utc_now())
    view = ParquetStore(root).view()
    ledger = Ledger(root)
    official = _production(ledger, at, (at - pd.Timedelta(days=60)).date())
    history = _history(view, at)
    team, player, _ = history
    if team.empty or player.empty:
        return {"schema": RECIPE, "status": "no_verified_history", "external_requests": 0}
    teams = _box_rates(team).set_index("game_id")
    players = player.groupby("game_id")
    cohort = defaultdict(list)
    for game_id, rows in official.items():
        if game_id in teams.index and game_id in players.groups:
            cohort[_day(timestamp(rows[0]["cutoff_at"]))].append(game_id)
    period, _ = verified_outcomes(view, at=at)
    source = minutes_source(view, at)
    components, forecasts, scenarios = defaultdict(list), defaultdict(list), defaultdict(list)
    played = 0
    for day in sorted(cohort)[-max_dates:]:
        boundary = min(timestamp(official[game_id][0]["cutoff_at"]) for game_id in cohort[day])
        bank = _assemble_bank(history, period, boundary, ready_at=lambda: boundary)
        if not bank:
            continue
        minutes = minutes_bank(source, boundary)
        recent_players = _prior(player, boundary, days=260)
        recent_teams = _box_rates(_prior(team, boundary, days=260))
        for identity in cohort[day]:
            saved = official[identity]
            pair, actual = teams.loc[identity], players.get_group(identity)
            row = saved[0]
            capture = timestamp(row["cutoff_at"])
            home, away = int(pair.home_team_id), int(pair.away_team_id)
            game = {"game_id": identity, "game_date": day, "tipoff_at": row["scheduled_tipoff_at"],
                    "actual_tipoff_at": row.get("actual_tipoff_at"), "home_team_id": home, "away_team_id": away,
                    "neutral_site": bool(pair.neutral_site)}
            roster = ledger.snapshot_players(identity, snapshot_id=row["snapshot_id"])
            inputs, adjustments = simulation_roster(roster, minutes_context(minutes, game, roster, cutoff=capture))
            result = simulate_game(inputs, game, bank, samples=samples, minute_overrides=adjustments)
            if result is None:
                continue
            played += 1
            shape = _duration(actual, pair)
            blowout = abs(pair.home_pts - pair.away_pts) >= 20
            absent = _absence(roster)
            labels = (shape, "final_margin_20_plus" if blowout else "final_margin_under_20",
                      "recorded_absence" if absent else "absence_unverified")
            pace_prior = recent_teams.loc[recent_teams.home_team_id.isin((home, away)) |
                                         recent_teams.away_team_id.isin((home, away)), "pace"].tail(20).mean()
            _add(components, "estimated_possessions", day, pair.pace, pace_prior, result.game["expected_possessions"])
            _measure_components(components, day, game, recent_players, actual, result)
            for old in saved:
                market = old["target"]
                if LINES.get(market) != old["threshold"] or old["operator"] != ">=":
                    continue
                probability = result.probability("full_game", market, old["player_id"], ">=", old["threshold"])
                if probability is None:
                    continue
                item = {"day": day, "outcome": old["outcome"], "production": old["probability"],
                        "simulation": probability, "cutoff": capture, "observed": timestamp(old["evaluated_at"])}
                forecasts[market].append(item)
                for label in labels:
                    scenarios[market, label].append(item)
    return {"schema": RECIPE, "as_of": at.isoformat(), "games": played, "external_requests": 0,
            "draws": samples, "runtime_seconds": round(perf_counter() - start, 3),
            "components": {key: _component_scores(items) for key, items in sorted(components.items())},
            "full_markets": {market: _markets(rows) for market, rows in sorted(forecasts.items())},
            "historical_blends": {market: _markets(walk_forward_blend(rows), variants=("production", "simulation", "blend"))
                                  for market, rows in sorted(forecasts.items())},
            "conditions": {f"{market}:{key}": _markets(rows) for (market, key), rows in sorted(scenarios.items())},
            "limitations": ["Possessions are a box-score estimate. Duration uses paired roster-minute totals. Overtime and final margin are retrospective diagnostic groups.",
                            "Injury cohorts use captured non-stale absence reports. The remainder can include unresolved injury information.",
                            "Component comparisons are associations against simple earlier observations. Overlapping effects and postgame splits cannot isolate causal mechanisms.",
                            "Simulation stages remain research. The blend uses only previously resolved dates and has no promotion eligibility."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--as-of")
    parser.add_argument("--dates", type=int, default=14)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    report = run(options.root, cutoff=options.as_of, max_dates=options.dates)
    atomic_bytes(options.output, (json.dumps(report, allow_nan=False, indent=2) + "\n").encode())
    print(f'{report.get("games", 0)} matched games')


if __name__ == "__main__":
    main()
