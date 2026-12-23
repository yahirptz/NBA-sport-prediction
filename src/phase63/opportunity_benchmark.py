"""Compare the coherent V6.3 environment against matched chronological references."""

import argparse
from collections import defaultdict
import json
from numbers import Real
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase2.ledger import Ledger
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import probability_metrics
from src.phase44.audit import _pregame
from src.phase61.periods import LINES, PERIODS, fit_periods, verified_outcomes
from src.phase63.opportunity import _assemble_bank, _day, _history, _prior, simulate_game


FULL = {"pts": (20, ("pts",)), "reb": (5, ("reb",)), "ast": (3, ("ast",)), "fg3m": (2, ("fg3m",)),
        "pts_reb_ast": (28, ("pts", "reb", "ast"))}
TEAM_LINES = {"team_total": 112, "game_total": 224}


def _case(period, market, subject, actual, line, original, result, day, role="team"):
    forecast = result.probability(period, market, subject, ">=", line)
    if forecast is None or original is None or not np.isfinite(actual):
        return None
    return (period, market, line), (day, actual >= line, float(original), forecast, role)


def _rotation(row, bank):
    context = row.get("context_features") or {}
    if context.get("lineup_status") == "confirmed" and isinstance(context.get("expected_starter"), bool):
        return "confirmed_starter" if context["expected_starter"] else "confirmed_reserve"
    if (context.get("recent_start_observations") or 0) >= 3 and isinstance(context.get("recent_start_fraction"), Real):
        return "historical_starter" if context["recent_start_fraction"] >= .5 else "historical_reserve"
    profile = bank["players"].get(f'{row["team_id"]}:{row["player_id"]}') or {}
    prior = profile.get("started_fraction")
    if isinstance(prior, Real):
        return "historical_starter" if prior >= .5 else "historical_reserve"
    return "lineup_unconfirmed"


def _production(ledger, cutoff, since):
    cases = defaultdict(list)
    rows = ledger.evaluations(official_only=True, model_only=True, since=since)
    for row in rows:
        if (row["evaluation_status"] == "evaluated" and row["outcome"] in (0, 1)
                and row.get("probability") is not None and row.get("evaluated_at")
                and timestamp(row["evaluated_at"]) <= cutoff and _pregame(row)):
            cases[row["game_id"]].append(row)
    return cases


def _matched_full(group, result, bank, known_players, observed_players):
    day = _day(timestamp(group[0]["cutoff_at"]))
    original = {(row["player_id"], row["target"], row["threshold"]): row
                for row in group if row["operator"] == ">="}
    evaluations = []
    roles = {row["player_id"]: _rotation(row, bank) for row in group}
    subset = known_players.loc[known_players.player_id.isin(result.players)]
    visible = {int(player): frame.tail(20) for player, frame in subset.sort_values("game_date").groupby("player_id")}
    for row in observed_players.itertuples(index=False):
        player = int(row.player_id)
        history = visible.get(player)
        if player not in result.players or history is None or len(history) < 5:
            continue
        for market, (line, fields) in FULL.items():
            matching = original.get((player, market, line))
            if matching:
                score = matching["probability"]
                actual = float(matching["actual_value"])
                reference = "V6.2 frozen production"
            elif market in {"pts_reb_ast", "fg3m"}:
                labels = history[list(fields)].sum(axis=1, min_count=len(fields)).dropna()
                if len(labels) < 5:
                    continue
                score = float(poisson.sf(line - 1, labels.mean()))
                reference = "participant recent-count Poisson"
                actual = sum(getattr(row, field) for field in fields)
            else:
                continue
            case = _case("full_game", market, player, actual, line, score, result, day, roles.get(player, "lineup_unconfirmed"))
            if case:
                evaluations.append((*case, reference))
    return evaluations


def _team_full(day, pair, prior, result):
    teams = (int(pair.home_team_id), int(pair.away_team_id))
    values = (float(pair.home_pts), float(pair.away_pts))
    weights = {"team_total": defaultdict(list), "game_total": defaultdict(list)}
    for side in ("home", "away"):
        for team in teams:
            subset = prior.loc[prior[f"{side}_team_id"].eq(team)]
            weights["team_total"][team].extend((observed.game_date, getattr(observed, f"{side}_pts"))
                                              for observed in subset.itertuples())
            weights["game_total"][team].extend((observed.game_date, observed.home_pts + observed.away_pts)
                                              for observed in subset.itertuples())
    output = []
    for market, line in TEAM_LINES.items():
        pooled = sum([[value for _, value in sorted(weights[market][team], reverse=True)[:20]] for team in teams], [])
        if not pooled:
            continue
        if market == "game_total":
            forecast = (sum(value >= line for value in pooled) + .5) / (len(pooled) + 1)
            case = _case("full_game", market, 0, sum(values), line, forecast, result, day)
            if case:
                output.append((*case, "recent matchup empirical"))
        if market == "team_total":
            for team, actual in zip(teams, values, strict=True):
                recent = [value for _, value in sorted(weights[market][team], reverse=True)[:20]]
                if len(recent) < 5:
                    continue
                forecast = (sum(value >= line for value in recent) + .5) / (len(recent) + 1)
                case = _case("full_game", market, team, actual, line, forecast, result, day)
                if case:
                    output.append((*case, "recent team empirical"))
    return output


def _period_cases(period_observed, models, result, roles):
    output = []
    for line in period_observed.itertuples(index=False):
        estimator = models.get((line.period, line.market))
        if estimator is None:
            continue
        n = len(PERIODS[line.period])
        threshold = LINES[n][line.market]
        matchup = (line.home_team_id, line.away_team_id) if line.market == "game_total" else None
        reference = estimator.estimate(line.subject_id, threshold, matchup)
        if reference["subject_history"] < 5:
            continue
        role = "team" if line.market.endswith("total") else roles.get(line.subject_id, "lineup_unconfirmed")
        case = _case(line.period, line.market, int(line.subject_id), float(line.actual), threshold, reference["probability"],
                     result, str(line.game_date)[:10], role)
        if case:
            output.append((*case, "V6.2 personalized period empirical replay"))
    return output


def _report(group):
    day, actual, base, challenger, role = map(np.asarray, zip(*group, strict=True))
    binary = actual.astype(int)
    paired = ((challenger - binary) ** 2 - (base - binary) ** 2)
    by_role = {}
    for label in np.unique(role):
        selected = role == label
        if selected.sum() < 12:
            continue
        by_role[label] = {"rows": int(selected.sum()), "dates": int(len(np.unique(day[selected]))),
                          "reference_brier": float((((base - binary) ** 2)[selected]).mean()),
                          "challenger_brier": float((((challenger - binary) ** 2)[selected]).mean())}
    return {"rows": len(group), "dates": int(len(np.unique(day))), "reference": probability_metrics(actual, base),
            "environment": probability_metrics(actual, challenger), "environment_minus_reference_brier": float(paired.mean()),
            "paired_day_95_interval": paired_day_bootstrap(day, paired, samples=999), "by_pregame_role": by_role}


def run(root, *, cutoff=None, since="2026-12-01", max_dates=14, samples=384, integrate_minutes=False):
    if max_dates < 1:
        raise ValueError("Pick a positive number of held-out dates")
    start = perf_counter()
    cutoff = timestamp(cutoff or utc_now())
    root = Path(root)
    view = ParquetStore(root).view()
    ledger = Ledger(root)
    official = _production(ledger, cutoff, since)
    history = _history(view, cutoff)
    if integrate_minutes:
        from src.phase63.minutes import _bank as select_minutes, _source as minutes_source, minutes_context
        from src.phase63.pregame import simulation_roster

        minutes = minutes_source(view, cutoff)
    teams, players, _ = history
    period, coverage = verified_outcomes(view, at=cutoff)
    full = teams.set_index("game_id")
    present = sorted(set(official).intersection(full.index))
    cohorts = defaultdict(list)
    for game in present:
        cohorts[_day(min(timestamp(row["cutoff_at"]) for row in official[game]))].append(game)
    ready_days = sorted(cohorts)[-max_dates:]
    player_actual = players.groupby("game_id", sort=False)
    period_actual = period.groupby("game_id", sort=False) if not period.empty else None
    measured, receipt = defaultdict(list), []
    for day in ready_days:
        ids = cohorts[day]
        ready = min(timestamp(row["cutoff_at"]) for game in ids for row in official[game])
        bank = _assemble_bank(history, period, ready, ready_at=lambda: ready)
        if not bank:
            continue
        played_prior = _prior(players, ready, days=260)
        play_by_play_prior = _prior(period, ready, days=400)
        training = _prior(teams, ready, days=260)
        minute_bank = select_minutes(minutes, ready) if integrate_minutes else None
        estimators = fit_periods(play_by_play_prior)
        day_games = 0
        for game in ids:
            sample = official[game]
            stored = ledger.predictions(game, official_only=True)
            pair = full.loc[game]
            match = sample[0]
            condition = {"game_id": game, "game_date": day, "tipoff_at": match["scheduled_tipoff_at"],
                         "actual_tipoff_at": match["actual_tipoff_at"], "home_team_id": int(pair.home_team_id),
                         "away_team_id": int(pair.away_team_id), "neutral_site": bool(pair.neutral_site)}
            adjustments = None
            if integrate_minutes:
                roster = ledger.snapshot_players(game, snapshot_id=match["snapshot_id"])
                contexts = minutes_context(minute_bank, condition, roster, cutoff=timestamp(match["cutoff_at"]))
                stored, adjustments = simulation_roster(roster, contexts)
            result = simulate_game(stored, condition, bank, samples=samples, minute_overrides=adjustments, summarize=False)
            if result is None or game not in player_actual.groups:
                continue
            day_games += 1
            records = _matched_full(sample, result, bank, played_prior, player_actual.get_group(game))
            records.extend(_team_full(day, pair, training, result))
            if period_actual is not None and game in period_actual.groups:
                roles = {row["player_id"]: _rotation(row, bank) for row in stored}
                records.extend(_period_cases(period_actual.get_group(game), estimators, result, roles))
            for condition_key, scores, reference in records:
                measured[(*condition_key, reference)].append(scores)
        receipt.append({"date": day, "game_count": day_games, "source_cutoff": str(ready),
                        "team_fit_games": bank["team_games"], "observed_period_fit_games": bank["periods"].get("games", 0)})
    return {"recipe": "phase63-opportunity-chronological-replay-v1", "as_of": cutoff.isoformat(), "since": since,
            "external_requests": 0, "simulations": samples, "integrated_empirical_minutes": integrate_minutes,
            "runtime_seconds": round(perf_counter() - start, 3),
            "coverage": coverage, "games": sum(record["game_count"] for record in receipt), "fit_by_date": receipt,
            "tests": [{"period": period_name, "market": market, "threshold": line, "reference_type": reference,
                       **_report(rows)} for (period_name, market, line, reference), rows in sorted(measured.items())],
            "limitations": [
                "Locked historical snapshots supply pregame eligibility, identities, injuries and lineup evidence. All profile fits exclude same-date outcomes and observations not available by the earliest cutoff that day.",
                "Player scoring is conditional on participation. The simulator uses regulation draws. Verified full-game labels may include overtime.",
                "Periods use historically observed team quarter scoring shapes across the paired possession environment. They do not independently model each player's substitution clock.",
                "Direct potential assists, rebound chances and touches are unavailable. Verified on-court exposures and explicitly marked estimates have separate fields.",
                "PRA and full-game team totals have no matching frozen V6.2 comparator here and use simple empirical or count-model baselines.",
                "Evaluation is retrospective. These data do not establish prospective skill or promotion eligibility."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/phase1")
    parser.add_argument("--as-of")
    parser.add_argument("--since", default="2026-12-01")
    parser.add_argument("--max-dates", type=int, default=14)
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--integrated-minutes", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, cutoff=args.as_of, since=args.since, max_dates=args.max_dates, samples=args.samples,
                 integrate_minutes=args.integrated_minutes)
    atomic_bytes(args.output, (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())
    print(f'{report["games"]} games across {len(report["fit_by_date"])} dates in {report["runtime_seconds"]} seconds')


if __name__ == "__main__":
    main()
