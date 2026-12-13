"""Audit saved slate forecasts and replay selection with held-out dependence trials."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
import json
from math import prod
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sqlite3
from sys import platform
from time import perf_counter

import numpy as np
import pandas as pd

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.distribution import OutcomeDistribution, history_from_view
from src.phase3.training import probability_metrics
from src.phase4.analysis import _donors
from src.phase4.joint import PHASE4_METHOD
from src.phase42.config import IntelligenceSettings
from src.phase42.ledger import SlateLedger
from src.phase42.models import TeamScoreModel, _build_context, _observations, team_design, team_history
from src.phase42.service import _Context, selections_for_game, statistical_candidates
from src.phase42.slate import SlateAnalysis, SlateLeg, game_scenarios
from src.phase42.slate_benchmark import (
    _as_of, _historical_player_inputs, _known_roster, _label, _roster, chronological_calibration,
)


@dataclass(frozen=True)
class _Selection:
    day: str
    outcome: int
    components: tuple
    independent: float
    length: int
    scope: str
    market_group: str
    bounds: tuple = (0., 1.)

    def probability(self, linkage):
        return prod(linkage * linked + (1 - linkage) * detached for linked, detached in self.components)


def dependence_components(analysis, candidate):
    """Calculate two coherent game probabilities on the exact same draw marginals."""
    subjects = defaultdict(lambda: defaultdict(list))
    for row in candidate["legs"]:
        leg = SlateLeg.parse(row)
        game = analysis.games[leg.game_id]
        win, _ = leg.masks(game.values(leg))
        subjects[leg.game_id][leg.player_id].append(win)
    components = []
    for group in subjects.values():
        intact = [np.logical_and.reduce(masks) for masks in group.values()]
        linked = float(np.logical_and.reduce(intact).mean())
        detached = prod(float(wins.mean()) for wins in intact)
        components.append((linked, detached))
    return tuple(components)


def _paired_metrics(days, outcomes, predictions, baseline):
    actual, probabilities, reference = map(np.asarray, (outcomes, predictions, baseline))
    loss = (probabilities - actual)**2 - (reference - actual)**2
    return probability_metrics(actual, probabilities) | {
        "mean_probability": float(probabilities.mean()), "observed_rate": float(actual.mean()),
        "paired_brier_delta": float(loss.mean()),
        "paired_day_cluster_95pct": paired_day_bootstrap(days, loss),
    }


def _score(selections, linkage):
    if not selections:
        return {"n": 0, "days": 0}
    days = [item.day for item in selections]
    outcomes = [item.outcome for item in selections]
    raw = [item.probability(1.) for item in selections]
    return {"days": len(set(days)),
            "linked": _paired_metrics(days, outcomes, raw, raw),
            "fitted_linkage": _paired_metrics(days, outcomes, [item.probability(linkage) for item in selections], raw),
            "fixed_half_linkage": _paired_metrics(days, outcomes, [item.probability(.5) for item in selections], raw),
            "independent_subjects": _paired_metrics(days, outcomes, [item.probability(0.) for item in selections], raw),
            "independent_legs": _paired_metrics(days, outcomes, [item.independent for item in selections], raw)}


def chronological_linkage(selected, not_selected=()):
    """Choose linkage on earlier dates and compare later selections on identical cases."""
    days = sorted({item.day for item in selected})
    if len(days) < 12:
        return {"status": "insufficient_evidence", "days": len(days), "n": len(selected)}
    start = days[max(6, min(len(days) - 6, int(len(days) * .60)))]
    fit = [item for item in selected if item.day < start]
    held = [item for item in selected if item.day >= start]
    if min(len(fit), len(held)) < 50 or len({item.outcome for item in fit}) < 2:
        return {"status": "insufficient_evidence", "fit_rows": len(fit), "holdout_rows": len(held)}
    alternatives = (1., .75, .5, .25, 0.)
    trial_losses = {weight: float(np.mean([(item.probability(weight) - item.outcome)**2 for item in fit]))
                    for weight in alternatives}
    linkage = min(alternatives, key=trial_losses.get)
    groups = defaultdict(list)
    for item in held:
        for key in (f"length:{item.length}", f"scope:{item.scope}", f"market:{item.market_group}"):
            groups[key].append(item)
    alternative_selection = [item for item in not_selected if item.day >= start]
    return {
        "status": "historical_holdout",
        "fit_window": [days[0], max(item.day for item in fit)], "fit_rows": len(fit),
        "holdout_window": [start, days[-1]], "holdout_rows": len(held),
        "earlier_brier_by_linkage": trial_losses, "chosen_linkage": linkage,
        "holdout_selected": _score(held, linkage),
        "holdout_shortlisted_unselected": _score(alternative_selection, linkage),
        "shortlist_calibration_gap": _shortlist_gap(held, alternative_selection),
        "holdout_groups": {key: _score(values, linkage) for key, values in sorted(groups.items())},
        "promotion": "shadow_comparison_only",
    }


def _shortlist_gap(chosen, omitted):
    """Cluster the descriptive difference in mean calibration residual by slate date."""
    daily = defaultdict(lambda: np.zeros(4))
    for offset, selections in ((0, chosen), (2, omitted)):
        for item in selections:
            day = daily[item.day]
            day[offset] += item.probability(1.) - item.outcome
            day[offset + 1] += 1
    data = np.asarray([row for row in daily.values() if row[1] and row[3]])
    if len(data) < 2:
        return {"matched_dates": len(data), "difference": None, "day_cluster_95pct": None}
    totals = data.sum(axis=0)
    difference = totals[0] / totals[1] - totals[2] / totals[3]
    rng = np.random.default_rng(2044)
    samples = data[rng.integers(len(data), size=(999, len(data)))].sum(axis=1)
    bootstrap = samples[:, 0] / samples[:, 1] - samples[:, 2] / samples[:, 3]
    return {"matched_dates": len(data), "difference": float(difference),
            "day_cluster_95pct": np.quantile(bootstrap, [.025, .975]).tolist(),
            "interpretation": "Descriptive difference on dates with both groups; selections share outcomes and differ in composition."}


def _player_record(game, eligible, model, cutoff):
    home, away = game["home_team_id"], game["away_team_id"]
    players = []
    for pid, team in _roster((home, away), eligible):
        try:
            forecast = model.forecast(pid, cutoff=cutoff, context={"home": team == home,
                                                                    "opponent_id": away if team == home else home})
        except ValueError:
            continue
        players.append({"player_id": pid, "team_id": team, "state": "analyzed",
                        "donors": _donors(forecast), "projections": forecast.summary()})
    return {"game": game, "cutoff_at": cutoff.isoformat(), "players": players, "method": PHASE4_METHOD}


def _fixture_clock(view, team_rows):
    """Use archived tipoff metadata for the replay sequence, with explicit provenance."""
    archived = view.read("games")
    clocks = archived[["game_id", "tipoff_at", "home_team_id", "away_team_id"]].copy()
    clocks["tipoff_at"] = pd.to_datetime(clocks.tipoff_at, format="mixed", errors="coerce", utc=True)
    clocks = clocks.dropna(subset=["tipoff_at"]).drop_duplicates(["game_id", "home_team_id", "away_team_id"], keep="last")
    inner = team_rows.merge(clocks, on=["game_id", "home_team_id", "away_team_id"], how="inner", validate="one_to_one")
    slate_day = inner.tipoff_at.dt.tz_convert("America/Chicago").dt.tz_localize(None).dt.normalize()
    return inner.loc[slate_day.eq(inner.game_date)].copy()


def _slate_contexts(games, roster, team_model, player_model, totals, cutoff, samples, seed):
    contexts, banks = [], {}
    for label in games.to_dict("records"):
        game = {"game_id": str(label["game_id"]), "home_team_id": int(label["home_team_id"]),
                "away_team_id": int(label["away_team_id"]), "game_date": label["game_date"].date().isoformat(),
                "neutral_site": bool(label["neutral_site"]), "tipoff_at": label["tipoff_at"].isoformat()}
        record = _player_record(game, roster, player_model, cutoff)
        try:
            scores = team_model.predict(game, cutoff=cutoff)
        except ValueError:
            continue
        banks[game["game_id"]] = game_scenarios(record, scores, samples=samples, seed=seed, history=totals)
        contexts.append(_Context({"game": game, "team_summary": scores.summary(samples=samples, seed=seed)}, record))
    return contexts, banks


def _ranked_shortlist(contexts, banks, settings):
    """Recreate successive original earliest-tipoff windows on the selected slate."""
    schedule = {context.team["game"]["game_id"]: context.team["game"] for context in contexts}
    chosen, skipped = [], {}
    for tipoff in sorted({row["tipoff_at"] for row in schedule.values()}):
        remaining = [context for context in contexts if context.team["game"]["tipoff_at"] >= tipoff]
        analysis = SlateAnalysis([banks[context.team["game"]["game_id"]] for context in remaining])
        candidates = statistical_candidates(analysis, remaining, settings)
        for game_id, game in schedule.items():
            if game["tipoff_at"] != tipoff:
                continue
            ranked = selections_for_game(candidates, schedule, game_id)
            for position, item in enumerate(ranked):
                key = tuple(sorted(leg["leg_id"] for leg in item["legs"]))
                if position < settings.max_saved_combinations:
                    chosen.append((item, dependence_components(analysis, item)))
                else:
                    skipped[key] = (item, dependence_components(analysis, item))
    return chosen, list(skipped.values())


def _score_shortlist(entries, day, games, actual):
    selected = []
    for candidate, components in entries:
        outcome = _label(candidate, games, actual)
        if outcome is not None:
            marginals = [leg["probability"] for leg in candidate["legs"]]
            bounds = max(0., sum(marginals) + 1 - len(marginals)), min(marginals)
            selected.append(_Selection(day, outcome, components, candidate["independence"], len(candidate["legs"]),
                                       candidate["scope"], candidate["market_group"], bounds))
    return selected


def replay(view, settings, *, start, end, slates=24, games_per_slate=6, samples=1500, seed=2044, now=None,
           capture=None):
    """Run a date-stratified replay against verified outcomes and fixed final holdout."""
    if slates < 1 or not 1 <= games_per_slate <= settings.max_slate_games or not 100 <= samples <= 100_000:
        raise ValueError("Replay requires positive slate/game limits and 100 to 100,000 draws")
    started = perf_counter()
    at = timestamp(utc_now() if now is None else now)
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if first > last:
        raise ValueError("The replay starts after it ends")
    observed_teams = team_history(view, at)
    if observed_teams.empty:
        return {"status": "no_verified_team_boxes"}
    schedule = _fixture_clock(view, observed_teams.loc[observed_teams.game_date.between(first, last)])
    dates = sorted(schedule.game_date.unique())
    if not dates:
        return {"status": "no_archived_matchup_clocks"}
    anchor = _as_of(first)
    team_model = TeamScoreModel.fit(observed_teams, cutoff=anchor, design=team_design(observed_teams))
    team_model.context = _build_context(_observations(observed_teams))
    prior = _historical_player_inputs(view, at)
    player_model = OutcomeDistribution.fit(prior, cutoff=at)
    active = prior[["game_id", "game_day", "player_id", "team_id", "played", "minutes", "available_at"]]
    history = history_from_view(view, at)
    actual = {(str(row["game_id"]), int(row["player_id"])): row for row in
              history.loc[history.game_id.isin(schedule.game_id)].to_dict("records")}
    rng = np.random.default_rng(seed)
    chosen, skipped = [], []
    coverage = Counter()
    for index in np.linspace(0, len(dates) - 1, min(slates, len(dates)), dtype=int):
        day = pd.Timestamp(dates[index])
        cutoff = _as_of(day)
        games = schedule.loc[schedule.game_date.eq(day) & schedule.tipoff_at.gt(cutoff)]
        games = games.sample(n=min(games_per_slate, len(games)), random_state=int(rng.integers(2**31)))
        games = games.sort_values(["tipoff_at", "game_id"], kind="stable")
        roster = _known_roster(active, cutoff)
        known = observed_teams.loc[observed_teams.available_at.le(cutoff) & observed_teams.game_date.lt(day)]
        totals = dict(zip(known.game_id.astype(str), known.home_pts + known.away_pts, strict=True))
        contexts, banks = _slate_contexts(games, roster, team_model, player_model, totals, cutoff, samples, seed)
        selected, not_selected = _ranked_shortlist(contexts, banks, settings)
        labels = {str(row["game_id"]): row for row in games.to_dict("records")}
        if capture is not None:
            capture(day.date().isoformat(), contexts, banks, labels, actual, selected, not_selected)
        scored = _score_shortlist(selected, day.date().isoformat(), labels, actual)
        skipped_scored = _score_shortlist(not_selected, day.date().isoformat(), labels, actual)
        coverage.update({"slates": 1, "games": len(banks), "players": sum(len(b.players) for b in banks.values()),
                         "players_linked": sum(len(b.coupled_players) for b in banks.values()),
                         "selected": len(selected), "unresolved": len(selected) - len(scored),
                         "shortlisted_unselected": len(not_selected), "shortlisted_unselected_scored": len(skipped_scored)})
        chosen.extend(scored)
        skipped.extend(skipped_scored)
    calibration_events = [(item.day, item.outcome, item.probability(1.), *item.bounds) for item in chosen]
    calibration_strata = [(f"length:{item.length}", f"scope:{item.scope}", f"market:{item.market_group}") for item in chosen]
    peak_rss = getrusage(RUSAGE_SELF).ru_maxrss / (1024**2 if platform == "darwin" else 1024)
    return {"status": "historically_replayed_research", "window": [start, end], "team_fit_through": team_model.training_through,
            "team_fit_cutoff": anchor.isoformat(), "feature_cutoff": "08:00 Eastern on each slate date",
            "selection_clock": "Sequential original earliest-tipoff windows using archived schedule",
            "coverage": dict(coverage), "sampled_games_per_slate": games_per_slate, "samples_per_game": samples, "seed": seed,
            "searched_lengths": list(settings.combination_lengths), "process_peak_rss_mib": peak_rss,
            "elapsed_seconds": perf_counter() - started, "selected": _score(chosen, 1.),
            "shortlisted_unselected": _score(skipped, 1.), "chronological_shadow_trial": chronological_linkage(chosen, skipped),
            "chronological_bounded_calibration": chronological_calibration(calibration_events, strata=calibration_strata),
            "limitations": ["Historical lineup, injury and quote snapshots are unavailable. Three recent minute leaders on each prior"
                            " verified roster stand in for the full live roster.",
                            "Archived tipoffs establish a replay order. Their earlier publication state is unknown.",
                            "A bounded subset of each date's games is selected without using scores or results.",
                            "Player outcomes remain conditional on participation and full-roster totals are not modeled."]}


class _ReadOnlyLedger(SlateLedger):
    def _connect(self):
        connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection


def _prospective_metrics(rows):
    scored = [row for row in rows if row["joint_hit"] is not None]
    legs = Counter(leg["leg_id"] for row in rows for leg in row["legs"])
    player_stats = Counter(leg["stat"] for row in rows for leg in row["legs"] if leg.get("player_id"))
    games = Counter(game for row in rows for game in row["game_ids"])
    original_voids = sum(any(leg["status"] == "void" for leg in row["legs"]) for row in rows)
    report = {"selected": len(rows), "scored": len(scored), "statuses": dict(Counter(row["status"] for row in rows)),
              "unique_legs": len(legs), "most_repeated_leg": max(legs.values(), default=0),
              "unique_games": len(games), "most_repeated_game": max(games.values(), default=0),
              "player_stat_condition_occurrences": dict(player_stats),
              "excluded_for_original_void": original_voids, "verified_prices": sum(
                  (row.get("market_assessment") or {}).get("price_kind") == "verified_quote" for row in rows)}
    if scored:
        days = [row["slate_day"] for row in scored]
        outcomes = np.array([row["joint_hit"] for row in scored])
        model = np.array([row["probability"] for row in scored])
        independent = np.array([row["independence"] for row in scored])
        marginals = {}
        for row in sorted(scored, key=lambda row: row["created_at"]):
            for leg in row["legs"]:
                if leg["status"] in {"won", "lost", "push"}:
                    marginals.setdefault(leg["leg_id"], (leg["probability"], int(leg["status"] == "won")))
        report |= {"scored_days": len(set(days)), "selected_joint": _paired_metrics(days, outcomes, model, model),
                   "matched_independence": _paired_metrics(days, outcomes, independent, model),
                   "mean_model_minus_independence": float((model - independent).mean()),
                   "mean_independence_minus_observed": float((independent - outcomes).mean())}
        if marginals:
            p, y = map(np.asarray, zip(*marginals.values(), strict=True))
            report["distinct_marginal_conditions"] = probability_metrics(y, p) | {
                "mean_probability": float(p.mean()), "observed_rate": float(y.mean()),
                "thinning": "First captured probability for each condition in a fully scored combination."}
    return report


def prospective(root, *, since, zone="America/Chicago"):
    """Inspect frozen shadow selections without reopening the writer or selecting outcomes retrospectively."""
    ledger = _ReadOnlyLedger(root)
    by_day, groups = defaultdict(list), defaultdict(list)
    selected = []
    for row in ledger.records(mode="shadow"):
        day = timestamp(row["lock_at"]).tz_convert(zone).date().isoformat()
        if day < since:
            continue
        frozen = row | {"slate_day": day}
        selected.append(frozen)
        by_day[day].append(frozen)
        for key in (f"scope:{row['scope']}", f"market:{row['market_group']}", f"length:{len(row['legs'])}"):
            groups[key].append(frozen)
    return {"since": since, "all": _prospective_metrics(selected),
            "by_day": {day: _prospective_metrics(rows) for day, rows in sorted(by_day.items())},
            "groups": {key: _prospective_metrics(rows) for key, rows in sorted(groups.items())}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--config", type=Path, default=Path("phase42.toml"))
    parser.add_argument("--since", default="2026-12-10")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-04-12")
    parser.add_argument("--slates", type=int, default=24)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--samples", type=int, default=1500)
    parser.add_argument("--lengths", type=int, nargs="+", help="Exploratory override for the historical selection lengths")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prospective-only", action="store_true")
    args = parser.parse_args(argv)
    result = {"prospective": prospective(args.root, since=args.since)}
    if not args.prospective_only:
        settings = IntelligenceSettings.load(args.config)
        if args.lengths:
            settings = replace(settings, combination_lengths=tuple(args.lengths))
        result["historical"] = replay(ParquetStore(args.root).view(), settings, start=args.start, end=args.end, slates=args.slates,
                                      games_per_slate=args.games, samples=args.samples)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_bytes(args.out, output.encode())
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
