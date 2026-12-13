"""Replay the existing slate selector with independently validated marginal adjustments."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import date, timedelta
from itertools import combinations
import json
from math import prod
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes
from src.phase3.distribution import history_from_view
from src.phase42.config import IntelligenceSettings
from src.phase42.slate import SLATE_VERSION, SlateAnalysis, combination_issues
from src.phase42.slate_benchmark import _as_of, _label
from src.phase44.calibration import fit_calibrator
from src.phase44.joint import prospective, replay
from src.phase45.joint import HeldOutJointTrial, LegObservation, _matched_score, _menu, _weighted_win, shared_scenario_weights


VERSION = f"{SLATE_VERSION}/phase46-family-platt-1"
MIN_FIT_ROWS, MIN_FIT_DAYS = 120, 8
MIN_VALIDATION_ROWS, MIN_VALIDATION_DAYS = 50, 5
MIN_BRIER_GAIN = .0005
JOINT_FIELDS = ("original", "raw_half", "raw_independent", "narrow_linked", "narrow_half", "narrow_independent")


def _observed_families(observations):
    groups = defaultdict(list)
    known = {row.leg.event_key: row for row in observations if row.outcome is not None}
    for item in known.values():
        groups[item.family].append(item)
    return groups


class TrustedMarginals:
    """Admit only families improving on an earlier chronological validation period."""

    def __init__(self, fitted, validated):
        fit, check = _observed_families(fitted), _observed_families(validated)
        earlier = [row.day for rows in fit.values() for row in rows]
        later = [row.day for rows in check.values() for row in rows]
        if earlier and later and max(earlier) >= min(later):
            raise ValueError("Marginal fitting must end before separate validation dates")
        self.validated_through = max(later, default=None)
        self.models, self.evidence = {}, {}
        for family in sorted(fit.keys() | check.keys()):
            support, validation = fit[family], check[family]
            rows, dates = len(validation), len({row.day for row in validation})
            info = {"fit_rows": len(support), "fit_dates": len({row.day for row in support}),
                    "validation_rows": rows, "validation_dates": dates}
            try:
                model = fit_calibrator("platt", [row.probability for row in support], [row.outcome for row in support],
                                       [row.day for row in support], model_version=VERSION,
                                       min_rows=MIN_FIT_ROWS, min_dates=MIN_FIT_DAYS)
            except ValueError:
                self.evidence[family] = info | {"status": "insufficient_fit_evidence"}
                continue
            if rows < MIN_VALIDATION_ROWS or dates < MIN_VALIDATION_DAYS:
                self.evidence[family] = info | {"status": "insufficient_validation_evidence"}
                continue
            target = self._apply(model, validation)
            trials = [{"day": row.day, "outcome": row.outcome, "raw": row.probability, "calibrated": chance}
                      for row, chance in zip(validation, target, strict=True)]
            result = _matched_score(trials, ("raw", "calibrated"), "raw")
            delta = result["calibrated"]
            admit = delta["paired_brier_delta"] <= -MIN_BRIER_GAIN and delta["day_cluster_ci"]["upper"] < 0.
            self.evidence[family] = info | {"status": "admitted" if admit else "gain_not_established", "validation": result}
            if admit:
                self.models[family] = model
                self.evidence[family]["fit"] = asdict(model)

    @staticmethod
    def _apply(model, observations):
        return model.apply([row.probability for row in observations], model_version=VERSION,
                           observation_dates=[row.day for row in observations])

    def targets(self, observations):
        result = np.array([row.probability for row in observations])
        if self.validated_through and any(row.day <= self.validated_through for row in observations):
            raise ValueError("Marginal adjustments require dates after family validation")
        for family, model in self.models.items():
            eligible = [index for index, row in enumerate(observations) if row.family == family]
            if eligible:
                result[eligible] = self._apply(model, [observations[index] for index in eligible])
        return result


def _bound(marginals):
    return max(0., sum(marginals) + 1 - len(marginals)), min(marginals)


def _deterministic_status(legs, games):
    if len(legs) == 1:
        return None
    issues = combination_issues(legs, games)
    if not issues:
        return None
    reason = issues[0]
    if reason.startswith("Contradictory "):
        return "impossible"
    if not reason.startswith("Redundant "):
        raise ValueError(reason)
    # A redundant restriction can be reported before a contradiction in another group.
    for length in range(len(legs) - 1, 1, -1):
        for subset in combinations(legs, length):
            if any(issue.startswith("Contradictory ") for issue in combination_issues(subset, games)):
                return "impossible"
    return "redundant"


def bounded_joint(analysis, legs, weights=None, *, already_validated=False):
    """Preserve duplicate/nested conditions and check joint bounds on one draw measure."""
    weights = weights or {}
    parsed = {}
    for value in legs:
        leg, _, (wins, _), _ = analysis._leg(value)
        parsed.setdefault(leg.event_key, (leg, wins))
    if not 1 <= len(parsed) <= 8:
        raise ValueError("A joint estimate requires one to eight unique conditions")
    masks, marginals = defaultdict(lambda: defaultdict(list)), []
    for leg, wins in parsed.values():
        masks[leg.game_id][leg.player_id].append(wins)
        marginals.append(_weighted_win(wins, weights.get(leg.game_id)))
    lower, upper = _bound(marginals)
    deterministic = None if already_validated else _deterministic_status([leg for leg, _ in parsed.values()], analysis.games)
    if deterministic == "impossible":
        return {"linked": 0., "half": 0., "product": prod(marginals), "bounds": (0., 0.), "impossible": True}
    linked, half = [], []
    for gid, group in masks.items():
        game_weights = weights.get(gid)
        subjects = [np.logical_and.reduce(values) for values in group.values()]
        coherent = _weighted_win(np.logical_and.reduce(subjects), game_weights)
        detached = prod(_weighted_win(value, game_weights) for value in subjects)
        linked.append(coherent)
        half.append(coherent if deterministic == "redundant" else (coherent + detached) / 2)
    linked, half = prod(linked), prod(half)
    if any(value < lower - 1e-10 or value > upper + 1e-10 for value in (linked, half)):
        raise ValueError("Joint forecast lies outside its marginal probability bounds")
    return {"linked": float(np.clip(linked, lower, upper)), "half": float(np.clip(half, lower, upper)),
            "product": prod(marginals), "bounds": (lower, upper), "impossible": False}


def _clock(day):
    return _as_of(pd.Timestamp(day))


def _available_players(view, cutoff, start, end):
    history = history_from_view(view, cutoff)
    game_days = history.game_date.astype("string").str[:10]
    return {(str(row["game_id"]), int(row["player_id"])): row
            for row in history.loc[game_days.between(start, end)].to_dict("records")}


class ScopedTrial:
    def __init__(self, view, settings, start, fit_through, validation_through, holdout_from):
        if not date.fromisoformat(fit_through) < date.fromisoformat(validation_through) < date.fromisoformat(holdout_from):
            raise ValueError("Use nonoverlapping fit, validation, and holdout dates")
        self.settings = settings
        self.fit_through, self.validation_through, self.holdout_from = fit_through, validation_through, holdout_from
        self.fit_cutoff = _clock(date.fromisoformat(fit_through) + timedelta(days=1))
        self.validation_cutoff = _clock(holdout_from)
        self.prior = (_available_players(view, self.fit_cutoff, start, fit_through),
                      _available_players(view, self.validation_cutoff, fit_through, validation_through))
        self.fit, self.validation, self.selected, self.omitted, self.marginals = [], [], [], [], []
        self.model = None
        self.coverage = Counter()
        self.reference = HeldOutJointTrial(settings, validation_through, holdout_from)

    def capture(self, day, contexts, banks, labels, actual, chosen, skipped):
        if self.validation_through < day < self.holdout_from or not banks:
            return
        self.reference.capture(day, contexts, banks, labels, actual, chosen, skipped)
        analysis = SlateAnalysis(banks)
        menu = _menu(analysis, contexts, self.settings)
        if day <= self.validation_through:
            if self.model is not None:
                raise ValueError("Slate replay must process dates chronologically")
            fitting = day <= self.fit_through
            cutoff, store, dest = ((self.fit_cutoff, self.prior[0], self.fit) if fitting else
                                   (self.validation_cutoff, self.prior[1], self.validation))
            dest.extend(LegObservation(day, leg, row["probability"], _label({"legs": [row]}, labels, store))
                        for leg, row in menu.values() if labels[leg.game_id]["available_at"] <= cutoff)
            return
        if self.model is None:
            self.model = TrustedMarginals(self.fit, self.validation)
        observations = [LegObservation(day, leg, row["probability"]) for leg, row in menu.values()]
        measures = self._weights(analysis, observations)
        selected_ids = {leg["leg_id"] for item, _ in chosen for leg in item["legs"]}
        for (leg, record), row in zip(menu.values(), observations, strict=True):
            outcome = _label({"legs": [record]}, labels, actual)
            if outcome is None:
                continue
            _, _, (wins, _), _ = analysis._leg(leg)
            self.marginals.append({"day": day, "outcome": outcome, "raw": row.probability,
                                   "narrow": _weighted_win(wins, measures.get(leg.game_id)), "family": row.family,
                                   "admitted": row.family in self.model.models, "selected": leg.leg_id in selected_ids})
        for group, entries, name in ((self.selected, chosen, "selected"), (self.omitted, skipped, "omitted")):
            self.coverage[f"{name}_candidates"] += len(entries)
            for item, _ in entries:
                outcome = _label(item, labels, actual)
                if outcome is None:
                    continue
                legs = item["legs"]
                raw = bounded_joint(analysis, legs, already_validated=True)
                revised = bounded_joint(analysis, legs, measures, already_validated=True) if measures else raw
                self.coverage["joint_bound_checks"] += 4
                self.coverage[f"{name}_with_admitted_family"] += int(any(
                    LegObservation(day, analysis._leg(leg)[0], leg["probability"]).family in self.model.models for leg in legs))
                group.append({"day": day, "outcome": outcome, "original": item["probability"], "raw_half": raw["half"],
                              "raw_independent": raw["product"], "narrow_linked": revised["linked"],
                              "narrow_half": revised["half"], "narrow_independent": revised["product"], "length": len(legs),
                              "scope": item["scope"], "market": item["market_group"],
                              "source": "validated_only" if all(leg["validation_status"] == "validated" for leg in legs)
                              else "contains_experimental"})

    def _weights(self, analysis, observations):
        admitted = [row for row in observations if row.family in self.model.models]
        masks = defaultdict(list)
        for row, target in zip(admitted, self.model.targets(admitted), strict=True):
            _, _, (wins, _), _ = analysis._leg(row.leg)
            masks[row.leg.game_id].append((wins, target))
        result = {}
        self.coverage["holdout_game_banks"] += len(analysis.games)
        self.coverage["banks_with_admitted_targets"] += len(masks)
        for gid, candidates in masks.items():
            conditions, targets = zip(*candidates, strict=True)
            try:
                result[gid] = shared_scenario_weights(np.column_stack(conditions), targets)
            except ValueError:
                self.coverage["failed_weights"] += 1
        return result

    def report(self):
        groups = defaultdict(list)
        # Keep unsupported requested categories visible in the report.
        for length in range(2, 6):
            groups[f"length:{length}"] = []
        for name in ("single_player", "same_team", "opposing_players", "same_game", "cross_game"):
            groups[f"scope:{name}"] = []
        for name in ("player_only", "team_only", "mixed"):
            groups[f"market:{name}"] = []
        groups["source:validated_only"], groups["source:contains_experimental"] = [], []
        for row in self.selected:
            for feature in ("length", "scope", "market", "source"):
                groups[f"{feature}:{row[feature]}"].append(row)
        for row in self.marginals:
            for feature in ("family", "admitted", "selected"):
                groups[f"marginal_{feature}:{row[feature]}"].append(row)
        subgroups = {}
        for key, cases in sorted(groups.items()):
            days = len({row["day"] for row in cases})
            if len(cases) < 20 or days < 3:
                subgroups[key] = {"status": "insufficient_evidence", "rows": len(cases), "days": days}
                continue
            marginal = key.startswith("marginal_")
            subgroups[key] = _matched_score(cases, ("raw", "narrow") if marginal else JOINT_FIELDS,
                                            "raw" if marginal else "original")
        return {"status": "historical_shadow_holdout" if self.selected else "insufficient_holdout",
                "fit_through": self.fit_through, "validation_through": self.validation_through, "holdout_from": self.holdout_from,
                "admitted_families": sorted(self.model.models) if self.model else [],
                "family_evidence": self.model.evidence if self.model else {},
                "admission": {"fit_minimum_rows": MIN_FIT_ROWS, "fit_minimum_dates": MIN_FIT_DAYS,
                              "validation_minimum_rows": MIN_VALIDATION_ROWS, "validation_minimum_dates": MIN_VALIDATION_DAYS,
                              "minimum_brier_gain": MIN_BRIER_GAIN, "paired_95pct_upper_required_below": 0},
                "coverage": dict(self.coverage), "selected": _matched_score(self.selected, JOINT_FIELDS, "original"),
                "shortlisted_unselected": _matched_score(self.omitted, JOINT_FIELDS, "original"),
                "all_scored_menu_conditions": _matched_score(self.marginals, ("raw", "narrow"), "raw"),
                "subgroups": subgroups, "phase45_matched_reference": self.reference.report(),
                "limitations": ["The original selector stays frozen. Marginal and probability changes never affect which cases are graded.",
                                "Pure leg independence is a diagnostic and can violate known deterministic relationships.",
                                "A shared reweighting can also move unadjusted marginals within its game.",
                                "Joint scoring compares an all-conditions-win event. It does not estimate wager payout or return.",
                                "This replay conditions player probabilities on participation. Saved prospective grades remain separate.",
                                "Paired day resampling retains overlapping forecasts for the same games and players within each date."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--config", type=Path, default=Path("phase42.toml"))
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--fit-through", default="2026-02-28")
    parser.add_argument("--validation-through", default="2026-04-12")
    parser.add_argument("--holdout-from", default="2026-10-20")
    parser.add_argument("--end", default="2026-12-12")
    parser.add_argument("--since", default="2026-12-10")
    parser.add_argument("--slates", type=int, default=64)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--samples", type=int, default=1500)
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    settings = IntelligenceSettings.load(args.config)
    if args.lengths:
        settings = replace(settings, combination_lengths=tuple(args.lengths))
    view = ParquetStore(args.root).view()
    trial = ScopedTrial(view, settings, args.start, args.fit_through, args.validation_through, args.holdout_from)
    with threadpool_limits(limits=1):
        replayed = replay(view, settings, start=args.start, end=args.end, slates=args.slates, games_per_slate=args.games,
                          samples=args.samples, capture=trial.capture)
    result = {"historical_pipeline": replayed, "challenger": trial.report(), "prospective": prospective(args.root, since=args.since)}
    atomic_bytes(args.out, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(args.out)


if __name__ == "__main__":
    main()
