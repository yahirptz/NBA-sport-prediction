"""Run a held-out joint forecast replay with coherent marginal recalibration."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import date
import json
from math import prod
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import probability_metrics
from src.phase42.config import IntelligenceSettings
from src.phase42.service import candidate_menu
from src.phase42.slate import SLATE_VERSION, SlateAnalysis, SlateLeg
from src.phase42.slate_benchmark import _label
from src.phase44.calibration import fit_calibrator
from src.phase44.joint import prospective, replay


CALIBRATION_VERSION = f"{SLATE_VERSION}/phase45-marginal-platt-1"
HALF_LINKAGE = .5
TILT_PENALTY = .125


@dataclass(frozen=True)
class LegObservation:
    """An exact game occurrence, condition, forecaster, and its verified outcome."""

    day: str
    leg: SlateLeg
    probability: float
    outcome: int | None = None

    @property
    def family(self):
        return f"player:{self.leg.stat}" if self.leg.player_id else f"team:{self.leg.market_type}"


class MarginalCalibration:
    """Fit monotone marginal targets with capped family influence on sparse groups."""

    def __init__(self, observations):
        known = {row.leg.leg_id: row for row in observations if row.outcome is not None}
        by_family = defaultdict(list)
        for record in known.values():
            by_family[record.family].append(record)
        self.pooled = self._fit(list(known.values()), min_rows=200, min_dates=10)
        self.families = {key: self._fit(values, min_rows=120, min_dates=8) for key, values in by_family.items()}
        self.support = {key: {"rows": len(values), "dates": len({row.day for row in values})}
                        for key, values in sorted(by_family.items())}

    @staticmethod
    def _fit(rows, *, min_rows, min_dates):
        try:
            return fit_calibrator("platt", [row.probability for row in rows], [row.outcome for row in rows],
                                  [row.day for row in rows], model_version=CALIBRATION_VERSION,
                                  min_rows=min_rows, min_dates=min_dates)
        except ValueError:
            return None

    def targets(self, observations):
        values = np.asarray([row.probability for row in observations])
        days = np.asarray([row.day for row in observations])
        if not len(values) or self.pooled is None:
            return values
        pooled = self.pooled.apply(values, model_version=CALIBRATION_VERSION, observation_dates=days)
        result = pooled.copy()
        names = np.asarray([row.family for row in observations])
        for family, model in self.families.items():
            use = names == family
            if model is not None and use.any():
                local = model.apply(values[use], model_version=CALIBRATION_VERSION, observation_dates=days[use])
                strength = model.rows / (model.rows + 200)
                result[use] = pooled[use] + strength * (local - pooled[use])
        return result

    def provenance(self):
        return {"method": "positive-slope Platt; each supported statistical family shrinks toward pooled",
                "version": CALIBRATION_VERSION, "pooled": asdict(self.pooled) if self.pooled else None,
                "families": {key: info | {"fit": asdict(self.families[key]) if self.families[key] else None}
                             for key, info in self.support.items()}}


def shared_scenario_weights(masks, targets, *, penalty=TILT_PENALTY):
    """Find regularized scenario weights from simultaneous marginal targets.

    A single distribution is returned per game, so impossible conjunctions stay
    impossible and every subset comparison uses the same probability measure.
    A penalty preserves the original measure when labels cannot justify a change.
    """
    x, q = np.asarray(masks, dtype=float), np.asarray(targets, dtype=float)
    if (x.ndim != 2 or not len(x) or q.shape != (x.shape[1],) or
            not np.isin(x, (0, 1)).all() or not np.isfinite(q).all() or not ((0 <= q) & (q <= 1)).all()
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Supply aligned scenario masks, probability targets and a positive penalty")
    if not x.shape[1]:
        return np.full(len(x), 1 / len(x))

    original = x.mean(axis=0)
    center = x - original
    difference = q - original

    def objective(coefficients):
        logits = center @ coefficients
        normalizer = logsumexp(logits)
        weights = np.exp(logits - normalizer)
        loss = normalizer - np.log(len(x)) - difference @ coefficients + .5 * penalty * (coefficients @ coefficients)
        gradient = center.T @ weights - difference + penalty * coefficients
        return loss, gradient

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 45})
    if not fit.success:
        raise ValueError("Scenario reweighting did not converge")
    logits = center @ fit.x
    return np.exp(logits - logsumexp(logits))


def _weighted_win(mask, weights):
    score = np.dot(mask, weights) if weights is not None else mask.mean()
    return float(np.clip(score, 0, 1))


def coherent_joint(analysis, legs, weights, *, linkage=1.):
    """Evaluate aligned probabilities from shared draws and an optional subject mixture."""
    if not 0 <= linkage <= 1:
        raise ValueError("Linkage must be a mixture weight in [0, 1]")
    grouped, marginal = defaultdict(lambda: defaultdict(list)), []
    for value in legs:
        leg, _, (win, _), _ = analysis._leg(value)
        group_weights = weights.get(leg.game_id)
        marginal.append(_weighted_win(win, group_weights))
        grouped[leg.game_id][leg.player_id].append(win)
    if not marginal:
        raise ValueError("A joint forecast needs at least one condition")
    per_game = []
    for gid, groups in grouped.items():
        game_weight = weights.get(gid)
        subjects = [np.logical_and.reduce(masks) for masks in groups.values()]
        linked = _weighted_win(np.logical_and.reduce(subjects), game_weight)
        detached = prod(_weighted_win(wins, game_weight) for wins in subjects)
        per_game.append(linkage * linked + (1 - linkage) * detached)
    return min(prod(per_game), min(marginal)), tuple(marginal)


def score_thirds(game):
    """Put equal prior mass in three total-score regimes, splitting boundaries."""
    if game.home_scores is None:
        return None
    count = game.samples
    order = np.argsort(game.home_scores + game.away_scores, kind="stable")
    low = np.arange(count)[:, None]
    edges = np.linspace(0, count, 4)
    fractions = np.maximum(0., np.minimum(low + 1, edges[1:]) - np.maximum(low, edges[:-1]))
    result = np.empty((count, 3))
    result[order] = fractions / (count / 3)
    return result


def shared_score_joint(analysis, conditions, regimes):
    """Test one shared total-score regime across games on the same draw marginals."""
    groups = defaultdict(list)
    for source in conditions:
        leg, _, (wins, _), _ = analysis._leg(source)
        groups[leg.game_id].append(wins)
    if len(groups) < 2 or any(regimes.get(gid) is None for gid in groups):
        return None
    estimates = []
    for gid, masks in groups.items():
        convolution = np.logical_and.reduce(masks)
        estimates.append(convolution @ regimes[gid])
    return float(np.clip(np.prod(estimates, axis=0).mean(), 0., 1.))


def _matched_score(cases, fields, baseline):
    if not cases:
        return {"rows": 0, "days": 0}
    dates = [record["day"] for record in cases]
    actual = np.asarray([record["outcome"] for record in cases], dtype=float)
    p_ref = np.asarray([record[baseline] for record in cases])
    counts = np.asarray(list(Counter(dates).values()), dtype=float)
    results = {"rows": len(actual), "days": len(counts), "weight_effective_dates": float(counts.sum()**2 / (counts @ counts))}
    for metric in fields:
        estimate = np.asarray([record[metric] for record in cases])
        delta = (estimate - actual)**2 - (p_ref - actual)**2
        results[metric] = probability_metrics(actual, estimate) | {"paired_brier_delta": float(delta.mean()),
            "day_cluster_ci": paired_day_bootstrap(dates, delta), "mean": float(estimate.mean()), "observed": float(actual.mean())}
    return results


def _menu(analysis, contexts, settings):
    """Recreate all nominal menu calls as the historical slate shrinks."""
    times = sorted({item.team["game"]["tipoff_at"] for item in contexts})
    result = {}
    for tipoff in times:
        remaining = [item for item in contexts if item.team["game"]["tipoff_at"] >= tipoff]
        for value in candidate_menu(analysis, remaining, settings):
            leg, _, _, record = analysis._leg(value)
            result.setdefault(leg.leg_id, (leg, record))
    return result


class HeldOutJointTrial:
    """Record the exact live selector candidates, with outcome information used only for grading."""

    def __init__(self, settings, fit_through, holdout_from):
        if date.fromisoformat(fit_through) >= date.fromisoformat(holdout_from):
            raise ValueError("The calibration window must precede the holdout")
        self.settings = settings
        self.fit_through, self.holdout_from = fit_through, holdout_from
        self.fit_legs = {}
        self.model = None
        self.selected, self.omitted, self.marginals = [], [], []
        self.cross_fit = []
        self.failed_tilts = 0
        self.ess = []

    def capture(self, day, contexts, banks, labels, actual, chosen, skipped):
        if self.fit_through < day < self.holdout_from or not banks:
            return
        analysis = SlateAnalysis(banks)
        menu = _menu(analysis, contexts, self.settings)
        observations = [LegObservation(day, leg, row["probability"], _label({"legs": [row]}, labels, actual))
                        for leg, row in menu.values()]
        regimes = {gid: score_thirds(bank) for gid, bank in banks.items()}
        if day <= self.fit_through:
            if self.model is not None:
                raise ValueError("Replay slates must be processed chronologically")
            self.fit_legs.update({row.leg.leg_id: row for row in observations})
            for item, _ in chosen:
                if (linked := shared_score_joint(analysis, item["legs"], regimes)) is not None:
                    if (outcome := _label(item, labels, actual)) is not None:
                        self.cross_fit.append({"day": day, "outcome": outcome, "original": item["probability"], "shared": linked})
            return
        if self.model is None:
            self.model = MarginalCalibration(self.fit_legs.values())
        targets = self.model.targets(observations)
        measures = self._weights(analysis, observations, targets)
        selected_ids = {leg["leg_id"] for item, _ in chosen for leg in item["legs"]}
        for leg, target in zip(observations, targets, strict=True):
            if leg.outcome is None:
                continue
            _, _, (win, _), _ = analysis._leg(leg.leg)
            self.marginals.append({"day": day, "outcome": leg.outcome, "raw": leg.probability,
                "target": float(target), "weighted": _weighted_win(win, measures.get(leg.leg.game_id)),
                "family": leg.family, "direction": leg.leg.operator,
                "selected": leg.leg.leg_id in selected_ids, "leg_id": leg.leg.leg_id})
        for output, entries in ((self.selected, chosen), (self.omitted, skipped)):
            for item, _ in entries:
                outcome = _label(item, labels, actual)
                if outcome is not None:
                    output.append(self._grade(analysis, day, item, outcome, measures, regimes))

    def _weights(self, analysis, observations, targets):
        rows = defaultdict(list)
        for row, target in zip(observations, targets, strict=True):
            _, _, (wins, _), _ = analysis._leg(row.leg)
            rows[row.leg.game_id].append((wins, target))
        result = {}
        if not self.model.pooled:
            return result
        for game_id, values in rows.items():
            masks, expected = zip(*values, strict=True)
            try:
                weights = shared_scenario_weights(np.column_stack(masks), expected)
            except ValueError:
                self.failed_tilts += 1
                continue
            self.ess.append(float(1 / (len(weights) * (weights @ weights))))
            result[game_id] = weights
        return result

    @staticmethod
    def _grade(analysis, day, item, outcome, measures, regimes):
        legs = item["legs"]
        weighted, marginal = coherent_joint(analysis, legs, measures)
        raw_half, _ = coherent_joint(analysis, legs, {}, linkage=HALF_LINKAGE)
        weighted_half, _ = coherent_joint(analysis, legs, measures, linkage=HALF_LINKAGE)
        return {"day": day, "outcome": outcome, "original": item["probability"],
                "independent": item["independence"], "raw_half": raw_half, "weighted": weighted,
                "weighted_independent": prod(marginal), "weighted_half": weighted_half,
                "length": len(legs), "scope": item["scope"], "market_group": item["market_group"],
                "leg_ids": [leg["leg_id"] for leg in legs], "shared": shared_score_joint(analysis, legs, regimes)}

    def _cross_game_report(self):
        dates = {row["day"] for row in self.cross_fit}
        held = [row for row in self.selected if row["shared"] is not None]
        if len(dates) < 10 or min(len(self.cross_fit), len(held)) < 50:
            return {"status": "insufficient_evidence", "fit_rows": len(self.cross_fit),
                    "fit_dates": len(dates), "holdout_rows": len(held)}
        earlier = {}
        for weight in (0., .25, .5, .75, 1.):
            errors = [((1 - weight) * row["original"] + weight * row["shared"] - row["outcome"])**2
                      for row in self.cross_fit]
            earlier[weight] = float(np.mean(errors))
        selected_weight = min(earlier, key=earlier.get)
        scored = [row | {"fitted": (1 - selected_weight) * row["original"] + selected_weight * row["shared"]} for row in held]
        return {"status": "historical_shadow_holdout", "fit_rows": len(self.cross_fit), "fit_dates": len(dates),
                "earlier_brier_by_linkage": earlier, "selected_weight": selected_weight,
                "holdout": _matched_score(scored, ("original", "fitted", "shared"), "original"),
                "method": "Condition each game on equal-mass total-score bands. Compare mixing a common regime "
                          "across games versus factoring games independently while preserving all game marginals."}

    def report(self):
        if not self.selected:
            return {"status": "insufficient_evidence", "training_distinct_legs": len(self.fit_legs)}
        joint_fields = ("original", "independent", "raw_half", "weighted", "weighted_independent", "weighted_half")
        leg_fields = ("raw", "target", "weighted")
        groups = defaultdict(list)
        for row in self.selected:
            for feature in ("length", "scope", "market_group"):
                groups[f"{feature}:{row[feature]}"].append(row)
        for row in self.marginals:
            for feature in ("family", "direction"):
                groups[f"marginal:{feature}:{row[feature]}"].append(row)
        breakdown = {}
        for key, items in sorted(groups.items()):
            days = len({row["day"] for row in items})
            breakdown[key] = ({"rows": len(items), "days": days, "status": "insufficient_subgroup_evidence"}
                              if len(items) < 20 or days < 3 else
                              _matched_score(items, leg_fields if key.startswith("marginal") else joint_fields,
                                             "raw" if key.startswith("marginal") else "original"))
        return {
            "status": "historical_shadow_holdout" if self.model.pooled else "insufficient_marginal_fit",
            "fit_through": self.fit_through, "holdout_from": self.holdout_from,
            "calibration": self.model.provenance(), "penalty": TILT_PENALTY,
            "training_distinct_legs": sum(row.outcome is not None for row in self.fit_legs.values()),
            "heldout_distinct_legs": len({leg for row in self.selected for leg in row["leg_ids"]}),
            "selected": _matched_score(self.selected, joint_fields, "original"),
            "shortlisted_unselected": _matched_score(self.omitted, joint_fields, "original"),
            "all_scored_menu_conditions": _matched_score(self.marginals, leg_fields, "raw"),
            "selected_conditions": _matched_score([row for row in self.marginals if row["selected"]], leg_fields, "raw"),
            "unselected_conditions": _matched_score([row for row in self.marginals if not row["selected"]], leg_fields, "raw"),
            "subgroups": breakdown, "scenario_weight_ess_ratio": ({"minimum": min(self.ess), "mean": float(np.mean(self.ess))}
                                                                 if self.ess else None),
            "failed_game_tilts": self.failed_tilts,
            "cross_game_common_score_factor": self._cross_game_report(),
            "notes": ["Confidence intervals resample whole slate dates; weighted effective dates are an inverse concentration "
                      "diagnostic and do not establish independence across dates.",
                      "Calibration targets can disagree; one common feasible measure per game preserves event nesting and "
                      "the scoring constraints of its source simulation.",
                      "The primary joint comparison factors games conditionally; the separate shared-score trial tests that "
                      "assumption. Availability and complete team opportunity allocation are outside these archived "
                      "simulations.", "Shadow evidence has no production effect."],
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--config", type=Path, default=Path("phase42.toml"))
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--fit-through", default="2026-04-12")
    parser.add_argument("--holdout-from", default="2026-10-20")
    parser.add_argument("--end", default="2026-12-10")
    parser.add_argument("--since", default="2026-12-10")
    parser.add_argument("--slates", type=int, default=64)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--samples", type=int, default=1500)
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    settings = IntelligenceSettings.load(args.config)
    if args.lengths:
        settings = replace(settings, combination_lengths=tuple(args.lengths))
    trial = HeldOutJointTrial(settings, args.fit_through, args.holdout_from)
    with threadpool_limits(limits=1):
        historical = replay(ParquetStore(args.root).view(), settings, start=args.start, end=args.end, slates=args.slates,
                            games_per_slate=args.games, samples=args.samples, capture=trial.capture)
    report = {"historical_pipeline": historical, "heldout_experiment": trial.report(),
              "prospective": prospective(args.root, since=args.since)}
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_bytes(args.out, output.encode())
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
