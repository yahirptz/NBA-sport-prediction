"""Audit automatic slate selections and record why research lacks endorsement."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import ceil, floor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp
from src.preprocess import TARGETS


REVIEW_VERSION = "slate-endorsement-1"
_AVAILABILITY_SUPPORT = {"available", "confirmed_available", "not_listed_on_current_team_report"}
_VALIDATED = {"validated_production", "champion", "frozen_reference"}
_STALE_WARNINGS = {"stale_roster", "stale_player_history", "stale_injury_report", "stale_lineup", "stale_schedule"}


def equivalent_frozen_threshold(leg):
    """Identify the win boundary represented by a preserved classifier."""
    line = leg["threshold"]
    operator = leg["operator"]
    if operator in ("<", ">="):
        threshold = ceil(line)
    elif operator in (">", "<="):
        threshold = floor(line) + 1
    else:
        return False
    return TARGETS.get(leg.get("stat")) == threshold


def review_selection(candidate, players, *, min_player_games):
    """Review a frozen forecast for endorsement without reranking paper observations."""
    reasons = set()
    for leg in candidate["legs"]:
        if leg["market_type"] != "player_prop":
            if leg.get("validation_status") not in _VALIDATED:
                reasons.add("experimental_team_probability")
            continue
        # Matching the integer event does not turn a simulated probability into a classifier output.
        if leg.get("validation_status") not in _VALIDATED:
            reason = ("experimental_probability_at_validated_condition" if equivalent_frozen_threshold(leg)
                      else "threshold_outside_production_coverage")
            reasons.add(reason)
        player = players.get((str(leg["game_id"]), leg["player_id"]), {})
        availability = player.get("availability_evidence", leg.get("availability_evidence")) or leg.get("availability")
        if availability not in _AVAILABILITY_SUPPORT:
            reasons.add("participation_uncertain")
        if (leg.get("historical_support") or 0) < min_player_games:
            reasons.add("insufficient_comparable_history")
        if set(player.get("data_warnings") or ()) & _STALE_WARNINGS:
            reasons.add("stale_player_context")
    if candidate.get("validation_status") not in _VALIDATED:
        reasons.add("joint_probability_lacks_production_validation")
    return {"version": REVIEW_VERSION, "status": "abstained" if reasons else "endorsed",
            "reasons": sorted(reasons)}


def summarize_reviews(candidates):
    """Report a decision count with one explanatory reason per candidate and cause."""
    reviews = [item["selection_review"] for item in candidates]
    abstained = [review for review in reviews if review["status"] == "abstained"]
    return {"version": REVIEW_VERSION, "reviewed": len(reviews), "abstained": len(abstained),
            "endorsed": len(reviews) - len(abstained), "reasons": dict(
                Counter(reason for review in reviews for reason in review["reasons"])),
            "status": ("insufficient_eligible_candidates" if not reviews else
                       "abstained" if len(abstained) == len(reviews) else "reviewed")}


@dataclass(frozen=True)
class Condition:
    """Inputs available before grading a replay slate."""
    event: str
    day: str
    family: str
    direction: str
    probability: float
    historical_probability: float | None
    historical_support: int | None
    minutes_width: float | None
    production_condition: bool

    @property
    def group(self):
        return self.family, self.direction, int(self.probability * 5)


@dataclass(frozen=True)
class Slate:
    day: str
    menu: tuple
    results: dict
    selected: frozenset
    joint: tuple


class HistoricalFilter:
    """Screen historically overestimated regions with enough independent dates."""

    def __init__(self, slates, *, max_gap):
        grouped = defaultdict(list)
        for slate in slates:
            for row in slate.menu:
                if slate.results[row.event] is not None:
                    grouped[row.group].append((row.day, row.probability - slate.results[row.event]))
        self.known_through = max((slate.day for slate in slates), default=None)
        self.max_gap = max_gap
        self.regions = {key: {"scored": len(values), "dates": len({day for day, _ in values}),
                             "gap": float(np.mean([gap for _, gap in values]))}
                        for key, values in grouped.items()}
        self.rejected = {key for key, result in self.regions.items()
                         if result["scored"] >= 60 and result["dates"] >= 6 and result["gap"] > max_gap}

    def reasons(self, row):
        if self.known_through and row.day <= self.known_through:
            raise ValueError("Selection reliability calibration must precede the forecast date")
        return ("earlier_region_overestimation",) if row.group in self.rejected else ()


def _historical_probability(leg, donor):
    columns = donor.get("columns", ())
    own = donor.get("own_games", 0)
    if leg.stat not in columns or own < 1:
        return None
    idx = columns.index(leg.stat)
    values = np.asarray([row[idx] for row in donor["data"][:own]], dtype=float)
    known = np.isfinite(values)
    return float(leg.masks(values[known])[0].mean()) if known.any() else None


def _family(row):
    return f'player:{row["stat"]}' if row["player_id"] else f'team:{row["market_type"]}'


def _as_condition(day, leg, record, players):
    player = players.get((leg.game_id, leg.player_id), {})
    minutes = player.get("projections", {}).get("minutes", {})
    lower, upper = minutes.get("lower"), minutes.get("upper")
    width = upper - lower if lower is not None and upper is not None else None
    return Condition(leg.leg_id, day, _family(record), leg.operator, record["probability"],
                     _historical_probability(leg, player.get("donors", {})), record.get("historical_support"), width,
                     equivalent_frozen_threshold(record))


class SelectionTrial:
    def __init__(self, settings):
        self.settings = settings
        self.slates = []

    def capture(self, day, contexts, banks, labels, actual, chosen, skipped):
        if not banks:
            return
        from src.phase42.slate import SlateAnalysis
        from src.phase42.slate_benchmark import _label
        from src.phase45.joint import _menu

        analysis = SlateAnalysis(banks)
        players = {(str(context.player["game"]["game_id"]), row["player_id"]): row
                   for context in contexts for row in context.player["players"]}
        selected = {leg["leg_id"] for candidate, _ in chosen for leg in candidate["legs"]}
        menu = _menu(analysis, contexts, self.settings)
        conditions = tuple(_as_condition(day, leg, record, players) for leg, record in menu.values())
        # Labels are separate from inputs until after the policies have chosen their conditions.
        results = {event: _label({"legs": [record]}, labels, actual) for event, (_, record) in menu.items()}
        joint = tuple((candidate["probability"], candidate["independence"],
                       tuple(leg["leg_id"] for leg in candidate["legs"]), _label(candidate, labels, actual))
                      for candidate, _ in chosen)
        self.slates.append(Slate(day, conditions, results, frozenset(selected), joint))


def _selected(slate, policy, fitted=None):
    legacy = [row for row in slate.menu if row.event in slate.selected]
    count = len(legacy)
    if policy == "all_eligible":
        return list(slate.menu)
    if policy == "existing":
        return legacy
    if policy == "top_probability":
        return sorted(slate.menu, key=lambda row: (-row.probability, row.event))[:count]
    if policy == "frozen_condition_equivalents":
        return sorted((row for row in slate.menu if row.production_condition),
                      key=lambda row: (-row.probability, row.event))[:count]
    if policy == "research_player_only":
        return sorted((row for row in slate.menu if row.family.startswith("player:") and not row.production_condition),
                      key=lambda row: (-row.probability, row.event))[:count]
    if policy == "random_matched_count":
        rng = np.random.default_rng(int(slate.day.replace("-", "")))
        return [slate.menu[index] for index in rng.choice(len(slate.menu), count, replace=False)]
    if policy == "observed_history":
        return sorted((row for row in slate.menu if row.historical_probability is not None),
                      key=lambda row: (-row.historical_probability, row.event))[:count]
    if policy == "fitted_reliability":
        return [row for row in legacy if not fitted.reasons(row)]
    raise ValueError(f"Unknown replay selection policy {policy}")


def _compare_by_day(observations, baseline):
    """Resample dates shared by the two policies, keeping within-date overlap."""
    def by_day(entries):
        result = defaultdict(list)
        for day, outcome, probability in entries:
            if outcome is not None:
                result[day].append(((probability - outcome)**2, probability - outcome))
        return result

    active, reference = by_day(observations), by_day(baseline)
    days = sorted(active.keys() & reference.keys())
    if not days:
        return {"matched_dates": 0}
    differences = np.array([np.mean(active[day], axis=0) - np.mean(reference[day], axis=0) for day in days])
    result = {"matched_dates": len(days), "mean_date_brier_difference": float(differences[:, 0].mean()),
              "mean_date_calibration_gap_difference": float(differences[:, 1].mean())}
    if len(days) >= 2:
        rng = np.random.default_rng(4601)
        bootstrap = differences[rng.integers(len(days), size=(999, len(days)))].mean(axis=1)
        interval = np.quantile(bootstrap, [.025, .975], axis=0)
        result |= {"brier_difference_day_cluster_95pct": interval[:, 0].tolist(),
                   "calibration_gap_day_cluster_95pct": interval[:, 1].tolist()}
    return result


def _measure(observations):
    from src.phase44.audit import classification_metrics

    result = classification_metrics([{"outcome": y, "probability": p} for _, y, p in observations])
    result["captured"] = len(observations)
    result["distinct_scored_dates"] = len({day for day, y, _ in observations if y is not None})
    if result["n"]:
        result["calibration_gap"] = result["mean_probability"] - result["observed_probability_sample_rate"]
    return result


def _scored(slates, policy, fitted=None):
    observations, picked = [], []
    for slate in slates:
        selected = _selected(slate, policy, fitted)
        picked.extend(selected)
        observations.extend((slate.day, slate.results[row.event], row.probability) for row in selected)
    return observations, picked


def _policy_report(slates, policy, baseline, fitted=None):
    observations, selected = _scored(slates, policy, fitted)
    stats = _measure(observations) | _compare_by_day(observations, baseline)
    eligible = sum(len(slate.menu) for slate in slates)
    held = sum(len(_selected(slate, "existing")) for slate in slates)
    stats |= {"eligible_menu_conditions": eligible, "coverage": len(selected) / eligible if eligible else None,
              "category_composition": dict(Counter(row.family for row in selected))}
    if fitted is not None:
        stats |= {"abstained": held - len(selected), "abstention_frequency": (held - len(selected)) / held if held else None}
    if policy == "observed_history":
        simple = [(day, actual, row.historical_probability) for (day, actual, _), row in zip(observations, selected, strict=True)]
        stats["unweighted_own_history_on_same_conditions"] = _measure(simple) | _compare_by_day(simple, observations)
    return stats


def _bias_groups(slates):
    selected, other = defaultdict(list), defaultdict(list)
    for slate in slates:
        for row in slate.menu:
            group = selected if row.event in slate.selected else other
            observation = (slate.day, slate.results[row.event], row.probability)
            labels = [row.family, f"direction:{row.direction}", f"band:{row.group[-1]}",
                      "exact_frozen_condition" if row.production_condition else "other_condition"]
            if row.minutes_width is not None:
                labels.append("minutes_width_above_12" if row.minutes_width > 12 else "minutes_width_at_most_12")
            if row.family.startswith("player:") and row.historical_support:
                labels.append("player_history_at_least_24" if row.historical_support >= 24 else "player_history_below_24")
            for label in labels:
                group[label].append(observation)
    return {label: {"selected": _measure(selected[label]), "unselected": _measure(other[label]),
                    "selected_minus_unselected": _compare_by_day(selected[label], other[label])}
            for label in sorted(selected.keys() | other.keys())}


def _chronic_selection(slates):
    selected = []
    controls = []
    for slate in slates:
        repeated = Counter(event for _, _, legs, _ in slate.joint for event in legs)
        for row in slate.menu:
            actual = slate.results[row.event]
            if repeated[row.event] >= 3:
                selected.append((slate.day, actual, row.probability))
            elif repeated[row.event]:
                controls.append((slate.day, actual, row.probability))
    return {"at_least_three_joint_appearances": _measure(selected), "one_or_two_joint_appearances": _measure(controls),
            "frequently_selected_minus_other_selected": _compare_by_day(selected, controls)}


def _joint_report(slates, fitted):
    original, filtered, independent = [], [], []
    for slate in slates:
        declined = {row.event for row in slate.menu if fitted.reasons(row)}
        for linked, product, legs, outcome in slate.joint:
            item = (slate.day, outcome, linked)
            original.append(item)
            independent.append((slate.day, outcome, product))
            if not declined.intersection(legs):
                filtered.append(item)
    return {"original": _measure(original), "independent": _measure(independent),
            "reliability_filtered": _measure(filtered) | _compare_by_day(filtered, original),
            "abstained_combinations": len(original) - len(filtered)}


def _split(slates, fit_through, validate_through, holdout_from):
    if not fit_through < validate_through < holdout_from:
        raise ValueError("Selection fitting, validation and holdout dates must be disjoint and chronological")
    train = [slate for slate in slates if slate.day <= fit_through]
    validation = [slate for slate in slates if fit_through < slate.day <= validate_through]
    holdout = [slate for slate in slates if slate.day >= holdout_from]
    if min(len(train), len(validation), len(holdout)) < 2:
        raise ValueError("Selection replay requires multiple independent days in each chronological window")
    return train, validation, holdout


def trial_report(slates, *, fit_through, validate_through, holdout_from):
    train, validation, holdout = _split(slates, fit_through, validate_through, holdout_from)
    policies = ("all_eligible", "existing", "top_probability", "frozen_condition_equivalents",
                "research_player_only", "random_matched_count", "observed_history")
    validation_baseline, _ = _scored(validation, "existing")
    comparisons = {}
    for tolerance in (.06, .09, .12):
        candidate = HistoricalFilter(train, max_gap=tolerance)
        result = _policy_report(validation, "fitted_reliability", validation_baseline, candidate)
        comparisons[tolerance] = result | {"regions_rejected": len(candidate.rejected)}
    # Select from alternatives only on validation dates, with a predeclared coverage budget.
    supported = [(value["brier"], key) for key, value in comparisons.items()
                 if value["n"] and value["abstention_frequency"] <= .40]
    tolerance = min(supported)[1] if supported else .12
    frozen = HistoricalFilter(train, max_gap=tolerance)
    baseline, _ = _scored(holdout, "existing")
    individual = {policy: _policy_report(holdout, policy, baseline) for policy in policies}
    individual["fitted_reliability"] = _policy_report(holdout, "fitted_reliability", baseline, frozen)
    soft = individual["fitted_reliability"]
    interval = soft.get("brier_difference_day_cluster_95pct")
    validated = bool(soft["abstained"] and interval and interval[1] < 0 and soft["abstention_frequency"] <= .40)
    return {"partition": {name: {"first": group[0].day, "last": group[-1].day, "dates": len(group),
                                 "eligible_conditions": sum(len(slate.menu) for slate in group)}
                          for name, group in zip(("fit", "selection", "holdout"), (train, validation, holdout), strict=True)},
            "selection_validation_only": comparisons,
            "fitted_policy": {"gap_limit": tolerance, "regions_rejected": len(frozen.rejected),
                              "holdout_passed_paired_brier_and_coverage": validated,
                              "minimum_region_scored": 60, "minimum_region_dates": 6,
                              "evaluation_scope": "Forecast discrimination and calibration on different selected populations, grouped by slate date"},
            "individual_holdout": individual, "joint_holdout": _joint_report(holdout, frozen),
            "holdout_bias_groups": _bias_groups(holdout), "condition_reuse": _chronic_selection(holdout),
            "limitations": ["Historical menu probabilities come from the existing scenario model, including the exact frozen-condition equivalents.",
                            "Exact model-version comparisons require genuine prospective matching; validated probability and a condition equivalent are different.",
                            "Archived injury and lineup evidence is insufficient for replaying uncertainty at current live coverage."]}


def prospective_individual(root, *, start, end):
    """Use original recommendation evidence and the exact official box revision."""
    from src.phase2.ledger import Ledger
    from src.phase2.targets import OPERATORS
    from src.phase4.analysis import AnalysisStore
    from src.phase4.joint import PropLeg
    from src.phase4.recommendations import _event_key
    from src.phase42.slate import player_value
    from src.phase44.audit import _finite, _paired_brier
    from src.phase45.audit import _official_boxes

    ledger, props = Ledger(root), AnalysisStore(root)
    games = {row["game_id"]: row for row in ledger.games() if start <= row["game_date"] <= end}
    revisions = {row["game_id"]: row["box_revision"] for row in ledger.official_evaluation_revisions()
                 if row["game_id"] in games}
    players, _, _ = _official_boxes(ParquetStore(root).view(), [
        {"legs": [{"game_id": gid, "revision": revision, "source": "official"}]}
        for gid, revision in revisions.items()])
    sets = defaultdict(list)
    compositions = defaultdict(Counter)
    captured_games, abstentions, scores, date_sets = set(), Counter(), [], defaultdict(set)
    related = defaultdict(list)
    for gid, game in games.items():
        record = props.get(game["official_snapshot_id"]) if game.get("official_snapshot_id") else None
        if not record or record.get("stage") != "final" or "recommendations" not in record:
            continue
        deadline = min(timestamp(game["tipoff_at"]), timestamp(game.get("actual_tipoff_at") or game["tipoff_at"]))
        if not timestamp(record["cutoff_at"]) <= timestamp(record["created_at"]) < deadline:
            continue
        day = game["game_date"]
        captured_games.add(gid)
        menu = [row for player in record["players"] for row in player.get("individual_predictions", ())
                if timestamp(row["cutoff_at"]) <= timestamp(record["created_at"])]
        outcomes = {}
        for row in menu:
            if not row["eligible"]:
                abstentions.update(set(row.get("selection_reasons", ())))
            if row["recent_hit_rate"] is not None:
                scores.append((row["probability"], row["recent_hit_rate"], row["ranking_score"]))
            key = row["player_id"], row["stat"], row["operator"], row["threshold"]
            if key not in outcomes:
                player = players.get((gid, revisions.get(gid), row["player_id"])) or {}
                value = player_value(row["stat"], player) if player.get("played") is True else None
                outcomes[key] = int(OPERATORS[row["operator"]](value, row["threshold"])) if _finite(value) else None
            if outcomes[key] is not None:
                event = _event_key(PropLeg(row["stat"], row["operator"], row["threshold"]))
                related[(gid, row["cutoff_at"], row["player_id"], event)].append(row | {
                    "outcome": outcomes[key], "game_date": day})
        selected = record["recommendations"]
        count = len(selected)
        eligible = [row for row in menu if row["eligible"]]
        ranked = sorted(eligible, key=lambda row: -row["probability"])
        control = np.random.default_rng(int(gid)).choice(len(eligible), size=min(count, len(eligible)), replace=False)
        groups = {"all_captured": menu, "all_eligible": eligible, "existing": selected,
                  "highest_probability": ranked[:count], "random_matched_count": [eligible[idx] for idx in control],
                  "production_only": [row for row in ranked if row["validation_status"] in _VALIDATED][:count],
                  "challenger_only": [row for row in ranked if row["validation_status"] == "shadow"][:count],
                  "experimental_only": [row for row in ranked if row["validation_status"] == "empirical_research"][:count],
                  "history_ranked": sorted(eligible, key=lambda row: -(row["historical_hit_rate"] or 0.))[:count]}
        for name, conditions in groups.items():
            if conditions:
                date_sets[name].add(day)
            for row in conditions:
                label = outcomes.get((row["player_id"], row["stat"], row["operator"], row["threshold"]))
                sets[name].append((day, label, row["probability"]))
                compositions[name][f'{row["validation_status"]}:{row["stat"]}'] += 1
    baseline = sets.get("existing", ())
    menu_size = len(sets["all_captured"])
    coefficients = np.corrcoef(np.asarray(scores).T) if len(scores) > 1 and np.std(scores, axis=0).min() > 0 else None
    pairs = defaultdict(list)
    for variants in related.values():
        reference = next((row for row in variants if row["validation_status"] in _VALIDATED), None)
        if reference is None:
            continue
        challengers = {row["model_version"]: row for row in variants if row["validation_status"] == "shadow"
                       and row["outcome"] == reference["outcome"]}
        for version, challenger in challengers.items():
            pairs[version, challenger["stat"]].append((reference, challenger))
    return {"start": start, "end": end, "games_with_frozen_research": len(captured_games),
            "official_box_revisions": len(revisions.keys() & captured_games), "ineligibility_reasons": dict(abstentions),
            "eligibility_coverage": len(sets["all_eligible"]) / menu_size if menu_size else None,
            "overlapping_ranking_inputs": {"conditions": len(scores),
                "probability_vs_recent_hit_rate_pearson": float(coefficients[0, 1]) if coefficients is not None else None,
                "score_vs_probability_pearson": float(coefficients[2, 0]) if coefficients is not None else None,
                "score_vs_recent_hit_rate_pearson": float(coefficients[2, 1]) if coefficients is not None else None},
            "matched_shadow_versions": [{
                "version": version, "stat": stat, "shadow_minus_production_brier": _paired_brier(observations),
                "shadow": _measure([(row["game_date"], row["outcome"], row["probability"]) for _, row in observations]),
                "matched_production": _measure([(row["game_date"], row["outcome"], row["probability"])
                                                for row, _ in observations])}
                for (version, stat), observations in sorted(pairs.items())],
            "policies": {name: _measure(values) | _compare_by_day(values, baseline) | {
                "dates_with_captures": len(date_sets[name]), "coverage_of_captured": len(values) / menu_size if menu_size else None,
                "category_composition": dict(compositions[name])} for name, values in sets.items()},
            "scope": "Original final recommendation menus and rankings from locked player research; available labels use the official box revision."}


def main(argv=None):
    from src.phase42.config import IntelligenceSettings
    from src.phase44.joint import replay

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--config", type=Path, default=Path("phase42.toml"))
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--fit-through", default="2026-03-15")
    parser.add_argument("--validate-through", default="2026-04-12")
    parser.add_argument("--holdout-from", default="2026-10-20")
    parser.add_argument("--end", default="2026-12-12")
    parser.add_argument("--slates", type=int, default=90)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--samples", type=int, default=1500)
    parser.add_argument("--prospective-from", default="2026-12-10")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    options = IntelligenceSettings.load(args.config)
    trial = SelectionTrial(options)
    with threadpool_limits(limits=2):
        results = replay(ParquetStore(args.root).view(), options, start=args.start, end=args.end,
                         slates=args.slates, games_per_slate=args.games, samples=args.samples, capture=trial.capture)
        policy = trial_report(trial.slates, fit_through=args.fit_through, validate_through=args.validate_through,
                              holdout_from=args.holdout_from)
    output = {"historical_replay": results, "selection_reliability": policy,
              "prospective_individual": prospective_individual(args.root, start=args.prospective_from, end=args.end)}
    atomic_bytes(args.output, json.dumps(output, indent=2, allow_nan=False).encode())
    return output


if __name__ == "__main__":
    main()
