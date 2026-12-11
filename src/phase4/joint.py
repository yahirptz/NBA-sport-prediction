"""Game-level Monte Carlo analysis over intact, point-in-time box scores."""
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, zip_longest
from math import ceil, floor, isfinite, sqrt
from numbers import Integral, Real

import numpy as np
import pandas as pd

from src.phase1.features import LEGACY_FINAL_HOUR
from src.phase2.targets import OPERATORS
from src.phase3.distribution import (
    COMBINATIONS, CORRELATION_STATS, EASTERN, SUPPORTED_TARGETS, JointForecast,
)

PHASE3_METHOD = "phase3_joint"
PHASE4_METHOD = "phase4_regularized_joint"
MODEL_VERSIONS = {PHASE3_METHOD: "phase3-weighted-box-v1", PHASE4_METHOD: "phase4-own-history-mixture-v1"}
SIMULATION_COUNTS = (5_000, 10_000, 25_000, 50_000)
DEFAULT_SIMULATIONS = 10_000
OWN_HISTORY_MIX = .5
_OPERATOR_ALIASES = {
    "over": ">", "under": "<", "gt": ">", "lt": "<", "gte": ">=", "lte": "<=",
    "at_least": ">=", "at_most": "<=",
}
_BINARIES = {"double_double", "triple_double"}
_BOX_RELATIONS = (
    ("pts", "fg3m", 3), ("pts", "fgm", 2), ("pts", "ftm", 1), ("fgm", "fg3m", 1),
    ("fga", "fgm", 1), ("fga", "fg3a", 1), ("fga", "fg3m", 1), ("fg3a", "fg3m", 1),
    ("fta", "ftm", 1), ("reb", "oreb", 1), ("reb", "dreb", 1), ("double_double", "triple_double", 1),
)


@dataclass(frozen=True, order=True)
class PropLeg:
    statistic: str
    operator: str
    line: float

    def __post_init__(self):
        operator = _OPERATOR_ALIASES.get(self.operator, self.operator)
        if self.statistic not in SUPPORTED_TARGETS or operator not in OPERATORS:
            raise ValueError("Unsupported statistic or comparison")
        if (isinstance(self.line, (bool, np.bool_)) or not isinstance(self.line, Real)
                or not isfinite(self.line) or self.line < 0):
            raise ValueError("A threshold must be a finite nonnegative number")
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "line", float(self.line))

    @property
    def stat(self):
        return self.statistic

    @property
    def threshold(self):
        return self.line

    def to_dict(self):
        return {"stat": self.statistic, "operator": self.operator, "threshold": self.line}

    def as_dict(self):
        return {"statistic": self.statistic, "operator": self.operator, "line": self.line}

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(value.get("stat", value.get("statistic")), value.get("operator"),
                       value.get("threshold", value.get("line")))
        return cls(*value)

    def masks(self, values):
        wins = OPERATORS[self.operator](values, self.line)
        pushes = (values == self.line) & (self.operator in {">", "<"})
        return wins, pushes


def _count_bounds(leg):
    if leg.operator == ">":
        return floor(leg.line) + 1, np.inf
    if leg.operator == ">=":
        return ceil(leg.line), np.inf
    if leg.operator == "<":
        return 0, ceil(leg.line) - 1
    return 0, floor(leg.line)


def _sum_bounds(fields, evidence):
    """Prove bounds from nonnegative disjoint sums and covers of count fields."""
    lower, upper = 0, np.inf
    for n in range(1, len(evidence) + 1):
        for group in combinations(evidence, n):
            names = [names for names, _, _ in group]
            joined = frozenset.union(*names)
            if joined <= fields and sum(map(len, names)) == len(joined):
                lower = max(lower, sum(bound for _, bound, _ in group))
            if fields <= joined:
                upper = min(upper, sum(bound for _, _, bound in group))
    return lower, upper


def _implied_bounds(fields, evidence):
    lower, upper = _sum_bounds(fields, evidence)
    if fields in ({"double_double"}, {"triple_double"}):
        upper = min(upper, 1)
    for larger, smaller, multiplier in _BOX_RELATIONS:
        if larger in fields:
            smaller_min, _ = _sum_bounds(frozenset((smaller,)), evidence)
            lower = max(lower, smaller_min * multiplier)
        if fields == {smaller}:
            _, larger_max = _sum_bounds(frozenset((larger,)), evidence)
            if isfinite(larger_max):
                upper = min(upper, floor(larger_max / multiplier))
    return lower, upper


def _identity_issues(legs, player_id=None, game_id=None):
    for key, expected in (("game_id", game_id), ("player_id", player_id)):
        values = {str(leg[key]) for leg in legs if isinstance(leg, Mapping) and leg.get(key) is not None}
        if len(values) > 1 or (expected is not None and values and values != {str(expected)}):
            return ("All legs must refer to the same game and player",)
    return ()


def combination_issues(legs):
    """Return deterministic issues without treating overlapping stat legs as independent."""
    legs = tuple(legs)
    if issues := _identity_issues(legs):
        return issues
    conditions = tuple(PropLeg.parse(leg) for leg in legs)
    if not 2 <= len(conditions) <= 4:
        return ("Choose between two and four legs",)
    evidence = []
    minute_lowers, minute_uppers = [], []
    for leg in conditions:
        if leg.stat == "minutes":
            direction = minute_lowers if leg.operator in {">", ">="} else minute_uppers
            direction.append((leg.line, leg.operator in {">", "<"}))
            continue
        names = frozenset(COMBINATIONS.get(leg.stat, (leg.stat,)))
        lower, upper = _count_bounds(leg)
        if leg.stat in _BINARIES:
            upper = min(upper, 1)
        evidence.append((names, lower, upper))

    contradictory = any(lower > upper for _, lower, upper in evidence)
    redundant = len(minute_lowers) > 1 or len(minute_uppers) > 1
    if minute_uppers and minute_lowers:
        lower, lower_strict = max(minute_lowers)
        upper, upper_strict = min(minute_uppers, key=lambda pair: (pair[0], not pair[1]))
        contradictory |= lower > upper or (lower == upper and (lower_strict or upper_strict))
    contradictory |= any(upper == 0 and strict for upper, strict in minute_uppers)
    redundant |= (0.0, False) in minute_lowers

    for index, (names, lower, upper) in enumerate(evidence):
        implied_lower, implied_upper = _implied_bounds(names, evidence[:index] + evidence[index + 1:])
        contradictory |= implied_lower > upper or implied_upper < lower
        redundant |= implied_lower >= lower and implied_upper <= upper
    if contradictory:
        return ("Contradictory statistical conditions",)
    if redundant:
        return ("Redundant statistical conditions",)
    return ()


def _wilson(probability, n):
    z = 1.959963984540054
    denominator = 1 + z**2 / n
    center = (probability + z**2 / (2 * n)) / denominator
    radius = z * sqrt(probability * (1 - probability) / n + z**2 / (4 * n**2)) / denominator
    return [min(probability, max(0.0, center - radius)), max(probability, min(1.0, center + radius))]


def _draw_distribution(forecast, method):
    if method == PHASE3_METHOD:
        return forecast
    weights = forecast.weights * (1 - OWN_HISTORY_MIX)
    weights[:forecast.own_games] += OWN_HISTORY_MIX / forecast.own_games
    return JointForecast(forecast.draws, weights, forecast.cutoff, forecast.player_id,
                         forecast.own_games, forecast.pooled_games)


def _weighted_rate(weights, mask):
    return float(np.clip(weights[mask].sum(), 0, 1))


def _settlement_masks(wins, pushes):
    any_loss = np.logical_or.reduce([~(win | push) for win, push in zip(wins, pushes)])
    all_wins = np.logical_and.reduce(wins)
    all_pushes = np.logical_and.reduce(pushes)
    return {"win": all_wins, "lose": any_loss, "reduced": ~any_loss & ~all_wins & ~all_pushes,
            "all_void": all_pushes}


def _minutes_interval(forecast, *, min_calibration=15, interval=.8):
    """Widen the empirical interval using earlier rolling minute forecast misses."""
    summary = forecast.summary("minutes", interval=interval)
    own = forecast.draws.iloc[:forecast.own_games]
    if len(own) < min_calibration + 10 or "day" not in own or "available_at" not in own:
        return summary | {"calibration_n": 0, "method": "empirical_donors", "validation_status": "reference"}
    days = own.day.to_numpy()
    available_at = pd.DatetimeIndex(own.available_at).asi8
    as_of = (pd.DatetimeIndex(own.day) + pd.Timedelta(hours=LEGACY_FINAL_HOUR)).tz_localize(EASTERN).asi8
    minutes = own.minutes.to_numpy(dtype=float)
    legacy = own.available_at.isna().to_numpy()
    scores = []
    tail = (1 - interval) / 2
    for index in range(max(10, len(own) - 35), len(own)):
        earlier = (days < days[index]) & (legacy | (available_at <= as_of[index]))
        prior = minutes[earlier]
        if len(prior) >= 10:
            anchor = prior[-10:].mean()
            scale = max(prior.std() * 1.5, 8.0)
            distance = ((prior - anchor) / scale) ** 2
            likelihood = np.exp(-.5 * np.minimum(distance, 16))
            weighted = likelihood * np.exp2(-np.arange(len(prior) - 1, -1, -1) / 35)
            weighted = weighted / weighted.sum() * (1 - OWN_HISTORY_MIX) + OWN_HISTORY_MIX / len(prior)
            order = prior.argsort(kind="stable")
            indices = np.searchsorted(np.cumsum(weighted[order]), [tail, 1 - tail])
            lower, upper = prior[order[indices]]
            scores.append(max(0.0, lower - minutes[index], minutes[index] - upper))
    if len(scores) < min_calibration:
        return summary | {"calibration_n": len(scores), "method": "empirical_donors",
                          "validation_status": "reference"}
    rank = min(len(scores), ceil((len(scores) + 1) * interval))
    expansion = sorted(scores)[rank - 1]
    return summary | {"lower": max(0.0, summary["lower"] - expansion), "upper": summary["upper"] + expansion,
                      "base_lower": summary["lower"], "base_upper": summary["upper"],
                      "calibration_n": len(scores), "interval_expansion": expansion,
                      "method": "prior_rolling_minutes_interval_expansion", "validation_status": "shadow"}


class JointAnalysis:
    """Analyze every combination against one reproducible, shared box-score sample."""

    def __init__(self, forecast, *, game_id=None, simulations=DEFAULT_SIMULATIONS, seed=42,
                 context=None, method=PHASE4_METHOD):
        if isinstance(simulations, bool) or not isinstance(simulations, Integral) or simulations not in SIMULATION_COUNTS:
            raise ValueError(f"Choose a simulation count from {SIMULATION_COUNTS}")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        if method not in MODEL_VERSIONS:
            raise ValueError("Unknown joint model")
        self.phase3 = forecast
        self.forecast = _draw_distribution(forecast, method)
        self.game_id, self.seed, self.simulations, self.method = game_id, int(seed), int(simulations), method
        self.context = dict(context or {})
        self.sample = self.forecast.simulate(self.simulations, self.seed)
        self._cache = {}

    def _masks(self, leg):
        if leg not in self._cache:
            if leg.stat not in self.sample:
                raise ValueError(f"Statistical target is unavailable: {leg.stat}")
            self._cache[leg] = tuple(leg.masks(frame[leg.stat].to_numpy(dtype=float))
                                     for frame in (self.forecast.draws, self.sample))
        return self._cache[leg]

    def threshold(self, statistic, line, operator=None):
        leg = PropLeg(statistic, ">" if operator is None else operator, line)
        summary = self.forecast.threshold(leg.stat, leg.line, None if operator is None else leg.operator)
        summary["push_applicable"] = leg.operator in {">", "<"} and (
            leg.stat == "minutes" or leg.line.is_integer())
        summary["push_probability"] = summary["push"] if summary["push_applicable"] else 0.0
        summary["conditional_on_participation"] = True
        return summary

    def projections(self):
        return self.forecast.summary()

    def minutes(self):
        fallback = self.phase3.summary("minutes")
        if self.method == PHASE3_METHOD:
            return fallback | {"calibration_n": 0, "method": "empirical_donors", "validation_status": "reference"}
        return _minutes_interval(self.forecast) | {"phase3_fallback": fallback}

    def correlations(self, stats=CORRELATION_STATS):
        return self.forecast.correlations(stats)

    def player_summary(self):
        history = self.forecast.draws.iloc[:self.forecast.own_games]
        recent = history.tail(10)
        return {"player_id": self.forecast.player_id, "game_id": self.game_id,
                "as_of": self.forecast.cutoff, "method": self.method,
                "model_version": MODEL_VERSIONS[self.method], "quality": self.forecast.quality,
                "context": self.context, "minutes": self.minutes(), "projections": self.projections(),
                "recent_averages": {stat: float(recent[stat].mean()) for stat in CORRELATION_STATS},
                "conditional_on_participation": True}

    def _point_estimates(self, conditions):
        weighted_masks, simulation_masks = zip(*(self._masks(leg) for leg in conditions))
        weighted_wins, weighted_pushes = zip(*weighted_masks)
        simulation_wins, simulation_pushes = zip(*simulation_masks)
        support = _settlement_masks(weighted_wins, weighted_pushes)
        simulated = _settlement_masks(simulation_wins, simulation_pushes)
        weights = self.forecast.weights
        phase3 = self.phase3.weights
        phase3_marginals = [_weighted_rate(phase3, mask) for mask in weighted_wins]
        return {
            "model_probability": _weighted_rate(weights, support["win"]),
            "probability": float(simulated["win"].mean()),
            "phase3_joint": _weighted_rate(phase3, support["win"]),
            "historical_joint": float(support["win"][:self.forecast.own_games].mean()),
            "independence": float(np.prod(phase3_marginals)),
            "leg_probabilities": [_weighted_rate(weights, mask) for mask in weighted_wins],
            "sample_leg_probabilities": [float(mask.mean()) for mask in simulation_wins],
            "settlement": {name: float(mask.mean()) for name, mask in simulated.items()},
            "settlement_any_push": float(np.logical_or.reduce(simulation_pushes).mean()),
            "phase3_reference": {
                "leg_details": [leg.to_dict() | {"probability": p, "push_probability": _weighted_rate(phase3, push)}
                                for leg, p, push in zip(conditions, phase3_marginals, weighted_pushes, strict=True)],
                "settlement": {name: _weighted_rate(phase3, mask) for name, mask in support.items()},
                "settlement_any_push": _weighted_rate(phase3, np.logical_or.reduce(weighted_pushes)),
                "effective_n": self.phase3.effective_sample_size,
            },
        }

    def evaluate(self, legs):
        legs = tuple(legs)
        if issues := _identity_issues(legs, self.forecast.player_id, self.game_id):
            raise ValueError(issues[0])
        conditions = tuple(sorted(PropLeg.parse(leg) for leg in legs))
        if issues := combination_issues(conditions):
            raise ValueError(issues[0])
        estimates = self._point_estimates(conditions)
        probability, model_probability = estimates["probability"], estimates["model_probability"]
        settlement = estimates["settlement"]
        marginal = estimates.pop("leg_probabilities")
        sample_marginal = estimates.pop("sample_leg_probabilities")
        effective_n = self.forecast.effective_sample_size
        overlaps = any(
            set(COMBINATIONS.get(leg.stat, (leg.stat,))) & set(COMBINATIONS.get(other.stat, (other.stat,)))
            for leg, other in combinations(conditions, 2) if leg.stat != other.stat
        )
        leg_details = []
        for leg, model_p, sample_p in zip(conditions, marginal, sample_marginal):
            _, (_, push) = self._masks(leg)
            leg_details.append(leg.to_dict() | {"probability": sample_p, "model_probability": model_p,
                                                "push_probability": float(push.mean())})
        return estimates | {
            "legs": [leg.to_dict() for leg in conditions], "leg_details": leg_details,
            "game_id": self.game_id, "player_id": self.forecast.player_id,
            "mc_interval": _wilson(probability, self.simulations),
            "donor_interval": _wilson(model_probability, effective_n),
            "donor_interval_calibrated": False,
            "push_probability": settlement["reduced"] + settlement["all_void"],
            "effective_n": effective_n, "own_games": self.forecast.own_games,
            "pooled_games": self.forecast.pooled_games, "simulations": self.simulations, "seed": self.seed,
            "method": self.method, "model_version": MODEL_VERSIONS[self.method],
            "model_parameters": {"own_history_mix": OWN_HISTORY_MIX if self.method == PHASE4_METHOD else 0.0},
            "status": "shadow" if self.method == PHASE4_METHOD else "reference",
            "data_cutoff": self.forecast.cutoff, "input_context": self.context,
            "overlapping_statistics": overlaps, "conditional_on_participation": True,
        }

    def generate(self, legs, *, leg_counts=(2, 3), max_combinations=12, max_candidates=16,
                 min_probability=.05, min_own_games=5, max_donor_interval_width=1.0):
        """Bound the candidate set and return the strongest supported representative per category."""
        if max_combinations < 0 or not 2 <= max_candidates <= 24 or min_own_games < 1:
            raise ValueError("Invalid combination limits")
        if not 0 <= min_probability <= 1 or not 0 <= max_donor_interval_width <= 1:
            raise ValueError("Invalid probability or interval quality limits")
        if self.forecast.own_games < min_own_games:
            return []
        legs = list(legs)
        if issues := _identity_issues(legs, self.forecast.player_id, self.game_id):
            raise ValueError(issues[0])
        eligible = []
        for size in _leg_counts(leg_counts):
            families = {}
            for conditions in _candidate_combinations(legs, size, max_candidates):
                result = self.evaluate(conditions)
                lower, upper = result["donor_interval"]
                if result["probability"] < min_probability or upper - lower > max_donor_interval_width:
                    continue
                family = tuple((leg.stat, leg.operator in {">", ">="}) for leg in conditions)
                prior = families.get(family)
                if prior is None or _rank(result) > _rank(prior):
                    families[family] = result
            eligible.append(sorted(families.values(), key=_rank, reverse=True))
        # Round-robin across requested leg counts keeps small result caps representative.
        return [result for group in zip_longest(*eligible) for result in group
                if result is not None][:max_combinations]


def _rank(result):
    return result["donor_interval"][0], result["probability"]


def _leg_counts(counts):
    counts = tuple(sorted(set(counts)))
    if not counts or any(count not in (2, 3, 4) for count in counts):
        raise ValueError("Combination lengths must contain only 2, 3 or 4")
    return counts


def _candidate_combinations(legs, size, max_candidates):
    unique = list(dict.fromkeys(PropLeg.parse(leg) for leg in legs))
    for group in combinations(sorted(unique[:max_candidates]), size):
        if not combination_issues(group):
            yield group


def generate_combinations(legs, *, leg_counts=(2, 3), max_candidates=16):
    """Enumerate mathematically eligible combinations from supported offered legs."""
    if not 2 <= max_candidates <= 24:
        raise ValueError("Choose between 2 and 24 candidate legs per player game")
    legs = list(legs)
    if issues := _identity_issues(legs):
        raise ValueError(issues[0])
    return [group for size in _leg_counts(leg_counts) for group in _candidate_combinations(legs, size, max_candidates)]
