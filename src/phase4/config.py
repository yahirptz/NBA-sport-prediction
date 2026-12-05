"""Configuration for prop analysis, paper selection, and promotion gates."""
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
import tomllib

from src.phase4.joint import DEFAULT_SIMULATIONS, SIMULATION_COUNTS, PropLeg

POLICY_VERSION = "phase4-paper-1"
RECOMMENDATION_POLICY_VERSION = "phase4.1-recommendation-1"
DEFAULT_LEGS = {
    "pts": (10.5, 19.5, 24.5), "reb": (3.5, 5.5, 8.5), "ast": (2.5, 4.5, 6.5),
    "fg3m": (0.5, 1.5, 2.5), "stl": (0.5, 1.5), "blk": (0.5, 1.5),
    "tov": (1.5, 2.5), "minutes": (19.5, 29.5), "pts_reb": (24.5, 34.5),
    "pts_ast": (24.5, 34.5), "reb_ast": (8.5, 12.5), "pts_reb_ast": (29.5, 39.5),
    "stl_blk": (1.5, 2.5), "double_double": (0.5,), "triple_double": (0.5,),
}


@dataclass(frozen=True)
class SelectionPolicy:
    leg_counts: tuple = (2, 3, 4)
    max_candidates: int = 12
    max_combinations: int = 6
    max_paper_per_game: int = 5
    max_paper_per_player: int = 1
    max_shadow_per_player: int = 3
    min_history: int = 15
    min_effective_n: float = 12
    min_probability: float = .12
    max_interval_width: float = .48
    min_market_ev: float = .03
    require_actual_quote: bool = False

    def __post_init__(self):
        if (not self.leg_counts or len(set(self.leg_counts)) != len(self.leg_counts)
                or any(type(size) is not int or size not in (2, 3, 4) for size in self.leg_counts)):
            raise ValueError("Configure a unique subset of the 2, 3 and 4 leg lengths")
        limits = (self.max_combinations, self.max_paper_per_game, self.max_paper_per_player,
                  self.max_shadow_per_player, self.min_history)
        if any(type(value) is not int or value < 1 for value in limits) or not 4 <= self.max_candidates <= 16:
            raise ValueError("Invalid prop candidate or selection limits")
        if (self.min_history < 5 or self.min_effective_n < 1
                or not all(isfinite(value) and 0 <= value <= 1 for value in
                           (self.min_probability, self.max_interval_width, self.min_market_ev))):
            raise ValueError("Invalid prop evidence or uncertainty limits")


@dataclass(frozen=True)
class PromotionPolicy:
    min_historical_per_length: int = 300
    min_prospective_per_length: int = 300
    min_game_days: int = 25
    min_brier_improvement: float = .001
    max_calibration_regression: float = .01
    auto_promote: bool = True

    def __post_init__(self):
        if (any(type(value) is not int or value < 2 for value in
                (self.min_historical_per_length, self.min_prospective_per_length, self.min_game_days))
                or not all(isfinite(value) and 0 <= value < 1 for value in
                           (self.min_brier_improvement, self.max_calibration_regression))):
            raise ValueError("Invalid joint model validation policy")


@dataclass(frozen=True)
class RecommendationPolicy:
    enabled: bool = True
    min_history: int = 15
    recent_games: int = 10
    min_recent_games: int = 5
    min_recent_hit_rate: float = .50
    min_probability: float = .62
    max_support_width: float = .48
    max_calibration_error: float = .12
    max_recent_minutes_cv: float = .55
    empirical_research: bool = True
    include_shadows: bool = True
    require_availability_evidence: bool = False
    max_candidates_per_player: int = 5
    max_per_game: int = 100
    calibration_days: int = 30
    min_calibration_sample: int = 100
    probability_weight: float = .25
    recent_weight: float = .20
    evidence_weight: float = .20
    quality_weight: float = .20
    support_weight: float = .15

    def __post_init__(self):
        counts = (self.min_history, self.min_recent_games, self.recent_games, self.max_candidates_per_player,
                  self.max_per_game, self.calibration_days, self.min_calibration_sample)
        if (any(type(value) is not int or value < 1 for value in counts)
                or not 3 <= self.min_recent_games <= self.recent_games <= 20
                or not 5 <= self.min_history <= 75 or self.min_calibration_sample < 2):
            raise ValueError("Invalid recommendation sample or display limits")
        proportions = (self.min_recent_hit_rate, self.min_probability, self.max_support_width,
                       self.max_calibration_error, self.max_recent_minutes_cv)
        if not all(type(value) in (int, float) and isfinite(value) and 0 <= value <= 1 for value in proportions):
            raise ValueError("Recommendation gates must be fractions from zero through one")
        if (not all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in self.weights)
                or not sum(self.weights) > 0):
            raise ValueError("Recommendation score weights must be nonnegative and have positive total")

    @property
    def weights(self):
        return (self.probability_weight, self.recent_weight, self.evidence_weight, self.quality_weight,
                self.support_weight)


@dataclass(frozen=True)
class PropSettings:
    enabled: bool = True
    simulations: int = DEFAULT_SIMULATIONS
    seed: int = 2026
    selection: SelectionPolicy = field(default_factory=SelectionPolicy)
    promotion: PromotionPolicy = field(default_factory=PromotionPolicy)
    market: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=lambda: dict(DEFAULT_LEGS))
    recommendations: RecommendationPolicy = field(default_factory=RecommendationPolicy)

    def __post_init__(self):
        if type(self.simulations) is not int or self.simulations not in SIMULATION_COUNTS:
            raise ValueError(f"Configure simulations from {SIMULATION_COUNTS}")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("The simulation seed must be a nonnegative integer")
        if not self.thresholds or any(not levels for levels in self.thresholds.values()):
            raise ValueError("Configure at least one threshold per statistic")
        if (type(self.max_quote_age) not in (float, int) or not isfinite(self.max_quote_age)
                or self.max_quote_age <= 0):
            raise ValueError("Market maximum quote age must be a positive number")
        for stat, levels in self.thresholds.items():
            for level in levels:
                PropLeg(stat, ">", level)

    @property
    def max_quote_age(self):
        return self.market.get("max_age_minutes", 20)

    @classmethod
    def load(cls, path="phase4.toml"):
        path = Path(path)
        if not path.is_file() and path == Path("phase4.toml"):
            return cls()
        with path.open("rb") as handle:
            data = tomllib.load(handle)
        return cls(**data.get("analysis", {}), selection=SelectionPolicy(**data.get("selection", {})),
                   promotion=PromotionPolicy(**data.get("promotion", {})), market=data.get("market", {}),
                   thresholds=dict(DEFAULT_LEGS) | data.get("thresholds", {}),
                   recommendations=RecommendationPolicy(**data.get("recommendations", {})))
