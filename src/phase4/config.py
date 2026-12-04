"""Configuration for prop analysis, paper selection, and promotion gates."""
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
import tomllib

from src.phase4.joint import DEFAULT_SIMULATIONS, SIMULATION_COUNTS, PropLeg

POLICY_VERSION = "phase4-paper-1"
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
class PropSettings:
    enabled: bool = True
    simulations: int = DEFAULT_SIMULATIONS
    seed: int = 2026
    selection: SelectionPolicy = field(default_factory=SelectionPolicy)
    promotion: PromotionPolicy = field(default_factory=PromotionPolicy)
    market: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=lambda: dict(DEFAULT_LEGS))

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
                   thresholds=dict(DEFAULT_LEGS) | data.get("thresholds", {}))
