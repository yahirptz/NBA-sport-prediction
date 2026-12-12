"""Configuration for the local basketball intelligence service."""
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
import tomllib

from src.phase4.market_pricing import american_to_decimal

PLAYER_LINES = {
    "pts": (14.5, 19.5, 24.5), "reb": (3.5, 5.5, 7.5), "oreb": (.5, 1.5), "dreb": (2.5, 4.5),
    "ast": (2.5, 4.5, 6.5), "fg3m": (1.5, 2.5), "fg3a": (3.5, 5.5), "ftm": (.5, 1.5, 2.5, 3.5, 4.5, 5.5),
    "fta": (1.5, 3.5, 5.5), "fgm": (4.5, 6.5), "fga": (8.5, 12.5), "stl": (.5, 1.5), "blk": (.5,),
    "tov": (1.5, 2.5), "minutes": (19.5, 29.5), "pts_reb_ast": (24.5, 34.5), "pts_reb": (24.5,),
    "pts_ast": (24.5,), "reb_ast": (8.5,), "stl_blk": (1.5,), "double_double": (.5,), "triple_double": (.5,),
}


@dataclass(frozen=True)
class IntelligenceSettings:
    enabled: bool = True
    samples: int = 5000
    seed: int = 2026
    max_slate_games: int = 15
    max_candidates: int = 24
    max_evaluations: int = 180
    max_saved_combinations: int = 12
    min_player_games: int = 12
    min_joint_probability: float = .12
    max_joint_probability: float = .80
    combination_lengths: tuple = (2, 3)
    target_american_min: int = 100
    target_american_max: int = 200
    quote_max_age_minutes: int = 20
    auto_collect_advanced: bool = False
    collect_team_markets: bool = False
    advanced_games_per_cycle: int = 2
    player_lines: dict = field(default_factory=lambda: dict(PLAYER_LINES))

    def __post_init__(self):
        if self.samples not in (5000, 10000, 25000, 50000):
            raise ValueError("Choose 5,000, 10,000, 25,000, or 50,000 shared game draws")
        sizes = (self.max_slate_games, self.max_candidates, self.max_evaluations, self.max_saved_combinations,
                 self.min_player_games, self.advanced_games_per_cycle, self.quote_max_age_minutes)
        if any(type(size) is not int or size < 1 for size in sizes) or type(self.seed) is not int or self.seed < 0:
            raise ValueError("Invalid intelligence budget or seed")
        if not 0 < self.min_joint_probability < self.max_joint_probability < 1:
            raise ValueError("Joint candidate probability limits must be ordered within (0, 1)")
        lengths = tuple(self.combination_lengths)
        if not lengths or any(type(length) is not int or not 2 <= length <= 5 for length in lengths):
            raise ValueError("Automatic research supports two through five conditions")
        object.__setattr__(self, "combination_lengths", tuple(dict.fromkeys(lengths)))
        if american_to_decimal(self.target_american_min) > american_to_decimal(self.target_american_max):
            raise ValueError("The target odds range must be ordered")
        if set(self.player_lines) - set(PLAYER_LINES) or any(
            not levels or any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in levels)
            for levels in self.player_lines.values()
        ):
            raise ValueError("Use supported player statistics and finite, nonnegative lines")

    @classmethod
    def load(cls, file="phase42.toml"):
        path = Path(file)
        if not path.is_file() and path == Path("phase42.toml"):
            return cls()
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls(**data.get("intelligence", {}), player_lines=dict(PLAYER_LINES) | data.get("player_lines", {}))
