"""Local training and model safety parameters."""
from dataclasses import dataclass, field
from pathlib import Path
import tomllib

DEFAULT_CONFIG = Path("phase3.toml")


@dataclass(frozen=True)
class LearningSettings:
    enabled: bool = True
    nightly_hour: int = 3
    weekly_day: int = 0
    monthly_day: int = 1
    minimum_new_games: int = 1
    minimum_new_appearances: int = 20
    min_minutes_to_pregame: int = 20
    threads: int = 2
    nightly_seconds: int = 240
    weekly_seconds: int = 900
    monthly_seconds: int = 1500
    nightly_algorithms: tuple = ("hist_gradient",)
    weekly_algorithms: tuple = ("hist_gradient", "extra_trees")
    nightly_targets: tuple = ("regression:minutes", "classification:pts:20")
    weekly_targets: tuple = ("regression:minutes", "regression:pts", "regression:reb", "regression:ast")
    recent_selection_days: int = 24
    calibration_dates: int = 7
    nightly_overrides: dict = field(default_factory=dict)
    shadow_slots: int = 6
    experimental_simulations: int = 10_000
    promotion: dict = field(default_factory=dict)
    drift: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path=DEFAULT_CONFIG):
        with Path(path).open("rb") as handle:
            data = tomllib.load(handle)
        settings = cls(**data.get("learning", {}), promotion=data.get("promotion", {}), drift=data.get("drift", {}))
        if (not 0 <= settings.nightly_hour <= 23 or not 0 <= settings.weekly_day <= 6
                or not 1 <= settings.monthly_day <= 28 or not 1 <= settings.threads <= 8
                or min(settings.minimum_new_games, settings.minimum_new_appearances, settings.nightly_seconds,
                       settings.weekly_seconds, settings.monthly_seconds, settings.experimental_simulations,
                       settings.recent_selection_days, settings.calibration_dates) < 1
                or min(settings.shadow_slots, settings.min_minutes_to_pregame) < 0):
            raise ValueError("Invalid Phase 3 scheduling or resource limits")
        if not settings.nightly_targets or not settings.weekly_targets or not settings.nightly_algorithms:
            raise ValueError("Configure at least one candidate for each training cadence")
        return settings

    def seconds(self, cadence):
        return getattr(self, f"{cadence}_seconds")
