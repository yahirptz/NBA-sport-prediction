"""Configuration for the coordinated prediction service."""
from dataclasses import dataclass, field
from pathlib import Path
import tomllib

from src.phase1.config import Settings

PREGAME = ("initial", "two_hours", "one_hour", "lineups", "last_external", "final")
DEFAULT_WINDOWS = dict(zip(PREGAME, (180, 120, 60, 30, 10, 5), strict=True))


@dataclass(frozen=True)
class ServiceSettings:
    phase1: Settings
    windows: dict = field(default_factory=lambda: dict(DEFAULT_WINDOWS))
    final_grace_seconds: int = 60
    final_check_minutes: int = 150
    final_retry_minutes: int = 20
    final_max_attempts: int = 8
    morning_retry_minutes: int = 60
    morning_max_attempts: int = 3
    poll_seconds: int = 10
    network_guard_seconds: int = 45
    recovery_days: int = 7
    injury_lookback_hours: int = 3
    injury_max_reports: int = 4
    schedule_future_hours: int = 48
    backup_directory: Path = Path("backups")
    model_directory: Path = Path("models")
    learning_config: Path = Path("phase3.toml")
    prop_config: Path = Path("phase4.toml")
    environment: str = "production"
    providers: dict = field(default_factory=dict)
    cache_ttl: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path="phase1.toml", root=None):
        with Path(path).open("rb") as handle:
            data = tomllib.load(handle)
        values = dict(data.get("service", {}))
        windows = values.pop("pregame", DEFAULT_WINDOWS)
        for key in ("backup_directory", "model_directory", "learning_config", "prop_config"):
            if key in values:
                values[key] = Path(values[key])
        settings = cls(Settings.load(path, root), windows=windows, providers=data.get("providers", {}),
                       cache_ttl=data.get("cache_ttl", {}), targets=data.get("prediction_targets", {}), **values)
        if set(settings.windows) != set(PREGAME):
            raise ValueError("Configure all six pregame windows")
        timings = tuple(settings.windows[name] for name in PREGAME)
        if any(type(part) is not int or part <= 0 for part in timings) or timings != tuple(sorted(set(timings), reverse=True)):
            raise ValueError("Pregame windows must be distinct positive minutes in descending order")
        if (not 0 < settings.final_grace_seconds < timings[-1] * 60 or
                min(settings.final_check_minutes, settings.final_retry_minutes, settings.final_max_attempts,
                    settings.poll_seconds, settings.morning_retry_minutes, settings.morning_max_attempts,
                    settings.recovery_days, settings.schedule_future_hours,
                    settings.injury_lookback_hours, settings.injury_max_reports) < 1 or settings.network_guard_seconds < 0):
            raise ValueError("Invalid game-aware scheduling configuration")
        if settings.environment not in {"production", "simulation"}:
            raise ValueError("Unknown run environment")
        return settings
