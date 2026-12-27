"""Read portable scheduler and data settings from TOML."""
from dataclasses import dataclass
from pathlib import Path
import tomllib
from zoneinfo import ZoneInfo

JOBS = ("schedule", "completed", "rosters", "injuries", "lineups", "features", "quality", "reconcile")


@dataclass(frozen=True)
class Settings:
    root: Path
    timezone: ZoneInfo
    morning_hour: int
    historical_start: int
    max_games_per_run: int
    correction_days: int
    correction_hours: int
    feature_horizon_hours: int
    injury_lookback_hours: int
    injury_max_reports: int
    intervals: dict
    http: dict
    thresholds: dict
    pregame_bulletin: Path | None = None

    @classmethod
    def load(cls, path="phase1.toml", root=None):
        with Path(path).open("rb") as handle:
            data = tomllib.load(handle)
        values = data["pipeline"]
        bulletin = values.get("pregame_bulletin")
        settings = cls(
            **(values | {"root": Path(root if root is not None else values["root"]),
                         "timezone": ZoneInfo(values["timezone"]),
                         "pregame_bulletin": Path(path).parent / bulletin if bulletin else None}),
            intervals=data["intervals"], http=data["http"], thresholds=data["thresholds"],
        )
        if set(settings.intervals) != set(JOBS) or any(
                type(value) is not int or value < 0 for value in settings.intervals.values()):
            raise ValueError("Every job needs a nonnegative interval in minutes")
        if (not 0 <= settings.morning_hour <= 23 or not 2000 <= settings.historical_start
                or min(settings.max_games_per_run, settings.feature_horizon_hours,
                       settings.injury_lookback_hours, settings.injury_max_reports) < 1
                or settings.correction_hours < 1 or settings.correction_days < 0
                or settings.http["timeout"] <= 0 or settings.http["interval"] < 0
                or settings.http["retries"] < 0):
            raise ValueError("Invalid Phase 1 pipeline or HTTP settings")
        return settings


def season_for(day):
    year = day.year - (day.month < 7)
    return f"{year}-{(year + 1) % 100:02d}"
