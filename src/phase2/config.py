"""Configuration for the coordinated prediction service."""
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import tomllib

from src.phase1.config import Settings
from src.phase1.storage import atomic_bytes, utc_now

PREGAME = ("initial", "two_hours", "one_hour", "lineups", "last_external", "final")
DEFAULT_WINDOWS = dict(zip(PREGAME, (180, 120, 60, 30, 10, 5), strict=True))
API_MODES = ("economy", "balanced", "detailed")
API_MODE_FILE = "api-mode.json"
MODE_PROFILES = {
    "economy": dict(windows={"initial": 180, "last_external": 15, "final": 5}, final_check_minutes=180,
                    final_retry_minutes=30, final_max_attempts=3, reconcile_every_days=7, market_windows=()),
    "balanced": dict(windows={"initial": 180, "one_hour": 60, "last_external": 15, "final": 5},
                     final_check_minutes=180, final_retry_minutes=30, final_max_attempts=4,
                     reconcile_every_days=3, market_windows=("last_external",)),
    "detailed": dict(windows=DEFAULT_WINDOWS, final_check_minutes=150, final_retry_minutes=20, final_max_attempts=8,
                     reconcile_every_days=1, market_windows=("initial", "one_hour", "lineups", "last_external")),
}


@dataclass(frozen=True)
class ServiceSettings:
    phase1: Settings
    windows: dict = field(default_factory=lambda: dict(MODE_PROFILES["economy"]["windows"]))
    final_grace_seconds: int = 60
    final_check_minutes: int = 180
    final_retry_minutes: int = 30
    final_max_attempts: int = 3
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
    intelligence_config: Path = Path("phase42.toml")
    environment: str = "production"
    providers: dict = field(default_factory=dict)
    cache_ttl: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)
    api_mode: str = "economy"
    reconcile_every_days: int = 7
    market_windows: tuple = ()
    mode_profiles: dict = field(default_factory=lambda: MODE_PROFILES, repr=False)

    def __post_init__(self):
        if self.api_mode not in API_MODES:
            raise ValueError("API usage mode must be economy, balanced, or detailed")
        if (not {"initial", "last_external", "final"}.issubset(self.windows) or not set(self.windows).issubset(PREGAME)):
            raise ValueError("Configure initial, last_external, and final, with optional intermediate pregame windows")
        if self.api_mode == "economy" and len(self.windows) != 3:
            raise ValueError("Economy mode uses two pregame refreshes and one local final window")
        timings = tuple(self.windows[name] for name in PREGAME if name in self.windows)
        if any(type(part) is not int or part <= 0 for part in timings) or timings != tuple(sorted(set(timings), reverse=True)):
            raise ValueError("Pregame windows must be distinct positive minutes in descending order")
        if type(self.reconcile_every_days) is not int or not 1 <= self.reconcile_every_days <= 30:
            raise ValueError("Set a reconciliation interval from 1 to 30 days")
        if (isinstance(self.market_windows, str) or set(self.market_windows) - (set(self.windows) - {"final"})
                or self.api_mode == "economy" and self.market_windows):
            raise ValueError("Market windows must be enabled pregame refreshes outside Economy mode")
        if (not 0 < self.final_grace_seconds < timings[-1] * 60 or
                min(self.final_check_minutes, self.final_retry_minutes, self.final_max_attempts, self.poll_seconds,
                    self.morning_retry_minutes, self.morning_max_attempts, self.recovery_days, self.schedule_future_hours,
                    self.injury_lookback_hours, self.injury_max_reports) < 1 or self.network_guard_seconds < 0):
            raise ValueError("Invalid game-aware scheduling configuration")
        if self.environment not in {"production", "simulation"}:
            raise ValueError("Unknown run environment")

    def with_mode(self, mode):
        if mode not in API_MODES:
            raise ValueError("API usage mode must be economy, balanced, or detailed")
        return replace(self, api_mode=mode, **self.mode_profiles[mode])

    @classmethod
    def load(cls, path="phase1.toml", root=None):
        with Path(path).open("rb") as handle:
            data = tomllib.load(handle)
        values = dict(data.get("service", {}))
        default_mode = values.pop("api_mode", "economy")
        if default_mode not in API_MODES:
            raise ValueError("API usage mode must be economy, balanced, or detailed")
        profiles = values.pop("modes", {})
        if profiles.keys() - set(API_MODES):
            raise ValueError("Unknown API usage profile")
        legacy = {name: values.pop(name) for name in ("final_check_minutes", "final_retry_minutes", "final_max_attempts")
                  if name in values}
        if windows := values.pop("pregame", None):
            legacy["windows"] = windows
        resolved = {}
        for mode, defaults in MODE_PROFILES.items():
            options = dict(profiles.get(mode, {}))
            if "pregame" in options:
                options["windows"] = options.pop("pregame")
            if options.keys() - defaults.keys():
                raise ValueError(f"Unknown setting in the {mode} API profile")
            profile = defaults | (legacy if mode == "detailed" else {}) | options
            if "market_windows" not in options:
                profile["market_windows"] = tuple(name for name in profile["market_windows"] if name in profile["windows"])
            resolved[mode] = profile
        for key in ("backup_directory", "model_directory", "learning_config", "prop_config", "intelligence_config"):
            if key in values:
                values[key] = Path(values[key])
        settings = cls(Settings.load(path, root), api_mode=default_mode, mode_profiles=resolved,
                       providers=data.get("providers", {}), cache_ttl=data.get("cache_ttl", {}),
                       targets=data.get("prediction_targets", {}), **values, **resolved[default_mode])
        for mode in API_MODES:
            if mode != default_mode:
                settings.with_mode(mode)
        return settings


def current_api_mode(settings):
    """Read the local dashboard override, with TOML as the startup default."""
    try:
        record = json.loads((settings.phase1.root / API_MODE_FILE).read_text(encoding="utf-8"))
        mode = record.get("mode") if isinstance(record, dict) else None
    except (OSError, ValueError):
        mode = None
    return mode if mode in API_MODES else settings.api_mode


def save_api_mode(settings, mode):
    """Persist only the scheduling preference. Provider access stays separately configured."""
    settings.with_mode(mode)
    record = {"mode": mode, "updated_at": utc_now().isoformat()}
    atomic_bytes(settings.phase1.root / API_MODE_FILE, json.dumps(record).encode())
    return record
