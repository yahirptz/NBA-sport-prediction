"""Settings for explicitly requested, local NBA research."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re
import tomllib


MODES = {
    "quick": "Quick Analysis",
    "deep": "Deep Research",
    "maximum": "Maximum Research",
}
DEFAULT_RESPONSE_TOKENS = {"quick": 440, "deep": 620, "maximum": 730}


@dataclass(frozen=True)
class ResearchSettings:
    endpoint: str = "http://127.0.0.1:11434"
    preferred_model: str = "qwen3:8b"
    inference_timeout_seconds: int = 75
    keep_alive: str = "4m"
    refresh_wait_seconds: int = 20
    allow_essential_refresh: bool = True
    quick_response_tokens: int = DEFAULT_RESPONSE_TOKENS["quick"]
    deep_response_tokens: int = DEFAULT_RESPONSE_TOKENS["deep"]
    maximum_response_tokens: int = DEFAULT_RESPONSE_TOKENS["maximum"]

    def __post_init__(self):
        if type(self.inference_timeout_seconds) is not int or not 5 <= self.inference_timeout_seconds <= 180:
            raise ValueError("Local inference timeout must be from 5 to 180 seconds")
        if type(self.refresh_wait_seconds) is not int or not 0 <= self.refresh_wait_seconds <= 45:
            raise ValueError("Refresh wait must be from 0 to 45 seconds")
        if not isinstance(self.keep_alive, str) or not re.fullmatch(r"(?:0|[1-9]\d?[sm])", self.keep_alive):
            raise ValueError("Keep alive must be 0 or a bounded number of seconds or minutes")
        for mode in MODES:
            tokens = self.response_token_limit(mode)
            if type(tokens) is not int or not 128 <= tokens <= 2048:
                raise ValueError(f"{mode.capitalize()} output limit must be from 128 to 2048 tokens")

    def response_token_limit(self, mode):
        return getattr(self, f"{mode}_response_tokens")

    @classmethod
    def load(cls, path="phase5.toml"):
        config = Path(path)
        if not config.is_file():
            return cls()
        with config.open("rb") as file:
            return cls(**tomllib.load(file).get("research", {}))


def research_request(mode, model, game_id=None, *, game_ids=(), leg_count=None, research_scope="both",
                     categories=(), excluded_categories=(), probability_range=(0.0, 1.0),
                     include_experimental=True, refresh=True, register=True, compare=False, daily_research=False):
    from src.phase42.slate import MARKETS, PLAYER_STATS

    if mode not in MODES:
        raise ValueError("Choose Quick, Deep, or Maximum Research")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}", model):
        raise ValueError("Choose an installed Ollama model")
    if isinstance(game_ids, str):
        raise ValueError("Choose NBA games from the upcoming slate")
    ids = tuple(dict.fromkeys(str(value) for value in (game_ids or ())))
    if game_id is not None and ids and ids != (str(game_id),):
        raise ValueError("Choose a single game or a set of selected games")
    ids = ids or ((str(game_id),) if game_id is not None else ())
    if len(ids) > 15 or any(not re.fullmatch(r"[0-9]{10}", value) for value in ids):
        raise ValueError("Choose a scheduled NBA game identifier")
    if leg_count not in (None, 2, 3, 4, 5) or (leg_count is not None and type(leg_count) is not int):
        raise ValueError("Choose two to five conditions or automatic")
    if research_scope not in {"both", "player", "team"}:
        raise ValueError("Choose player statistics, team statistics, or both")
    supported = PLAYER_STATS | set(MARKETS[1:])
    if any(isinstance(values, str) or set(values or ()) - supported for values in (categories, excluded_categories)):
        raise ValueError("Choose supported statistical categories")
    if (not isinstance(probability_range, (tuple, list)) or len(probability_range) != 2
            or any(type(value) not in {float, int} or not isfinite(value) for value in probability_range)
            or not 0 <= probability_range[0] < probability_range[1] <= 1):
        raise ValueError("Choose an ordered probability range from zero to one")
    return {"mode": mode, "model": model, "game_id": str(game_id) if game_id is not None else None,
            "game_ids": ids, "leg_count": leg_count, "research_scope": research_scope,
            "categories": tuple(dict.fromkeys(categories or ())),
            "excluded_categories": tuple(dict.fromkeys(excluded_categories or ())),
            "probability_range": tuple(probability_range),
            "include_experimental": bool(include_experimental), "refresh": bool(refresh), "register": bool(register),
            "compare": bool(compare), **({"daily_research": True} if daily_research else {})}
