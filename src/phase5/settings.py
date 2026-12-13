"""Settings for explicitly requested, local NBA research."""

from dataclasses import dataclass
from pathlib import Path
import re
import tomllib


MODES = {
    "quick": "Quick Analysis",
    "deep": "Deep Research",
    "maximum": "Maximum Research",
}
DEFAULT_RESPONSE_TOKENS = {"quick": 440, "deep": 800, "maximum": 730}


@dataclass(frozen=True)
class ResearchSettings:
    endpoint: str = "http://127.0.0.1:11434"
    preferred_model: str = "qwen2.5:3b"
    inference_timeout_seconds: int = 45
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


def research_request(mode, model, game_id=None, *, refresh=True, register=True):
    if mode not in MODES:
        raise ValueError("Choose Quick, Deep, or Maximum Research")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}", model):
        raise ValueError("Choose an installed Ollama model")
    if game_id is not None and not re.fullmatch(r"[0-9]{10}", str(game_id)):
        raise ValueError("Choose a scheduled NBA game identifier")
    return {"mode": mode, "model": model, "game_id": game_id, "refresh": bool(refresh), "register": bool(register)}
