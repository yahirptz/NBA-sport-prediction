"""Acquire the five original season files and record their provenance."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import requests

SEASONS = [f"{year}-{str(year+1)[-2:]}" for year in range(2021, 2026)]
SOURCE = "https://huggingface.co/datasets/cbratkovics/nba-game-logs"
REVISION = "6f4c8e886baf87b0f913bd8fa901e0c31d9188be"
RAW = Path("data/raw")


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = RAW / "manifest.json"
    entries = json.loads(manifest.read_text()) if manifest.exists() else {}
    for season in SEASONS:
        path = RAW / f"game_logs_{season}.parquet"
        url = f"{SOURCE}/resolve/{REVISION}/game_logs/{path.name}"
        if path.exists() and entries.get(season, {}).get("sha256") == sha256(path.read_bytes()).hexdigest():
            continue
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        if response.content[:4] != b"PAR1" or response.content[-4:] != b"PAR1":
            raise ValueError(f"Invalid parquet download for {season}")
        temporary = path.with_suffix(".part")
        temporary.write_bytes(response.content)
        temporary.replace(path)
        entries[season] = dict(url=url, revision=REVISION, downloaded_at=datetime.now().astimezone().isoformat(),
                               sha256=sha256(response.content).hexdigest())
        manifest.write_text(json.dumps(entries, indent=2))
        print(f"Downloaded {season} ({path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    download()
