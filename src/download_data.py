"""Acquire the five original season files and record their provenance."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

SEASONS = [f"{year}-{str(year+1)[-2:]}" for year in range(2021, 2026)]
SOURCE = "https://huggingface.co/datasets/cbratkovics/nba-game-logs"
REVISION = "6f4c8e886baf87b0f913bd8fa901e0c31d9188be"
RAW = Path("data/raw")


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = RAW / "manifest.json"
    entries = json.loads(manifest.read_text()) if manifest.exists() else {}
    pending = [(season, RAW / f"game_logs_{season}.parquet") for season in SEASONS]
    pending = [(season, path) for season, path in pending if not path.exists()
               or entries.get(season, {}).get("sha256") != sha256(path.read_bytes()).hexdigest()]
    if not pending:
        return

    from src.phase1.storage import atomic_bytes, job_lock
    from src.phase2.runtime import collector_for

    collector = collector_for(http_options={"timeout": 90})
    try:
        with job_lock(collector.root.parent):
            for season, path in pending:
                url = f"{SOURCE}/resolve/{REVISION}/game_logs/{path.name}"
                response = collector.get(url)
                if response.content[:4] != b"PAR1" or response.content[-4:] != b"PAR1":
                    raise ValueError(f"Invalid parquet download for {season}")
                atomic_bytes(path, response.content)
                fetched = getattr(response, "collected_at", None) or datetime.now().astimezone().isoformat()
                entries[season] = dict(url=url, revision=REVISION, downloaded_at=fetched,
                                       sha256=sha256(response.content).hexdigest())
                atomic_bytes(manifest, json.dumps(entries, indent=2).encode("utf-8"))
                print(f"Downloaded {season} ({path.stat().st_size:,} bytes)", flush=True)
    finally:
        collector.close()



if __name__ == "__main__":
    download()
