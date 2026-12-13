"""Incremental point-in-time storage for derived NBA opportunity evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from src.phase1.storage import ParquetStore, atomic_bytes, job_lock, timestamp, utc_now
from src.phase42.advanced import TABLES
from src.phase42.rotation import LINEUP_STINTS, save_lineups
from src.phase44.rotations import PLAYER_ROTATIONS, ROTATION_CHECKS
from src.phase45.opportunities import RECIPE, coverage, read_opportunities


EXPOSURES = "advanced_on_court_exposures"
CHECKS = "advanced_on_court_checks"
INPUTS = (TABLES["events"], LINEUP_STINTS, PLAYER_ROTATIONS, ROTATION_CHECKS, "box_versions")


def lineage(view):
    return tuple((commit, table) for commit in view.commits for table in INPUTS if (commit / f"{table}.parquet").is_file())


def _keys(entries):
    return [f"{commit.name}/{table}" for commit, table in entries]


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _write(path, content):
    atomic_bytes(path, json.dumps(content, ensure_ascii=False, allow_nan=False, default=str).encode())


def _game_ids(entries):
    return set().union(*(pd.read_parquet(commit / f"{table}.parquet", columns=["game_id"]).game_id
                         for commit, table in entries))


def read_saved(view, *, cutoff=None):
    """Select one observed derived revision per game and preserve older cutoff results."""
    checks = view.read(CHECKS)
    exposures = view.read(EXPOSURES)
    if checks.empty:
        return exposures.iloc[:0], checks
    checks = checks.loc[checks.get("recipe", pd.Series("", index=checks.index)).eq(RECIPE)]
    if cutoff is not None:
        at = timestamp(cutoff)
        observed = pd.to_datetime(checks.derived_at, utc=True, format="mixed", errors="coerce").le(at)
        checks = checks.loc[observed]
    known = checks.sort_values("derived_at", kind="stable").drop_duplicates("game_id", keep="last")
    keys = known.loc[known.state.eq("available"), ["game_id", "batch_id"]]
    if exposures.empty:
        return exposures, known
    exposed = exposures.merge(keys, on=["game_id", "batch_id"], validate="m:1")
    if cutoff is not None:
        received = pd.to_datetime(exposed.available_at, utc=True, format="mixed", errors="coerce")
        exposed = exposed.loc[received.le(timestamp(cutoff))]
    return exposed, known


def refresh(root, environment, *, now=None):
    """Append changed games in one local commit and record the processed source revision set."""
    store = ParquetStore(root)
    at = timestamp(now or utc_now())
    folder = Path(root) / "phase45" / environment
    manifest_path = folder / "opportunity-index.json"
    manifest = _read_json(manifest_path)
    view = store.view()
    existing = lineage(view)
    prior = set(manifest.get("source_files", ())) if manifest.get("recipe") == RECIPE else set()
    pending = [(path, table) for path, table in existing if f"{path.name}/{table}" not in prior]
    if not pending:
        return _read_json(folder / "opportunity-status.json")

    # Reconcile lineups when raw events or their underlying boxes were revised.
    changed = _game_ids(pending) if prior else None
    lineup_updates = [(path, table) for path, table in pending if table in {TABLES["events"], "box_versions"}]
    if lineup_updates:
        save_lineups(store, game_ids=_game_ids(lineup_updates) if prior else None, now=lambda: at)
        view = store.view()
        existing = lineage(view)
        pending = [(path, table) for path, table in existing if f"{path.name}/{table}" not in prior]
        changed = _game_ids(pending) if prior else None
    opportunities, audit = read_opportunities(view, game_ids=changed)
    recorded = timestamp(utc_now()) if now is None else at
    batch_id = sha256(("|".join(_keys(existing)) + at.isoformat()).encode()).hexdigest()[:24]
    audit = audit.assign(batch_id=batch_id, derived_at=recorded.isoformat(), recipe=RECIPE)
    opportunities = opportunities.assign(batch_id=batch_id, derived_at=recorded.isoformat())
    with job_lock(root):
        if _read_json(manifest_path) != manifest:
            # A concurrent refresh already published another snapshot.
            return _read_json(folder / "opportunity-status.json")
        store.append({name: frame for name, frame in ((EXPOSURES, opportunities), (CHECKS, audit)) if not frame.empty})
        saved, checked = read_saved(store.view(), cutoff=recorded)
        status = coverage(saved, checked) | {
            "generated_at": recorded.isoformat(), "changed_event_games_checked": len(audit),
            "new_derived_player_games": len(opportunities), "external_requests": 0,
        }
        _write(folder / "opportunity-status.json", status)
        _write(manifest_path, {"source_files": _keys(existing), "recipe": RECIPE})
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--environment", choices=("production", "simulation"), default="production")
    args = parser.parse_args()
    print(json.dumps(refresh(args.root, args.environment), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
