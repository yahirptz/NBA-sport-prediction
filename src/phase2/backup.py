"""Verified local backups of immutable Parquet batches and transactional metadata."""
from contextlib import ExitStack, closing
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
from shutil import copy2, rmtree
import sqlite3
from tempfile import mkdtemp
from uuid import uuid4

from src.phase1.storage import atomic_bytes, job_lock, utc_now

TRANSIENT = {"pipeline.lock", "service.json", "stop-request.json"}
MANIFEST = "manifest.json"


def _digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix in {".sqlite3", ".sqlite", ".db"}:
        with closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as original:
            with closing(sqlite3.connect(target)) as destination:
                original.backup(destination)
    else:
        copy2(source, target)


def _include(path, relative):
    return (path.is_file() and not path.is_symlink() and path.name not in TRANSIENT
            and "service" not in relative.parts and not any(part.startswith(".pending-") for part in relative.parts)
            and not path.name.endswith(("-wal", "-shm", "-journal")))


def backup(root, destination, *, legacy_forecasts=None, model_metadata=None, now=utc_now):
    """Create a new archive directory without replacing a previous backup."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if not root.is_dir() or destination.is_relative_to(root):
        raise ValueError("Choose an existing data directory and a backup destination outside it")
    destination.mkdir(parents=True, exist_ok=True)
    label = f"nba-{now():%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    output = destination / label
    staged = Path(mkdtemp(prefix=".pending-", dir=destination))
    try:
        with job_lock(root), ExitStack() as locks:
            for model_store in (root / "phase3", root / "phase3-simulation"):
                if model_store.is_dir():
                    locks.enter_context(job_lock(model_store / "training-lock"))
                    locks.enter_context(job_lock(model_store))
            entries = {}
            sources = [(file, file.relative_to(root).as_posix()) for file in root.rglob("*")
                       if _include(file, file.relative_to(root))]
            for optional, name in ((legacy_forecasts, "reference/legacy-forecasts.sqlite3"),
                                   (model_metadata, "reference/academic-model-metadata.json")):
                if optional and Path(optional).is_file():
                    sources.append((Path(optional), name))
            for source, name in sources:
                target = staged / "data" / name
                _copy(source, target)
                entries[name] = {"sha256": _digest(target), "size": target.stat().st_size}
            if not entries:
                raise ValueError("No data files are available to back up")
            payload = {"version": 1, "created_at": now().isoformat(), "files": entries}
            atomic_bytes(staged / MANIFEST, json.dumps(payload, ensure_ascii=False, indent=2).encode())
            staged.rename(output)
    finally:
        if staged.exists():
            rmtree(staged)
    return output


def restore(archive, target):
    """Verify the entire archive and publish to a new destination atomically."""
    archive, target = Path(archive).resolve(), Path(target).resolve()
    if target.exists() or target.is_relative_to(archive):
        raise FileExistsError("Restore requires a new directory outside the backup")
    manifest = json.loads((archive / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("version") != 1 or not manifest.get("files"):
        raise ValueError("Unsupported or empty backup manifest")
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(mkdtemp(prefix=".restore-", dir=target.parent))
    try:
        data = archive / "data"
        for name, expected in manifest["files"].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
                raise ValueError("Invalid backup path")
            source = data / name
            if (not source.is_file() or not source.resolve().is_relative_to(data)
                    or source.stat().st_size != expected["size"] or _digest(source) != expected["sha256"]):
                raise ValueError(f"Backup verification failed for {name}")
            destination = staged / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, destination)
        if target.exists():
            raise FileExistsError("The restore target already exists")
        staged.rename(target)
    finally:
        if staged.exists():
            rmtree(staged)
    return target
