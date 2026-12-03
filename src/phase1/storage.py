"""Local append-only Parquet commits with a consistent read view."""
from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import os
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp, NamedTemporaryFile
from time import time_ns
from typing import Mapping, Protocol
from uuid import uuid4

import pandas as pd

DEFAULT_ROOT = Path("data/phase1")


def utc_now():
    return datetime.now(timezone.utc)


def timestamp(value):
    """Parse a non-null timezone-aware timestamp and normalize it to UTC."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError(f"Expected a timezone-aware timestamp, received {value!r}")
    return stamp.tz_convert("UTC")


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class JobBusy(RuntimeError):
    """A different process owns the pipeline lock."""


@contextmanager
def job_lock(root):
    """Hold a non-blocking OS lock, released even if the process terminates."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "pipeline.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            def lock():
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

            def unlock():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(handle, fcntl.LOCK_UN)
        try:
            lock()
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise JobBusy("Another Phase 1 update is running") from error
            raise
        try:
            yield
        finally:
            unlock()


class ReadView(Protocol):
    def read(self, table: str) -> pd.DataFrame: ...


class Store(Protocol):
    def view(self) -> ReadView: ...
    def append(self, tables: Mapping[str, pd.DataFrame]) -> str | None: ...


class ParquetView:
    def __init__(self, commits):
        self.commits = tuple(commits)
        self._tables = {}

    def read(self, table):
        if table not in self._tables:
            frames = [pd.read_parquet(path) for commit in self.commits
                      if (path := commit / f"{table}.parquet").is_file()]
            self._tables[table] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return self._tables[table]


class ParquetStore:
    """Publish all tables in a transaction by renaming one staged directory.

    Writers use the pipeline lock. Readers see only complete committed batches.
    """

    def __init__(self, root=DEFAULT_ROOT):
        self.root = Path(root)
        self.directory = self.root / "commits"

    def view(self):
        return ParquetView(sorted(path for path in self.directory.glob("[0-9]*") if path.is_dir()))

    def append(self, tables):
        frames = {name: frame for name, frame in tables.items() if not frame.empty}
        if not frames:
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        # A monotonic commit name also preserves ordering if wall time is adjusted.
        last = max((int(path.name.split("-")[0]) for path in self.directory.glob("[0-9]*")), default=0)
        name = f"{max(last + 1, time_ns()):020d}-{uuid4().hex}"
        staging = Path(mkdtemp(prefix=".pending-", dir=self.directory))
        try:
            for table, frame in frames.items():
                path = staging / f"{table}.parquet"
                frame.to_parquet(path, index=False)
                with path.open("rb+") as handle:
                    os.fsync(handle.fileno())
            staging.replace(self.directory / name)
        finally:
            if staging.exists():
                rmtree(staging)
        return name

    def recover(self):
        """Discard abandoned staging directories while holding the pipeline lock."""
        for path in self.directory.glob(".pending-*"):
            if path.is_dir():
                rmtree(path)


def latest(frame, keys):
    return frame.drop_duplicates(keys, keep="last").reset_index(drop=True) if not frame.empty else frame


def latest_box(view, table):
    """Select a complete game's latest version, including players removed by a correction."""
    records = view.read(table)
    versions = latest(view.read("box_versions"), ["game_id"])
    if records.empty or versions.empty:
        return records
    return records.merge(versions[["game_id", "revision"]], on=["game_id", "revision"], how="inner")
