"""Run Phase 1 once or as an independent local scheduler."""
import argparse
from datetime import timedelta
import json
import logging
from logging.handlers import RotatingFileHandler
import signal
from threading import Event

from src.phase1.config import JOBS, Settings, season_for
from src.phase1.quality import QUALITY_REPORT
from src.phase1.storage import JobBusy, latest, timestamp, utc_now

LOG = logging.getLogger(__name__)


def due_jobs(view, settings, now):
    jobs = latest(view.read("runs"), ["job"])
    attempts = jobs.set_index("job").finished_at.to_dict() if not jobs.empty else {}
    now = timestamp(now)
    local = now.tz_convert(settings.timezone)
    for name in JOBS:
        interval = settings.intervals[name]
        if interval == 0:
            continue
        previous = attempts.get(name)
        if previous is None:
            yield name
            continue
        last = timestamp(previous)
        if name == "schedule" and interval == 1440:
            local_last = last.tz_convert(settings.timezone)
            scheduled_date = local.date() if local.hour >= settings.morning_hour else local.date() - timedelta(days=1)
            last_slot = local_last.date() if local_last.hour >= settings.morning_hour else local_last.date() - timedelta(days=1)
            if last_slot < scheduled_date:
                yield name
        elif now - last >= timedelta(minutes=interval):
            yield name


def serve(pipeline, shutdown, poll_seconds=15):
    while not shutdown.is_set():
        jobs = tuple(due_jobs(pipeline.store.view(), pipeline.settings, pipeline.now()))
        if jobs:
            try:
                pipeline.run(jobs)
            except JobBusy:
                LOG.info("Another update is running. The scheduler will check again.")
            except (RuntimeError, ValueError, OSError):
                LOG.exception("The update stopped before publishing all jobs. The scheduler will retry.")
        shutdown.wait(poll_seconds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root", help="Override local data directory")
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)
    update = subparsers.add_parser("update", help="Run a manual update")
    update.add_argument("--jobs", nargs="+", choices=JOBS, default=JOBS)
    update.add_argument("--enrich-season", action="append", default=[], metavar="YYYY-YY",
                        help="Upgrade seeded player/team stats and lineup history for a season. Repeat for multiple seasons.")
    subparsers.add_parser("serve", help="Run the continuous scheduler")
    subparsers.add_parser("status", help="Print the latest data-quality report")
    options = parser.parse_args(argv)
    if options.command == "serve":
        from src.phase2.__main__ import main as automated
        forwarded = ["--config", options.config]
        if options.root:
            forwarded.extend(["--root", options.root])
        if options.verbose:
            forwarded.append("--verbose")
        return automated([*forwarded, "serve"])
    from src.phase2.config import ServiceSettings
    from src.phase2.runtime import collector_for, pipeline_for
    coordinated = ServiceSettings.load(options.config, options.root)
    settings = coordinated.phase1
    if options.command == "status":
        path = settings.root / QUALITY_REPORT
        print(path.read_text(encoding="utf-8") if path.exists() else json.dumps({"status": "not_initialized"}))
        return 0
    if options.command == "update" and options.enrich_season:
        year = int(season_for(utc_now().date())[:4])
        supported = {f"{start}-{(start + 1) % 100:02d}" for start in range(settings.historical_start, year + 1)}
        if not set(options.enrich_season).issubset(supported) or "reconcile" not in options.jobs:
            parser.error("--enrich-season requires a supported season and the reconcile job")
    settings.root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if options.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), RotatingFileHandler(settings.root / "pipeline.log", maxBytes=2_000_000,
                                                               backupCount=3, encoding="utf-8")],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    shutdown = Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda _signal, _frame: shutdown.set())
    collector = collector_for(coordinated, shutdown)
    pipeline = pipeline_for(coordinated, collector, shutdown)
    try:
        try:
            results = pipeline.run(options.jobs, enrich_seasons=options.enrich_season)
        except JobBusy as error:
            LOG.info("%s", error)
            return 2
        print(json.dumps(results))
        return int(any(value == "failed" for value in results.values()))
    finally:
        collector.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
