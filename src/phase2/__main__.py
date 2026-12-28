"""Start, inspect, or maintain the game-aware NBA prediction service."""
import argparse
from functools import partial
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
from threading import Event
from uuid import uuid4

from src.nba_data import CACHE
from src.phase1.storage import JobBusy, ParquetStore, atomic_bytes, job_lock, utc_now
from src.phase2.backup import backup, restore
from src.phase2.config import ServiceSettings
from src.phase2.ledger import Ledger
from src.phase2.prediction import Predictor
from src.phase2.runtime import collector_for, pipeline_for, usage_for
from src.phase2.service import STATUS_FILE, Service

LOG = logging.getLogger(__name__)
SERVICE_FILE = "service.json"
STOP_FILE = "stop-request.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_json(path, payload):
    atomic_bytes(path, json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode())


def request_stop(root):
    try:
        with job_lock(root / "service"):
            return {"status": "already_stopped"}
    except JobBusy:
        current = read_json(root / SERVICE_FILE)
        if not current.get("run_id"):
            return {"status": "starting", "message": "Retry once the service writes its run identifier"}
        write_json(root / STOP_FILE, {"run_id": current["run_id"], "requested_at": utc_now().isoformat()})
        return {"status": "stop_requested", "run_id": current["run_id"]}


def service_status(root):
    current = read_json(root / SERVICE_FILE)
    try:
        with job_lock(root / "service"):
            state = "stopped"
    except JobBusy:
        state = "running"
    from src.phase3.jobs import TrainingJournal, phase3_root

    return {"service": current | {"status": state}, "automation": read_json(root / STATUS_FILE),
            "quality": read_json(root / "quality.json"),
            "learning": {"latest": next(iter(TrainingJournal(phase3_root(root, "production")).history(1)), None)}}


def serve_foreground(service, shutdown):
    root = service.root
    with job_lock(root / "service"):
        run_id = uuid4().hex
        started = utc_now().isoformat()
        metadata = {"run_id": run_id, "pid": os.getpid(), "started_at": started, "status": "running"}
        write_json(root / SERVICE_FILE, metadata)
        LOG.info("Game-aware service started")
        try:
            service.start_recovery()
            while not shutdown.is_set():
                if read_json(root / STOP_FILE).get("run_id") == run_id:
                    shutdown.set()
                    break
                try:
                    service.tick()
                except JobBusy:
                    LOG.info("A local writer is active. The next tick will retry.")
                except (OSError, ValueError, RuntimeError) as error:
                    LOG.exception("Service cycle failed: %s", error)
                write_json(root / SERVICE_FILE, metadata | {"heartbeat_at": utc_now().isoformat()})
                shutdown.wait(service.settings.poll_seconds)
        finally:
            learner = getattr(service, "learning", None)
            if learner is not None:
                learner.close()
            research = getattr(service, "research", None)
            if research is not None:
                research.close()
            write_json(root / SERVICE_FILE, metadata | {"stopped_at": utc_now().isoformat(), "status": "stopped"})
            LOG.info("Game-aware service stopped")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root", help="Override the local data directory")
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {
        "serve": "Start game-aware operation in the foreground",
        "stop": "Request a graceful stop",
        "status": "Show worker, jobs and Phase 1 data status",
        "cycle": "Run one due game-aware cycle",
        "update": "Run a complete manual data update and check local predictions/results",
        "predict": "Generate due pregame snapshots using local data",
        "evaluate": "Evaluate outstanding snapshots against local finals",
        "reconcile": "Refresh historical and current coverage and check corrected outcomes",
        "usage": "Show request and credit accounting",
        "report": "Generate a local daily learning and training readiness report",
    }
    for name, help_text in commands.items():
        sub.add_parser(name, help=help_text)
    joint = sub.add_parser("joint", help="Describe observed joint outcomes for one player's historical appearances")
    joint.add_argument("player_id", type=int)
    joint.add_argument("--target", action="append", required=True, metavar="STAT:THRESHOLD")
    joint.add_argument("--games", type=int, default=100)
    make_backup = sub.add_parser("backup", help="Create a verified local data backup")
    make_backup.add_argument("--destination", type=Path)
    recover = sub.add_parser("restore", help="Verify and restore into a new directory")
    recover.add_argument("archive", type=Path)
    recover.add_argument("--destination", type=Path, required=True)
    options = parser.parse_args(argv)
    settings = ServiceSettings.load(options.config, options.root)
    root = settings.phase1.root
    if settings.environment == "simulation" and root.resolve() == Path("data/phase1").resolve():
        parser.error("Simulation requires a separate data root")
    if options.command in {"usage", "stop", "status", "backup", "restore", "joint"}:
        try:
            if options.command == "usage":
                result = usage_for(settings).summary()
            elif options.command == "stop":
                result = request_stop(root)
            elif options.command == "status":
                result = service_status(root)
            elif options.command == "joint":
                from src.phase2.targets import historical_joint_outcomes, target_registry

                thresholds = dict((stat, float(level)) for stat, level in (value.split(":", 1) for value in options.target))
                definitions = [item for item in target_registry(thresholds) if item.statistic in thresholds]
                result = historical_joint_outcomes(ParquetStore(root).view(), options.player_id, definitions, limit=options.games)
            elif options.command == "backup":
                destination = options.destination or settings.backup_directory
                result = {"backup": str(backup(root, destination, legacy_forecasts=CACHE / "forecasts.sqlite3",
                                               model_metadata=settings.model_directory / "metadata.json"))}
            else:
                result = {"restored": str(restore(options.archive, options.destination))}
        except (OSError, ValueError, JobBusy) as error:
            print(json.dumps({"error": str(error)}))
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0

    from src.phase2.evaluation import write_report

    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if options.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), RotatingFileHandler(root / "pipeline.log", maxBytes=2_000_000,
                                                               backupCount=3, encoding="utf-8")],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    shutdown = Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda _signal, _frame: shutdown.set())
    collector = collector_for(settings, shutdown)
    pipeline = pipeline_for(settings, collector, shutdown)
    ledger = Ledger(root, environment=settings.environment)
    predictor = Predictor(settings.model_directory, targets=settings.targets)
    from src.phase3.config import LearningSettings
    from src.phase3.deployment import ModelStore
    from src.phase3.inference import AdaptivePredictor
    from src.phase3.jobs import LearningSupervisor

    try:
        learning_settings = LearningSettings.load(settings.learning_config)
    except (ValueError, OSError) as error:
        LOG.warning("Phase 3 configuration could not be loaded. Using the frozen engine: %s", error)
        learner = None
    else:
        models = ModelStore(root, environment=settings.environment)
        predictor = AdaptivePredictor(predictor, models, max_shadows=learning_settings.shadow_slots, now=pipeline.now)
        learner = LearningSupervisor(settings, learning_settings, service_config=options.config)
    report = partial(write_report, model_directory=settings.model_directory, targets=settings.targets)
    props = None
    try:
        from src.phase4.analysis import PropEngine
        from src.phase4.config import PropSettings
        from src.phase4.markets import MarketCollector

        prop_settings = PropSettings.load(settings.prop_config)
        if prop_settings.enabled:
            props = PropEngine(root, prop_settings, environment=settings.environment, now=pipeline.now)
            try:
                props.market_collector = MarketCollector(collector, props.markets, prop_settings.market, now=pipeline.now)
            except ValueError as error:
                LOG.warning("Phase 4 market configuration is unavailable. Local analytics will continue: %s", error)
    except (OSError, ValueError) as error:
        LOG.warning("Phase 4 configuration is unavailable. Earlier forecasts will continue: %s", error)
    intelligence = None
    try:
        from src.phase42.config import IntelligenceSettings
        from src.phase42.service import IntelligenceEngine

        intelligence_settings = IntelligenceSettings.load(settings.intelligence_config)
        if intelligence_settings.enabled:
            advanced = None
            if intelligence_settings.auto_collect_advanced:
                from src.phase42.advanced import AdvancedCollector

                advanced = AdvancedCollector(collector, pipeline.store, now=pipeline.now)
            intelligence = IntelligenceEngine(root, intelligence_settings, environment=settings.environment,
                                              now=pipeline.now, advanced=advanced)
            if intelligence_settings.collect_team_markets and props is not None and props.market_collector is not None:
                props.market_collector.attach_team_receiver(intelligence.odds)
    except (OSError, ValueError) as error:
        LOG.warning("Phase 4.2 configuration is unavailable. Earlier forecasts will continue: %s", error)
    research = None
    shadows = None
    if options.command == "serve" and intelligence is not None:
        from src.phase43.reports import ReportWorker
        from src.phase62.shadows import ShadowWorker
        from src.phase63.pregame import OpportunityLane
        from src.phase64.pregame import PregameLane

        opportunity = OpportunityLane(settings, now=pipeline.now)
        pregame = PregameLane(settings, now=pipeline.now)
        shadows = ShadowWorker(settings, ledger, now=pipeline.now, opportunity=opportunity, pregame=pregame)
        research = ReportWorker(settings, shadows=shadows, daily_predictions=True)
    service = Service(settings, pipeline, ledger, predictor, report_writer=report, learning=learner, props=props,
                      intelligence=intelligence, research=research, shadows=shadows)
    try:
        if options.command == "serve":
            serve_foreground(service, shutdown)
            return 0
        if options.command in {"update", "reconcile"}:
            jobs = (("schedule", "completed", "rosters", "injuries", "lineups", "features", "reconcile", "quality")
                    if options.command == "update" else ("schedule", "completed", "reconcile", "features", "quality"))
            result = {"data": pipeline.run(jobs), "automation": service.tick(network=False)}
        elif options.command == "cycle":
            result = service.tick()
        elif options.command == "predict":
            result = service.tick(network=False)
        elif options.command == "evaluate":
            result = {"evaluated": service.evaluate()}
            if props is not None:
                result["prop_evaluated"] = service.last_prop_evaluated
            if intelligence is not None:
                result["slate_evaluated"] = service.last_slate_evaluated
        else:
            with job_lock(root):
                result = report(ledger, pipeline.store.view(), pipeline.now())
    except JobBusy as error:
        LOG.info("%s", error)
        return 2
    finally:
        collector.close()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return int(any(status == "failed" for status in result.get("data", result.get("collection", {})).values()))


if __name__ == "__main__":
    raise SystemExit(main())
