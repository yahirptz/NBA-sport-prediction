"""Run local training, historical benchmarks, model deployment tools, and simulations."""
import argparse
import json
import logging
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd
from threadpoolctl import threadpool_limits

from src.phase1.storage import JobBusy, ParquetStore, timestamp, utc_now
from src.phase2.config import ServiceSettings
from src.phase2.evaluation import build_report, model_versions
from src.phase2.ledger import Ledger
from src.phase3.config import LearningSettings
from src.phase3.deployment import ModelStore
from src.phase3.jobs import TrainingJournal, phase3_root, write_json

LOG = logging.getLogger(__name__)


def _output(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str))


def _joint(view, store, args, now):
    from src.phase3.distribution import benchmark_joint, history_from_view

    if args.academic:
        history = pd.read_parquet("data/processed/games.parquet")
        if "played" not in history:
            history["played"] = True
    else:
        history = history_from_view(view, now)
    report = benchmark_joint(history, start=args.start, end=args.end, cutoff=now, max_queries=args.samples)
    if args.academic:
        report["dataset"] = "preserved academic appearances"
    write_json(store.root / "benchmarks" / "joint.json", report)
    return report


def _simulate(view, settings, args, now):
    from src.phase3.distribution import OutcomeDistribution, history_from_view

    history = history_from_view(view, now)
    model = OutcomeDistribution.fit(history, cutoff=now)
    forecast = model.forecast(args.player_id)
    simulations = forecast.simulate(args.samples or settings.experimental_simulations, seed=args.seed)
    requested = [value.split(":", 1) for value in args.threshold]
    thresholds = [forecast.threshold(stat, float(line)) for stat, line in requested]
    events = [(stat, op, float(line)) for stat, op, line in (value.split(":") for value in args.event)]
    if args.output:
        simulations.to_csv(args.output, index=False)
    return {"environment": "statistical simulation", "player_id": args.player_id, "as_of": now.isoformat(),
            "simulations": len(simulations), "seed": args.seed, "quality": forecast.quality,
            "summaries": forecast.summary(), "thresholds": thresholds, "joint": forecast.joint(events) if events else None,
            "correlations": forecast.correlations().replace({float("nan"): None}).to_dict(), "output": args.output}


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("serve", "stop", "status", "usage", "readiness", "versions", "champions", "challengers",
                    "evaluate", "learning"):
        commands.add_parser(command)
    backup = commands.add_parser("backup")
    backup.add_argument("--destination", type=Path)
    train = commands.add_parser("train")
    train.add_argument("--cadence", choices=["nightly", "weekly", "monthly"], default="nightly")
    train.add_argument("--force", action="store_true", help="Fit with existing verified data even without new games")
    train.add_argument("--target", action="append", help="Training slot, for example regression:minutes")
    train.add_argument("--algorithm", default="hist_gradient")
    worker = commands.add_parser("worker", help="Run the currently queued local job")
    worker.add_argument("slot")
    historical = commands.add_parser("benchmark")
    historical.add_argument("--extensive", action="store_true", help="Include training-window and feature-group comparisons")
    historical.add_argument("--seconds", type=int, default=180)
    historical.add_argument("--max-train-rows", type=int, default=12000)
    historical.add_argument("--academic", action="store_true", help="Use only the preserved academic dataset")
    historical.add_argument("--importance", action="store_true", help="Compute one validation permutation-importance repeat")
    historical.add_argument("--holdout-from", default="2025-10-21")
    historical.add_argument("--out", type=Path)
    joint = commands.add_parser("joint-benchmark")
    joint.add_argument("--start", default="2025-10-21")
    joint.add_argument("--end", default="2026-04-12")
    joint.add_argument("--samples", type=int, default=2_000)
    joint.add_argument("--academic", action="store_true")
    rollback = commands.add_parser("rollback")
    rollback.add_argument("target")
    rollback.add_argument("--reason", required=True)
    rollback.add_argument("--expected-version")
    simulate = commands.add_parser("simulate")
    simulate.add_argument("player_id", type=int)
    simulate.add_argument("--samples", type=int)
    simulate.add_argument("--seed", type=int, default=42)
    simulate.add_argument("--threshold", action="append", metavar="STAT:LINE", default=[])
    simulate.add_argument("--event", action="append", metavar="STAT:OPERATOR:LINE", default=[])
    simulate.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    common = ["--config", args.config]
    if args.root:
        common.extend(["--root", str(args.root)])
    if args.command in {"serve", "stop", "status", "usage", "backup"}:
        from src.phase2.__main__ import main as phase2

        forwarded = [*common, args.command]
        if args.command == "backup" and args.destination:
            forwarded.extend(["--destination", str(args.destination)])
        return phase2(forwarded)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    service = ServiceSettings.load(args.config, args.root)
    if service.environment == "simulation" and service.phase1.root.resolve() == Path("data/phase1").resolve():
        raise ValueError("Simulation requires a separate data directory")
    settings = LearningSettings.load(service.learning_config)
    store = ModelStore(service.phase1.root, environment=service.environment)
    view = ParquetStore(service.phase1.root).view()
    journal = TrainingJournal(phase3_root(service.phase1.root, service.environment))
    now = timestamp(utc_now())
    if args.command in {"train", "worker"}:
        from src.phase3.learning import run_training

        if args.command == "worker" and hasattr(os, "nice"):
            try:
                os.nice(5)
            except OSError:
                LOG.debug("Could not lower the worker process priority")
        slot = args.slot if args.command == "worker" else f"manual-{uuid4().hex}-{args.cadence}"
        requests = [(key, args.algorithm) for key in args.target] if args.command == "train" and args.target else None
        outcome = run_training(service, settings, slot, force=getattr(args, "force", False), requests=requests)
        _output(outcome)
        return int(outcome["status"] == "failed")
    if args.command == "readiness":
        from src.phase3.learning import readiness

        outcome = readiness(view, journal, settings, now)
    elif args.command == "evaluate":
        from src.phase3.evidence import prospective_examples, regression_scorecards

        ledger = Ledger(service.phase1.root, environment=service.environment)
        outcome = {"prospective": build_report(ledger, view, now, model_directory=service.model_directory),
                   "regression": regression_scorecards(prospective_examples(ledger))}
    elif args.command == "versions":
        from src.phase3.training import model_registry

        outcome = {"frozen_references": model_versions(service.model_directory), "families": model_registry(),
                   "active": store.champions(), "registered": store.challengers(), "history": store.history()}
    elif args.command == "champions":
        outcome = {"active": {key: store.manifest(version) for key, version in store.champions().items()},
                   "frozen_references": model_versions(service.model_directory)}
    elif args.command == "challengers":
        outcome = {"models": store.challengers(), "decisions": store.decisions()}
    elif args.command == "learning":
        from src.phase3.jobs import next_training

        outcome = {"runs": journal.history(), "next_training_at": next_training(now, service.phase1.timezone, settings),
                   "decisions": store.decisions(), "history": store.history()}
    elif args.command == "rollback":
        event = store.rollback(args.target, args.reason, expected_version=args.expected_version)
        outcome = {"event": event, "active": store.champions().get(args.target)}
    elif args.command == "joint-benchmark":
        outcome = _joint(view, store, args, now)
    elif args.command == "simulate":
        outcome = _simulate(view, settings, args, now)
    else:
        from src.phase3.dataset import build_dataset
        from src.phase3.training import TrainingConfig, benchmark

        with threadpool_limits(limits=settings.threads):
            dataset = build_dataset(view, now, include_operational=not args.academic)
            config = TrainingConfig(threads=settings.threads, holdout_from=args.holdout_from,
                                    max_train_rows=args.max_train_rows, max_seconds=args.seconds,
                                    importance_repeats=int(args.importance))
            outcome = benchmark(dataset, config=config, models=service.model_directory, extensive=args.extensive)
            outcome |= {"dataset_rows": len(dataset.frame), "dataset_games": dataset.latest_games,
                        "evidence_type": "historical benchmark", "academic_dataset_only": args.academic}
        destination = args.out or store.root / "benchmarks" / "historical.json"
        write_json(destination, outcome)
    _output(outcome)
    return 0


def main(argv=None):
    try:
        return _main(argv)
    except (ValueError, RuntimeError, OSError, JobBusy) as error:
        LOG.error("%s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
