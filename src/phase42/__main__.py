"""Start, inspect, or maintain the local basketball intelligence engine."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from sqlite3 import Error as SQLiteError
import subprocess
import sys

from src.phase1.pipeline import rows
from src.phase1.storage import JobBusy, ParquetStore, job_lock, latest, timestamp, utc_now
from src.phase2.config import ServiceSettings, current_api_mode
from src.phase42.config import IntelligenceSettings


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in {"start": "Start the single worker and dashboard", "serve": "Start only the worker",
                              "dashboard": "Start only the dashboard", "stop": "Request a graceful worker stop",
                              "status": "Show worker and local evidence coverage", "usage": "Read the request ledger",
                              "evaluate": "Settle outstanding records with verified local boxes",
                              "advanced-status": "Show locally verified advanced source coverage",
                              "lineups": "Rebuild verified five-player stints from saved substitutions and boxes",
                              "simulate": "Exercise two isolated game lifecycles and settlement",
                              "test": "Run the repository test suite"}.items():
        sub = commands.add_parser(name, help=description)
        if name in {"start", "dashboard"}:
            sub.add_argument("--port", type=int, default=8501)
        if name == "simulate":
            sub.add_argument("--destination", type=Path, help="Parent directory for the isolated simulation store")
    backup = commands.add_parser("backup", help="Verify and save a backup of the existing store")
    backup.add_argument("--destination", type=Path)
    slate = commands.add_parser("slate", help="Read the latest saved slate or refresh an upcoming research preview")
    slate.add_argument("--refresh", action="store_true", help="Run local analysis with the current clock and cached inputs")
    backfill = commands.add_parser("backfill", help="Import an authorized historical advanced archive incrementally")
    backfill.add_argument("season")
    backfill.add_argument("--kind", action="append", choices=("shots", "events", "matchups"))
    backfill.add_argument("--limit-games", type=int, help="Cap new games per dataset")
    backfill.add_argument("--asset", action="append", metavar="KIND=PATH", help="Reuse a downloaded and verified archive")
    published = commands.add_parser("published-events", help="Recover shots and events from the published season data")
    published.add_argument("season")
    published.add_argument("--limit-games", type=int, default=500, help="Cap games in this season import")
    published.add_argument("--from-cache", type=Path, help="Use an intact archived response without contacting the publisher")
    rotations = commands.add_parser("published-rotations", help="Import verified player stints from a cached season response")
    rotations.add_argument("season")
    rotations.add_argument("--from-cache", type=Path, required=True)
    paper = commands.add_parser("paper", help="Inspect immutable individual or combination forecasts and settlement")
    paper.add_argument("--mode", choices=("individual", "shadow", "paper"), default="shadow")
    paper.add_argument("--game")
    paper.add_argument("--limit", type=int, default=25)
    quotes = commands.add_parser("import-quotes", help="Archive reported exact prices without verifying settlement")
    quotes.add_argument("file", type=Path)
    return parser


def _common(options):
    return ["--config", options.config, *(["--root", str(options.root)] if options.root else [])]


def _dashboard(options, *, worker=False):
    if not 1 <= options.port <= 65535:
        raise ValueError("Select a valid localhost port")
    env = os.environ | {"COURTPREDICT_CONFIG": options.config}
    if options.root is not None:
        env["COURTPREDICT_ROOT"] = str(options.root)
    dashboard = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1",
                 "--server.port", str(options.port)]
    engine = None
    if worker:
        from src.phase2.__main__ import service_status

        settings = ServiceSettings.load(options.config, options.root)
        if service_status(settings.phase1.root)["service"]["status"] != "running":
            engine = subprocess.Popen([sys.executable, "-m", "src.phase2", *_common(options), "serve"])
    try:
        return subprocess.call(dashboard, env=env)
    except KeyboardInterrupt:
        return 130
    finally:
        if engine is not None and engine.poll() is None:
            engine.terminate()
            try:
                engine.wait(timeout=15)
            except subprocess.TimeoutExpired:
                print("The worker is finishing its current cycle. Check status for its shutdown.", file=sys.stderr)


def _run(options):
    command = options.command
    if command in {"start", "dashboard"}:
        return _dashboard(options, worker=command == "start")
    if command in {"serve", "stop", "usage", "evaluate"}:
        from src.phase2.__main__ import main as phase2

        return phase2([*_common(options), command])
    if command in {"backup", "test"}:
        from src.phase4.__main__ import main as phase4

        tail = ["--destination", str(options.destination)] if command == "backup" and options.destination else []
        return phase4([*_common(options), command, *tail])
    if command == "simulate":
        from src.phase42.simulation import simulate_phase42

        return simulate_phase42(root=options.destination)
    params = ServiceSettings.load(options.config, options.root)
    root = params.phase1.root
    params = params.with_mode(current_api_mode(params))
    store = ParquetStore(root)
    from src.phase42.advanced import AdvancedCollector, advanced_coverage
    from src.phase42.ledger import SlateLedger
    from src.phase42.service import IntelligenceEngine, IntelligenceStore

    if command == "paper":
        if options.limit < 1:
            raise ValueError("--limit must be positive")
        ledger = SlateLedger(root, environment=params.environment)
        return {"evaluation": ledger.summary(options.mode), "records": ledger.records(options.game, options.mode, limit=options.limit)}
    if command == "advanced-status":
        return advanced_coverage(store.view())
    if command == "lineups":
        from src.phase42.rotation import save_lineups

        return save_lineups(store)
    if command == "status":
        from src.phase2.__main__ import service_status

        active = service_status(root)
        intelligence = IntelligenceStore(root, params.environment)
        feed = intelligence.slate()
        return active | {"intelligence": {"advanced": advanced_coverage(store.view()), "slate_day": feed.get("day"),
                                         "team_forecasts": len(feed.get("forecasts", {})),
                                         "research_candidates": len(feed.get("candidates", []))}}
    if command == "backfill":
        from src.phase2.runtime import collector_for

        files = {kind: Path(path) for kind, path in (value.split("=", 1) for value in options.asset or [])}
        collector = collector_for(params)
        try:
            return AdvancedCollector(collector, store).backfill(options.season,
                        kinds=tuple(options.kind or ("shots", "events", "matchups")), limit_games=options.limit_games,
                        files=files or None)
        finally:
            collector.close()
    if command == "published-events":
        from src.phase2.runtime import collector_for

        collector = collector_for(params)
        try:
            return AdvancedCollector(collector, store).collect_published(options.season, limit=options.limit_games,
                                                                        cache_root=options.from_cache)
        finally:
            collector.close()
    if command == "published-rotations":
        from src.phase44.rotations import import_published_rotations

        return import_published_rotations(store, options.season, options.from_cache)
    if command == "import-quotes":
        from src.phase42.markets import SlateOddsStore

        payload = json.loads(options.file.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(isinstance(quote, dict) for quote in payload):
            raise ValueError("Supply an array of exact quote records")
        with job_lock(root):
            games = latest(store.view().read("games"), ["game_id"])
            odds = SlateOddsStore(root, environment=params.environment)
            return {"recorded": odds.save_manual(payload, rows(games)), "source_kind": "manual"}
    if not options.refresh:
        return IntelligenceStore(root, params.environment).slate()
    with job_lock(root):
        now = timestamp(utc_now())
        view = store.view()
        schedule = latest(view.read("games"), ["game_id"])
        if not schedule.empty:
            starts = schedule.tipoff_at.map(lambda value: timestamp(value) if value else None, na_action="ignore")
            schedule = schedule.loc[schedule.status.eq("scheduled") & starts.between(now, now + timedelta(hours=48))]
        engine = IntelligenceEngine(root, IntelligenceSettings.load(params.intelligence_config), environment=params.environment)
        return engine.run_slate(view, {game["game_id"]: game for game in rows(schedule)}, params)


def main(argv=None):
    try:
        result = _run(_parser().parse_args(argv))
    except (OSError, ValueError, RuntimeError, KeyError, SQLiteError, JobBusy) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2
    if isinstance(result, int):
        return result
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
