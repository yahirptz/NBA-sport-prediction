"""Operate the local prop analytics, market data, and nonmonetary selection workflow."""
import argparse
from datetime import timedelta
import json
from pathlib import Path
from sqlite3 import Error as SQLiteError
import subprocess
import sys

from src.phase1.pipeline import rows
from src.phase1.storage import JobBusy, ParquetStore, job_lock, latest, latest_box, timestamp, utc_now
from src.phase2.config import ServiceSettings, current_api_mode
from src.phase4.analysis import PropEngine, describe_price, replay_player, roster_for_games
from src.phase4.config import PropSettings
from src.phase4.joint import SIMULATION_COUNTS, PropLeg
from src.phase4.markets import MarketCollector


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml", help="Shared service configuration")
    parser.add_argument("--root", type=Path, help="Override the local data directory")
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "serve": "Run the existing autonomous service with Phase 4 enabled",
        "stop": "Request a graceful stop of the unified service",
        "dashboard": "Open the local Streamlit dashboard",
        "status": "Inspect scheduler, saved analyses, and joint deployment",
        "usage": "Read request, credit, and cache accounting",
        "evaluate": "Evaluate outstanding selections against verified local finals",
        "readiness": "Check Phase 3 training readiness",
        "champions": "Show joint and Phase 3 champions",
        "challengers": "Show joint and Phase 3 challengers",
        "joint-status": "Show joint calibration, paired evidence, and deployment history",
        "test": "Run the full repository test suite",
        "promote": "Review evidence for joint deployment without bypassing gates",
    }
    for name, help_text in descriptions.items():
        commands.add_parser(name, help=help_text)
    analyze = commands.add_parser("analyze", help="Run due pregame analyses or preview one upcoming game")
    analyze.add_argument("--game", help="Show local preview without saving a prospective prediction")
    for name, help_text in (("players", "Read a saved game analysis"), ("paper", "Read paper or shadow selections"),
                            ("markets", "Read saved quotes and their source status")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--game")
        if name == "paper":
            command.add_argument("--mode", choices=["paper", "shadow"], default="paper")
            command.add_argument("--history", action="store_true", help="Include all official revisions")
    market = commands.add_parser("update-markets", help="Refresh one upcoming game's authorized market data")
    market.add_argument("--game", required=True)
    import_market = commands.add_parser("import-markets", help="Import exact unverified manual or historical quotes")
    import_market.add_argument("file", type=Path)
    import_market.add_argument("--historical", action="store_true", help="Label the supplied prices historical")
    combine = commands.add_parser("combination", help="Evaluate exact same-player legs against a saved sample")
    combine.add_argument("--game", required=True)
    combine.add_argument("--player", type=int, required=True)
    combine.add_argument("--leg", metavar="STAT:OPERATOR:LINE", required=True, action="append")
    combine.add_argument("--samples", choices=SIMULATION_COUNTS, type=int)
    combine.add_argument("--seed", type=int)
    combine.add_argument("--snapshot", type=int)
    benchmark = commands.add_parser("benchmark", help="Run a chronological joint box-score benchmark")
    benchmark.add_argument("--start", default="2025-10-21")
    benchmark.add_argument("--end", default="2026-04-12")
    benchmark.add_argument("--queries", type=int, default=1600)
    benchmark.add_argument("--samples", choices=SIMULATION_COUNTS, type=int, default=10_000)
    benchmark.add_argument("--seed", type=int, default=42)
    simulation = commands.add_parser("simulate", help="Run the isolated end-to-end service replay")
    simulation.add_argument("--output-dir", type=Path)
    rollback = commands.add_parser("rollback", help="Safely roll back the active joint model")
    rollback.add_argument("--expected-version", required=True)
    rollback.add_argument("--reason", required=True)
    backup = commands.add_parser("backup", help="Create a verified backup including Phase 4 records")
    backup.add_argument("--destination", type=Path)
    return parser


def _market_import(engine, view, options):
    supplied = json.loads(options.file.read_text(encoding="utf-8"))
    if not isinstance(supplied, list) or not supplied or not all(isinstance(row, dict) for row in supplied):
        raise ValueError("Import a nonempty JSON array of exact market offers")
    at = timestamp(engine.now())
    schedule = latest(view.read("games"), ["game_id"])
    games = {str(game["game_id"]): game for game in rows(schedule)}
    archived = latest_box(view, "players") if options.historical else None
    records = []
    for quote in supplied:
        game = games.get(str(quote.get("game_id")))
        if not game or not game.get("tipoff_at"):
            raise ValueError("The imported quote must match a known NBA matchup")
        player_id, team_id = int(quote["player_id"]), int(quote["team_id"])
        other = {game["home_team_id"], game["away_team_id"]} - {team_id}
        if len(other) != 1 or int(quote["opponent_id"]) != next(iter(other)):
            raise ValueError("The imported player team and opponent must match the game")
        if options.historical and game["status"] == "final":
            if (archived.empty or not (archived.game_id.eq(game["game_id"]) & archived.player_id.eq(player_id)
                                       & archived.team_id.eq(team_id)).any()):
                raise ValueError("The historical player must match a verified box-score identity")
        else:
            identities = {(row["player_id"], row["team_id"]) for row in roster_for_games(view, [game], at)}
            if (player_id, team_id) not in identities:
                raise ValueError("The imported player does not resolve to the current team roster")
        records.append(quote | {"game_id": str(game["game_id"]), "tipoff_at": game["tipoff_at"],
                               "retrieved_at": at.isoformat(), "verified_actual": False,
                               "source_kind": "simulation" if engine.environment == "simulation" else
                               "historical" if options.historical else "manual"})
    return {"quotes": engine.markets.save_many(records)}


def _display_record(record):
    return {key: value for key, value in record.items() if key not in {"players", "final_selections"}} | {
        "players": [{key: value for key, value in row.items() if key != "donors"} for row in record["players"]]}


def _run(options):
    command = options.command
    common = ["--config", options.config]
    if options.root:
        common += ["--root", str(options.root)]
    if command in {"serve", "stop", "usage", "evaluate", "backup"} or (command == "analyze" and not options.game):
        from src.phase2.__main__ import main as phase2

        action = "predict" if command == "analyze" else command
        forwarded = [*common, action]
        if command == "backup" and options.destination:
            forwarded += ["--destination", str(options.destination)]
        return phase2(forwarded)
    if command == "readiness":
        from src.phase3.__main__ import main as phase3

        return phase3([*common, "readiness"])
    if command == "dashboard":
        if options.root or options.config != "phase1.toml":
            raise ValueError("The dashboard reads the standard project configuration")
        return subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py"])
    if command == "test":
        return subprocess.call([sys.executable, "-m", "pytest", "-q"])
    if command == "simulate":
        from src.phase4.simulation import simulate_phase4

        return simulate_phase4(options.output_dir)

    service = ServiceSettings.load(options.config, options.root)
    service = service.with_mode(current_api_mode(service))
    root = service.phase1.root
    if service.environment == "simulation" and root.resolve() == Path("data/phase1").resolve():
        raise ValueError("Simulation requires a separate data directory")
    settings = PropSettings.load(service.prop_config)
    engine = PropEngine(root, settings, environment=service.environment)
    view = ParquetStore(root).view()
    registry = engine.registry
    if command in {"joint-status", "champions", "challengers", "status"}:
        joint = registry.status(engine.paper)
        if command == "joint-status":
            return joint
        if command == "status":
            from src.phase2.__main__ import service_status

            return service_status(root) | {"phase4": {"enabled": settings.enabled, "market_enabled": settings.market.get("enabled", False),
                                                      "active_joint": joint["active"], "analyses": engine.analyses.listing(limit=20),
                                                      "paper": engine.paper.summary(), "shadow": engine.paper.summary("shadow")}}
        from src.phase3.deployment import ModelStore

        models = ModelStore(root, environment=service.environment)
        if command == "champions":
            return {"joint": joint["active"], "phase3": {target: models.manifest(version)
                                                          for target, version in models.champions().items()}}
        return {"joint": joint["versions"], "validation": joint["validation"], "phase3": models.challengers()}
    if command == "players":
        if not options.game:
            return {"analyses": engine.analyses.listing()}
        record = engine.analyses.game(options.game)
        if not record:
            return {"game_id": options.game, "state": "no_saved_analysis"}
        return _display_record(record)
    if command == "analyze":
        from src.phase2.prediction import Predictor
        from src.phase3.config import LearningSettings
        from src.phase3.deployment import ModelStore
        from src.phase3.inference import AdaptivePredictor

        now = timestamp(utc_now())
        schedule = latest(view.read("games"), ["game_id"])
        game = next((row for row in rows(schedule) if str(row["game_id"]) == options.game), None)
        if (not game or game["status"] != "scheduled" or not game.get("tipoff_at") or game.get("actual_tipoff_at")
                or now >= timestamp(game["tipoff_at"])):
            raise ValueError("A preview requires a scheduled NBA game before its tipoff")
        learner = LearningSettings.load(service.learning_config)
        frozen = Predictor(service.model_directory, targets=service.targets)
        predictor = AdaptivePredictor(frozen, ModelStore(root, environment=service.environment),
                                      max_shadows=learner.shadow_slots, now=utc_now)
        batch = predictor.build(view, game, now, data_cutoff=now)
        return _display_record(engine.build_record(view, game, batch, captured_at=now))
    if command == "combination":
        record = engine.analyses.game(options.game) if options.snapshot is None else engine.analyses.get(options.snapshot)
        if not record or str(record["game"]["game_id"]) != options.game:
            raise ValueError("There is no matching saved pregame analysis for this game")
        model = replay_player(record, options.player, simulations=options.samples, seed=options.seed)
        legs = [PropLeg(stat, operator, float(line)) for stat, operator, line in
                (value.split(":", 2) for value in options.leg)]
        result = model.evaluate(legs)
        player = next(row for row in record["players"] if row["player_id"] == options.player)
        result |= describe_price(result, player["markets"], engine.markets, record["cutoff_at"], settings.max_quote_age)
        return {"analysis_snapshot_id": record["snapshot_id"], "analysis_cutoff_at": record["cutoff_at"],
                "environment": engine.environment, "combination": result}
    if command == "paper":
        return {"summary": engine.paper.summary(options.mode, game_id=options.game, include_breakdowns=True),
                "selections": engine.paper.records(options.game, options.mode, history=options.history),
                "audit": engine.paper.audit(options.game) if options.game else []}
    if command == "markets":
        return {"quotes": engine.markets.quotes(options.game),
                "collection": engine.markets.collection_status(options.game) if options.game else None}
    if command == "benchmark":
        from src.phase3.distribution import history_from_view
        from src.phase4.benchmark import benchmark_joint

        now = timestamp(utc_now())
        start = timestamp(options.start + "T10:00:00Z")
        result = benchmark_joint(history_from_view(view, now), start=options.start, end=options.end, cutoff=now,
                                 max_queries=options.queries, simulations=options.samples, seed=options.seed,
                                 donor_history=history_from_view(view, start))
        result["dataset"] = "verified Phase 1 NBA box scores and archived seed vintages"
        with job_lock(root):
            identity = registry.save_benchmark(result)
            registry.review(engine.paper)
        return {"benchmark_id": identity, "path": str(registry.root / "benchmarks/joint.json"),
                "forecasted": result["forecasted"], "coverage": result["coverage"], "game_days": result["game_days"],
                "all": result["all"], "paired_brier": result["joint_brier_differences"], "minutes": result["minutes"]}
    with job_lock(root):
        if command == "rollback":
            return registry.rollback(options.reason, options.expected_version)
        if command == "promote":
            return registry.review(engine.paper, promote=True)
        if command == "import-markets":
            return _market_import(engine, view, options)
        from src.phase2.runtime import collector_for

        now = timestamp(utc_now())
        schedule = latest(view.read("games"), ["game_id"])
        games = [game for game in rows(schedule) if str(game["game_id"]) == options.game and game.get("tipoff_at")
                 and game["status"] == "scheduled" and now < timestamp(game["tipoff_at"]) -
                 timedelta(minutes=service.windows["final"], seconds=service.network_guard_seconds)]
        if not games:
            raise ValueError("The game must be scheduled with time remaining before the local final window")
        collector = collector_for(service)
        try:
            adapter = MarketCollector(collector, engine.markets, settings.market)
            deadline = timestamp(games[0]["tipoff_at"]) - timedelta(minutes=service.windows["final"],
                                                                  seconds=service.network_guard_seconds)
            return adapter.refresh(games, roster_for_games(view, games, now), cutoff=now, stop_before=deadline)
        finally:
            collector.close()


def main(argv=None):
    options = _parser().parse_args(argv)
    try:
        result = _run(options)
    except (OSError, ValueError, KeyError, JobBusy, SQLiteError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 2
    if isinstance(result, int):
        return result
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
