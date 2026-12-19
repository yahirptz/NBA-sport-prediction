"""Run explicit local AI research or inspect an existing saved session."""

import argparse
import json
import os
from pathlib import Path

from src.phase2.config import ServiceSettings
from src.phase5.settings import MODES, ResearchSettings, research_request


def main(argv=None):
    from src.phase5.runner import run_saved
    from src.phase5.store import AnalysisBusy, AnalysisCancelled, AnalysisStore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--research-config", type=Path, default=Path("phase5.toml"))
    parser.add_argument("--archive-root", type=Path, help="Use a separate demo archive without production registration")
    commands = parser.add_subparsers(dest="command", required=True)
    begin = commands.add_parser("run", help="Explicitly run and save a local analysis")
    begin.add_argument("--mode", choices=MODES, default="deep")
    begin.add_argument("--model")
    begin.add_argument("--game", action="append", default=[], help="Repeat to analyze multiple selected games")
    begin.add_argument("--legs", type=int, choices=(2, 3, 4, 5))
    begin.add_argument("--scope", choices=("both", "player", "team"), default="both")
    begin.add_argument("--stat", action="append", default=[])
    begin.add_argument("--exclude-stat", action="append", default=[])
    begin.add_argument("--probability", nargs=2, type=float, metavar=("MIN", "MAX"), default=(0.0, 1.0))
    begin.add_argument("--validated-only", action="store_true")
    begin.add_argument("--compare", action="store_true", help="Run the optional five-method prospective comparison")
    begin.add_argument("--no-refresh", action="store_true")
    worker = commands.add_parser("worker", help="Execute a previously requested analysis")
    worker.add_argument("--run-id", required=True)
    details = commands.add_parser("show", help="Read an already saved analysis")
    details.add_argument("run_id")
    details.add_argument("--format", choices=("json", "markdown", "text"), default="markdown")
    history = commands.add_parser("history")
    history.add_argument("--limit", type=int, default=15)
    review = commands.add_parser("postgame", help="Read a saved verified postgame review")
    review.add_argument("run_id")
    review.add_argument("--explain", action="store_true", help="Request an optional on-device explanation")
    review.add_argument("--model")
    commands.add_parser("analyst-profiles", help="Read the archived analyst performance records")
    commands.add_parser("collective-learning", help="Read the current individual and shared memory summary")
    commands.add_parser("compare-history", help="Summarize matched, pre-registered research methods")
    commands.add_parser("audit-predictions", help="Audit exact publication and settlement of paper combinations")
    stop = commands.add_parser("cancel")
    stop.add_argument("run_id")
    args = parser.parse_args(argv)
    settings = ServiceSettings.load(args.config, args.root)
    research = ResearchSettings.load(args.research_config)
    if args.archive_root and args.archive_root.resolve() == settings.phase1.root.resolve():
        parser.error("A demonstration archive must use a different directory")
    store = AnalysisStore(args.archive_root or settings.phase1.root, "simulation" if args.archive_root else settings.environment)
    if args.command == "show":
        record = store.get(args.run_id)
        if record is None:
            parser.error("Analysis does not exist")
        if args.format == "json":
            print(json.dumps(record, ensure_ascii=False, indent=2))
        else:
            print((record.get("report") or {}).get(args.format, "No report has been written"))
        return 0
    if args.command == "history":
        print(json.dumps(store.history(limit=args.limit), ensure_ascii=False, indent=2))
        return 0
    if args.command == "cancel":
        print(json.dumps(store.cancel(args.run_id), ensure_ascii=False))
        return 0
    if args.command in {"postgame", "analyst-profiles", "collective-learning", "compare-history", "audit-predictions"}:
        from src.phase5.accountability import analyst_profiles, postgame_review
        from src.phase5.comparison import audit_predictions, comparison_summary
        from src.phase5.memory import collective_learning

        readers = {"analyst-profiles": analyst_profiles, "collective-learning": collective_learning,
                   "compare-history": comparison_summary, "audit-predictions": audit_predictions}
        if args.command == "postgame":
            result = postgame_review(store, args.run_id)
            if args.explain:
                from src.phase5.explanation import explain_postgame

                result = explain_postgame(result, model=args.model or research.preferred_model,
                                          endpoint=research.endpoint, timeout=research.inference_timeout_seconds)
        else:
            result = readers[args.command](store)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    try:
        if args.command == "run":
            store.recover()
            request = research_request(args.mode, args.model or research.preferred_model, game_ids=args.game,
                                       leg_count=args.legs, research_scope=args.scope, categories=args.stat,
                                       excluded_categories=args.exclude_stat, probability_range=args.probability,
                                       include_experimental=not args.validated_only,
                                       refresh=not args.no_refresh, register=args.archive_root is None, compare=args.compare)
            run_id = store.start(request)["id"]
        else:
            run_id = args.run_id
        try:
            os.nice(7)
        except OSError:
            pass
        result = run_saved(settings, store, run_id, config=research)
    except AnalysisCancelled:
        print(json.dumps({"id": run_id, "status": "cancelled"}))
        return 0
    except (AnalysisBusy, ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps({key: result.get(key) for key in ("id", "status", "updated_at")}, ensure_ascii=False))
    return 0 if result.get("status") in {"completed", "partial", "cancelled"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
