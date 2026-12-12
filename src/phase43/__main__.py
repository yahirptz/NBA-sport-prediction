"""Build, export and inspect CourtPredict's local Phase 4.3 evidence."""
import argparse
import json
from pathlib import Path

from src.phase1.storage import ParquetStore
from src.phase2.config import ServiceSettings
from src.phase42.service import IntelligenceStore
from src.phase43.mistakes import write_errors
from src.phase43.reports import format_report, read_report, write_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="Read or build a daily report from saved pregame evidence")
    report.add_argument("--day")
    report.add_argument("--refresh", action="store_true", help="Use the latest saved slate to build a local report")
    report.add_argument("--format", choices=("markdown", "text", "json"), default="markdown")
    report.add_argument("--output", type=Path)
    commands.add_parser("errors", help="Update measured errors from the official forecast ledger")
    args = parser.parse_args(argv)
    settings = ServiceSettings.load(args.config, args.root)
    root = settings.phase1.root
    if args.command == "errors":
        print(json.dumps(write_errors(settings), ensure_ascii=False, indent=2))
        return 0
    if args.refresh:
        feed = IntelligenceStore(root, settings.environment).slate()
        if args.day and args.day != feed.get("day"):
            parser.error("The requested date differs from the latest saved slate. Read an archived report without --refresh.")
        result = write_report(settings, ParquetStore(root).view(), feed)
    else:
        result = read_report(root, settings.environment, args.day)
    if not result:
        parser.error("No saved research report is available for that date")
    content = (json.dumps(result, ensure_ascii=False, indent=2) + "\n" if args.format == "json"
               else format_report(result, markdown=args.format == "markdown"))
    if args.output:
        args.output.write_text(content, encoding="utf-8")
        print(args.output)
    else:
        print(content, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
