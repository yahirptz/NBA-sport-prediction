"""Local Phase 5.3 maintenance and reproducible research diagnostics."""
import argparse
import json

from src.phase1.storage import ParquetStore
from src.phase2.config import ServiceSettings
from src.phase53.calibration import analyze_archive
from src.phase53.settlement import refresh_settlements
from src.phase5.comparison import audit_predictions
from src.phase5.store import AnalysisStore


def main():
    parser = argparse.ArgumentParser(prog="python -m src.phase53")
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root")
    parser.add_argument("--refresh-sports", action="store_true", help="Check the public results feed for due non-NBA selections")
    parser.add_argument("command", choices=("evaluate", "calibration"))
    args = parser.parse_args()
    settings = ServiceSettings.load(args.config, args.root)
    if args.command == "evaluate":
        report = refresh_settlements(settings, ParquetStore(settings.phase1.root).view(), refresh_external=args.refresh_sports)
    else:
        report = analyze_archive(audit_predictions(AnalysisStore(settings.phase1.root, settings.environment)))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
