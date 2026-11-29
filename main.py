"""Run the NBA research pipeline from the repository root."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))

from src.download_data import download
from src.preprocess import PROCESSED, preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for stage in ["all", "download", "preprocess", "eda", "train", "evaluate", "experiments"]:
        parser.add_argument(f"--{stage}", action="store_true")
    parser.add_argument("--fast", action="store_true", help="Sample training; isolate outputs under results/fast")
    parser.add_argument("--refresh", action="store_true", help="Rebuild processed data and features")
    args = parser.parse_args()
    if not any(getattr(args, stage) for stage in ["all", "download", "preprocess", "eda", "train", "evaluate", "experiments"]):
        parser.error("Choose at least one stage, such as --all")
    results = Path("results/fast" if args.fast else "results")
    models = Path("models/fast" if args.fast else "models")
    if args.download or args.all:
        print("Downloading and checking raw files", flush=True)
        download()
    if args.preprocess or (args.all and (args.refresh or not PROCESSED.exists())):
        print("Validating and cleaning source data", flush=True)
        preprocess()
    if not (args.all or args.eda or args.train or args.evaluate or args.experiments):
        return

    import pandas as pd

    from src.feature_engineering import FEATURE_PATH, engineer

    path = Path(FEATURE_PATH)
    if args.refresh or not path.exists() or path.stat().st_mtime < PROCESSED.stat().st_mtime:
        print("Building point-in-time features", flush=True)
        engineer(pd.read_parquet(PROCESSED)).to_parquet(path, index=False)
    data = pd.read_parquet(path)
    if args.eda or args.all:
        from src.exploratory_analysis import explore
        print("Generating exploratory analysis", flush=True)
        explore(data, results)
    if args.all or args.train or args.experiments:
        from src.experiments import train
        print(f"Training in {'fast' if args.fast else 'full'} mode", flush=True)
        train(data, results, models, args.fast)
    if args.all or args.evaluate or args.experiments:
        from src.experiments import evaluate
        print("Evaluating frozen models on the test season", flush=True)
        evaluate(data, results, models, args.fast)
        from src.visualization import figures
        figures(results, models)
    print(f"Outputs saved in {results} and {models}", flush=True)


if __name__ == "__main__":
    main()
