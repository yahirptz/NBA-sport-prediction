# Predicting NBA Player Performance Using Machine Learning

**CS 565 Data Mining · Western Kentucky University**

This project estimates three separate probabilities for a participating NBA player in a regular-season game. The thresholds are **20+ points**, **5+ rebounds**, and **3+ assists**. The experiments ask which algorithms, pregame inputs, and lookback windows perform best, how the models compare with historical baselines, and when their forecasts are unreliable.

Start with the [final report](report/final_report.md), [experimental findings](report/experimental_findings.md), the [PowerPoint deck](report/presentation/NBA_Player_Performance.pptx), or the [15-minute presentation outline](report/presentation_outline.md).

## Installation

Use CPython 3.14 and run commands from the project root. The pinned environment was installed from scratch and tested with CPython 3.14.4 on Apple Silicon macOS. The feature tests also cover pandas 2.2.3 in a separate Python 3.12 environment. Use the pinned environment to load the published model bundles and reproduce the research.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, create the environment with `py -3.14 -m venv .venv`, activate it with `.\.venv\Scripts\Activate.ps1`, then run the same pip command. If activation is unavailable, run `.\.venv\Scripts\python.exe` in place of `python` and launch the dashboard with `python -m streamlit run app.py` using the same interpreter. The project uses repository-relative paths. Binary wheels were resolved for all 12 direct pins for Windows x64 CPython 3.14. Windows runtime execution has yet to be verified.

## Run the project

```bash
python main.py --all
python -m pytest -q
streamlit run app.py
```

The supplied data and full-run outputs already support opening the dashboard. The complete command checks downloaded file hashes, caches cleaned data and features, creates EDA figures, fits models, scores the test season, and saves model bundles, tables, predictions, and figures. The same command with `--fast` samples 10,000 training rows and tries one configuration per family. Fast experiment outputs go to `results/fast/` and `models/fast/`, while the dashboard reads full results. Both modes share data caches and dataset audit tables. Fast mode verifies the workflow using the same chronological validation and test seasons.

Run `--download`, `--preprocess`, `--eda`, `--train`, or `--evaluate` to execute individual stages, or `--experiments` to train and evaluate from the processed data. Use `--all --refresh` to rebuild the processed and feature files. Results are generated from the stored Parquet files. Use `--evaluate` to regenerate the evaluation and result figures from saved pipelines. On an Apple Silicon Mac the complete training run took a few minutes. For the optional notebook, install JupyterLab with `python -m pip install jupyterlab` and use the project environment as the kernel.

In the dashboard, the historical mode scores 2025–26 appearances using models fitted on earlier seasons and selected before the holdout. Hypothetical mode uses the selected date, venue, opponent, and earlier archived games. The snapshot ends April 12, 2026, so later hypothetical predictions have stale player history even if a later date is selected.

## Data and chronology

The pinned Hugging Face release supplied **130,414 usable appearances**, **1,027 players**, and **6,143 games**. The audit found zero raw missing cells, duplicates, or invalid rows. The source excludes players who did not participate and documents seven missing 2024–25 games. [Schema and acquisition details](data/DATASET.md) · [Original source](https://huggingface.co/datasets/cbratkovics/nba-game-logs)

Training uses 2021–22 through 2023–24 (77,608 rows), selection uses 2024–25 (26,158), and held-out evaluation uses 2025–26 (26,648). Past player statistics are shifted before rolling or expanding. A strict earlier-date join excludes same-day games from the opponent-defense proxy. Windows follow player IDs across seasons and trades, while season averages reset. Imputers, scalers, and opponent encoders are fitted on the training years. Later splits can use box scores from games already completed by their prediction date.

## Models and results

Logistic regression estimates a weighted score. A decision tree splits observations into groups, a random forest averages many trees, and histogram gradient boosting builds small trees sequentially. The multilayer perceptron transforms features through learned hidden layers. The baselines use the training majority, a recent historical average, or a recent empirical hit rate. Validation ROC-AUC determines the selected configuration, with Brier score used for exact ties.

- **20+ points** — Five-game contextual histogram boosting. Test accuracy **88.04%**, F1 **0.539**, ROC-AUC **0.884**, Brier **0.087**.
- **5+ rebounds** — Ten-game player-history MLP. Test accuracy **75.85%**, F1 **0.640**, ROC-AUC **0.818**, Brier **0.164**.
- **3+ assists** — Ten-game contextual histogram boosting. Test accuracy **77.84%**, F1 **0.685**, ROC-AUC **0.842**, Brier **0.154**.

The fixed 0.5 cutoff defines classification metrics. ROC-AUC measures ranking, average precision summarizes the precision–recall curve, and Brier score and log loss assess probability errors. Relative to the empirical hit rate, paired accuracy gains were **0.72**, **1.81**, and **1.59 percentage points**. The 95% intervals from 1,500 date-cluster resamples were [0.47, 0.97], [1.42, 2.20], and [1.25, 1.94] percentage points. The selected models had lower Brier scores, and the historical hit rate had higher F1 at 0.5 on all three targets. The bootstrap comparison uses paired predictions and preserves within-date dependence. [All metrics](results/tables/test_results.csv) · [Bootstrap results](results/tables/bootstrap_results.csv) · [Full findings](report/experimental_findings.md)

Probabilities assume the player participates. Injuries, lineups, coaching decisions, future rosters, and changes in expected minutes are unobserved. Further work could use timestamped pregame information and multiple held-out seasons to assess model drift and evaluate classification cutoffs for different error costs.

## Project layout

- `data/raw/` contains the five original files and the checksum manifest. `data/processed/` holds the cleaned games and pregame features.
- `src/` contains acquisition, cleaning, EDA, feature engineering, training, evaluation, visualization, and single-game prediction.
- `models/` contains fitted pipelines by target and family, plus the three validation-selected models and metadata.
- `results/` contains CSV summaries, holdout predictions, and PNG figures.
- `notebooks/` contains explanatory EDA.
- `tests/` covers cleaning, leakage, time boundaries, baseline behavior, model serialization, and both real-model dashboard prediction modes.
- `report/` contains the report, detailed methods and findings, and presentation materials.

References include the NBA game-log source and the peer-reviewed scikit-learn description. [Dataset card](https://huggingface.co/datasets/cbratkovics/nba-game-logs) · [Scikit-learn paper](https://jmlr.org/papers/v12/pedregosa11a.html) · [Report references](report/final_report.md#references)
