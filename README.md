# Predicting NBA Player Performance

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

## Upcoming games in CourtPredict

1. Run `streamlit run app.py` and open **Upcoming Games**. Today is based on Central Time. Use **Tomorrow**, **Next 7 Days**, or **Custom date** to change the schedule. For the November 30 presentation, select November 30, 2026 before the scheduled tipoffs.
2. Click **Refresh NBA Data** while online to update official team schedules, roster snapshots, and completed player logs. The dashboard starts from local snapshots and displays their retrieval times, the latest verified box-score date, and any known missing completed games. A failed refresh retains the previously successful copies.
3. Choose a matchup, switch to either team, and search for a player. **Generate Predictions** runs the validation-selected pipeline for each target by default. Select a different model or check **Compare available algorithms** to see other compatible fitted pipelines. The probabilities show the player's historical hit rate beside the model estimate.
4. **Generate Team Predictions** scores the selected roster. Enable **Include both teams** for the full matchup, sort by any probability column, and download the CSV. Roster members without NBA history remain listed with unavailable forecasts. Players with limited or older history are flagged.
5. **Save pregame prediction** records the generation time, NBA game and player IDs, matchup, model file hashes, probabilities, and statistical cutoff in local SQLite. **Saved pregame forecasts** compares those entries with verified box scores when available. A missing appearance remains unresolved. **External Validation** runs a separate 2026–27 retrospective check, using frozen pipelines and a historical hit-rate baseline. It leaves the original research results unchanged.

### Data sources and offline demonstration

The NBA CDN schedule feed returned HTTP 403 in this environment. The app uses the NBA's public team profile pages, which expose regular-season schedules, game IDs, scheduled UTC tipoff, game status, arenas, and current roster snapshots. Dates and labels convert through `America/Chicago`. Game listings exclude games that have started, are past scheduled tipoff, or are marked postponed or canceled. Ages and timestamps identify the last verified snapshot during an outage. [NBA team directory](https://www.nba.com/teams) · [November 30 daily schedule](https://www.nba.com/games?date=2026-11-30)

The primary operational statistics source is the 2026–27 Hugging Face season file. A public archive of NBA Stats fills an entirely missing game only if the NBA schedule marks the game final and both archived team point totals match the official final scores. Stable NBA game and player IDs are used throughout. Original research files remain in `data/raw/` and `data/processed/`. [Hugging Face source](https://huggingface.co/datasets/cbratkovics/nba-game-logs) · [NBA Stats archive data dictionary](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md)

The included cache was fetched November 29, 2026. It contains 30 current roster snapshots, 1,226 regular-season matchups with defined teams and tipoffs from October 20, 2026 to April 11, 2027, and 6,368 completed 2026–27 player appearances through November 28. It includes all seven November 30 matchups. For an offline demo, retain the project’s `data/operational/`, `data/processed/`, and `models/` folders, launch locally, and use the cached November 30 slate. Use an earlier completed game in **Player Prediction** for a labeled historical backtest after tipoff. See the [cache provenance](data/operational/README.md).

Player availability and injury status are not verified by this model. Roster snapshots can lag transactions. If a roster snapshot is unavailable, the app labels its fallback as last-known affiliations. The forecast uses player appearances from dates before both generation and tipoff. This date-granular cutoff omits today's box scores, including any games completed earlier today. Model rest derives from the last recorded player appearance. Estimated schedule-based rest is shown separately if an intervening team game could affect the forecast. Cached schedule and roster changes may be unavailable during outages.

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
