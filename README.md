# Predicting NBA Player Performance

**CS 565 Data Mining · Western Kentucky University**

The core research estimates three separate probabilities for a participating NBA player in a regular-season game. The thresholds are **20+ points**, **5+ rebounds**, and **3+ assists**. The experiments ask which algorithms, pregame inputs, and lookback windows perform best, how the models compare with historical baselines, and when their forecasts are unreliable.

The [2025–26 holdout metrics](results/tables/test_results.csv), [2026–27 external validation snapshot](results/tables/external_validation_2026-27.csv), and [research figures](results/figures/) are available in the project.

## Installation

Use CPython 3.14 and run commands from the project root. The pinned environment was installed from scratch and tested with CPython 3.14.4 on Apple Silicon macOS. The feature tests also cover pandas 2.2.3 in a separate Python 3.12 environment. Use the pinned environment to load the published model bundles and reproduce the research.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, create the environment with `py -3.14 -m venv .venv`, activate it with `.\.venv\Scripts\Activate.ps1`, then run the same pip command. If activation is unavailable, run `.\.venv\Scripts\python.exe` in place of `python` and launch the dashboard with `python -m streamlit run app.py` using the same interpreter. The project uses repository-relative paths. The academic dependencies were previously resolved for Windows x64 CPython 3.14. Phase 1 was executed on macOS. Windows runtime execution has yet to be verified.

## Start CourtPredict

Run one command from the project directory to start the unified worker and open the dashboard at `http://127.0.0.1:8501`.

```bash
.venv/bin/python -m src.phase42 start
```

If you are upgrading from an already running worker, run `.venv/bin/python -m src.phase42 stop` and wait for `status` to show that it stopped before running `start`. The launcher reuses an active worker. Closing the launcher with Ctrl+C stops the dashboard and any worker the launcher started. To keep the worker running independently, start it with `serve` in its own terminal and open the interface with `dashboard`.

The **Overview** shows today's cached matchups and forecasts. **Daily Research** presents supporting and contradictory evidence, game-level references and Markdown, text and JSON exports. **Player Predictions** offers separate model reliability, statistical probability and market-relative value rankings. **Full-Slate Parlay Research** discovers or builds two- to five-condition player and team scenarios using saved inputs. **Paper history** tracks each condition against verified final results. The dashboard reads local data. [Phase 4.3 implementation and results](docs/phase43-report.md)

Phase 4.4 adds matched prospective auditing, archived minutes and distribution benchmarks, revisioned error evidence, frozen-model drift reports, and verified current-season play-by-play, shot and rotation imports. Production model changes still require qualifying chronological and prospective evidence. The [Phase 4.4 report](docs/phase44-report.md) includes measured results, readiness by model and the exact audit, benchmark, recovery and simulation commands.

Phase 4.5 adds verified play-by-play opportunity profiles, prospective rebounds and assists challenger forecasts, research claim grading, and a matched joint calibration benchmark. The [Phase 4.5 report](docs/phase45-report.md) documents source coverage, held-out and prospective results, live worker verification and reproduction commands.

Phase 4.6 records automatic endorsement abstentions, pairs prospective count-distribution challengers with exact references, and exposes model readiness and recurring forecast errors in the existing dashboard. The [implementation report](PHASE_4_6_IMPLEMENTATION_REPORT.md) and [benchmark results](results/phase46-benchmarks.json) document the measured comparisons and release scope.

Open **AI Research Center** and select **Run AI Analysis** to investigate one upcoming game or the full slate using local Ollama. Quick, Deep and Maximum research share verified basketball evidence and save their reports for reopening and automatic postgame evaluation. [Phase 5 implementation report](PHASE_5_IMPLEMENTATION_REPORT.md) · [On-device benchmark results](results/phase5-benchmarks.json)

Phase 5.1 adds **AI's Final Prediction**, evidence-backed analyst discussion, individual and shared memory, and a filterable history of prospective paper combinations. Qwen3 8B is the local default. The dashboard keeps experimental combination estimates in a separate paper-research card. [Phase 5.1 report](PHASE_5_1_IMPLEMENTATION_REPORT.md) · [Controlled Ollama benchmark](results/phase51-benchmarks.json)

Phase 5.2 adds postgame research reviews, individual analyst performance, collective learning, and an optional pregame comparison of five selection methods. In **AI Research Center**, turn on **Compare five research methods** before running analysis to archive a matched study. Evaluations use verified final box scores in the background. [Phase 5.2 implementation report](PHASE_5_2_IMPLEMENTATION_REPORT.md)

Open **AI Prediction History** in the AI Research Center to review original pregame forecasts, verified outcomes, and performance by publication cohort. V6.1 adds research-only quarter and half distributions, feature ablations, and joint-model benchmarks. The report includes chronological results and the pending prospective validation. [V6.1 implementation report](docs/phase61/implementation-report.md)

V6.2 adds **Prediction Reliability** under **Model Performance**. The worker freezes statistical experiments alongside the final pregame forecast and settles them from verified results. The page separates historical comparisons from live evidence and links to the existing AI publication history. [V6.2 implementation report](docs/phase62/implementation-report.md)

V6.3 adds playing-time distributions, adjusted opponent and shot-zone evidence, and a research-only opportunity simulation. Player **Court map** analysis has an optional adjusted matchup view. Manually triggered AI research can cite the new evidence, and the reliability page tracks the new challengers alongside frozen V6.2 forecasts. [V6.3 implementation report](docs/phase63/implementation-report.md)

V6.4 adds cached pregame lineup projections and research-only first-quarter and first-half forecasts. V6.4.1 hardens workload cutoff filtering and shows the V6.4 capture and settlement counts in **Prediction Reliability**. [V6.4 implementation report](docs/phase64/implementation-report.md)

V6.5 adds **Daily Predictions** for slate-wide pregame research, verified game logs, and paper-only history and performance. **Run Daily Research** starts the optional AI analysis from cached evidence. [V6.5 implementation report](docs/phase65/implementation-report.md)

**Bet Tracker** puts the P&L calendar and one shared bankroll up front. Set the opening balance and unit size under **Bankroll**. In **Quick Add Bet**, type selections, upload screenshots of the same slip, or paste a shared link. Imports open an editable preview where you can confirm the original wager terms. The tracker keeps personal records in a separate SQLite database. [V6.0 implementation report](docs/phase60/implementation-report.md) · [Redesigned calendar](docs/bet-tracker-redesign/desktop.png)

A sports ticket can mix NBA, NFL, college football, soccer, and tennis. Add each selection on its own line and include the sport, matchup, and game date when needed to identify the event. Use **Check Results** on a slip or **Check All Pending** in Bet History to check available results. The worker also recovers and caches finals in the background. **Settle Bet** lets you enter or correct the platform's actual return and individual leg grades.

Choose **Prediction market** in Quick Add to record a Yes or No position on Polymarket, Kalshi, or a custom platform. Enter the price per share, share count, and actual cost including fees if applicable. Use **Settle Bet** to record sale proceeds or a confirmed resolution. These positions use the shared bankroll and P&L calendar.

CourtPredict forecasts games between NBA franchises in the preseason, regular season, NBA Cup championship, Play-In and playoffs. Matchup pages identify forecasts that apply regular-season-validated models to other phases.

Economy is the default. The worker refreshes availability near 180 and 15 minutes before tipoff, saves its final forecast locally around five minutes before tipoff, and starts shared result checks around three hours after tipoff. Optional advanced polling and market odds are disabled by default. Advanced history can be imported explicitly. All Phase 4.2 joint and team probabilities currently have research status. [Scheduler and provider limits](phase1.toml) · [Slate settings](phase42.toml) · [Phase 4.2 implementation and verification](docs/phase42-report.md)

```bash
.venv/bin/python -m src.phase42 status
.venv/bin/python -m src.phase42 usage
.venv/bin/python -m src.phase43 report --refresh --format markdown
.venv/bin/python -m src.phase43 report --format json --output research.json
.venv/bin/python -m src.phase43 errors
.venv/bin/python -m src.phase42 slate --refresh
.venv/bin/python -m src.phase42 advanced-status
.venv/bin/python -m src.phase42 backfill 2025-26
.venv/bin/python -m src.phase42 lineups
.venv/bin/python -m src.phase42 paper --mode shadow
.venv/bin/python -m src.phase42 paper --mode individual
.venv/bin/python -m src.phase42 evaluate
.venv/bin/python -m src.phase42 simulate
.venv/bin/python -m src.phase42 test
```

`slate --refresh` uses cached evidence to make an upcoming preview. The running worker alone records scheduled final-window forecasts. `backfill` uses the public archive with a per-game validation check. Use `--kind shots`, `--kind events`, or `--kind matchups` and `--limit-games` to bound an import. `lineups` rebuilds derived stints locally. `simulate` uses an isolated store and two controlled game clocks. To refresh licensed player portraits explicitly, run `.venv/bin/python -m src.court.media discover --limit 100`. [Advanced evidence and archive schema](docs/phase42-advanced-data.md)

The full-slate worker searches two and three conditions by default. The actual-price filter defaults to +100 to +200 and requires a verified exact combined quote for the same conditions. Reported manual prices can be imported with `python -m src.phase42 import-quotes quotes.json`. The application keeps these labeled as reported. Model-implied odds and mathematical cross-game price estimates are separate fields. [Phase 4.3 operating instructions](docs/phase43-report.md)

## Phase 4 player props and paper testing

From the project directory with the virtual environment active, run the service and dashboard in separate terminals. If an earlier worker is running, use `python -m src.phase4 stop` and wait for `status` to show that it stopped before starting the upgraded worker.

```bash
python -m src.phase4 serve
python -m src.phase4 dashboard
```

The **Settings → Research archive → Phase 4** tab preserves the original technical views for saved player analyses, distributions, correlations, joint results and model validation. The redesigned dashboard presents the same evidence in its basketball navigation. The worker continues running with the dashboard closed. This is an analytical and nonmonetary paper-testing system.

### Common commands

```bash
python -m src.phase4 status
python -m src.phase4 usage
python -m src.phase4 analyze
python -m src.phase4 players
python -m src.phase4 paper --mode shadow
python -m src.phase4 evaluate
python -m src.phase4 joint-status
python -m src.phase4 benchmark --queries 1600
python -m src.phase4 simulate
python -m src.phase4 readiness
python -m src.phase4 champions
python -m src.phase4 challengers
python -m src.phase4 backup --destination backups
python -m src.phase4 test
```

Use a scheduled NBA game ID from `status` or the **Upcoming Games** tab for a local preview. The preview has no effect on official snapshots. The combination command uses a game and player from `players`, and replays the inputs as they were known when the analysis was saved. Quote the whole leg expression so the shell preserves its comparison operator.

```bash
python -m src.phase4 analyze --game "$NBA_GAME_ID"
python -m src.phase4 players --game "$NBA_GAME_ID"
python -m src.phase4 combination --game "$NBA_GAME_ID" --player "$NBA_PLAYER_ID" \
  --leg 'pts:>=:20' --leg 'reb:>:5.5' --leg 'ast:<=:7' --samples 10000
python -m src.phase4 update-markets --game "$NBA_GAME_ID"
python -m src.phase4 markets --game "$NBA_GAME_ID"
python -m src.phase4 paper --game "$NBA_GAME_ID" --mode shadow --history
```

### Statistical and market settings

- [phase4.toml](phase4.toml) controls thresholds, seed, sample size and selection and promotion gates. The joint sample uses intact historical stat lines and preserves correlations when estimating points, rebounds, assists, made threes, steals, blocks, turnovers, minutes, combinations of those statistics, double-doubles and triple-doubles. Comparisons support `>`, `>=`, `<` and `<=`. Forecasts are conditional on participation.
- The current minutes point estimate uses the Phase 3 reference until an eligible minutes champion exists. The evaluated Phase 4 minutes interval and joint model are experimental. Current research supports running the joint model in shadow, so ordinary paper selections may be empty. Historical and genuine prospective evidence must pass separate length-specific gates before deployment.
- The optional market adapter defaults to disabled. Set `[market].enabled = true` and provide `ODDS_API_KEY` in the service environment only if you already have authorized data access. Keep the key out of configuration files. [phase1.toml](phase1.toml) controls shared API limits and caching. The default five market categories use up to five credits per uncached game request in one region, with the actual debit recorded from the API. [Provider request and credit rules](https://the-odds-api.com/liveapi/guides/v4/#get-event-odds)
- `python -m src.phase4 import-markets offers.json` imports manual prices for verified game and roster identities. Add `--historical` for archive quotes. The CLI labels both as unverified for current comparison. Use an array of quote objects with `provider`, `sportsbook`, `game_id`, `player_id`, `team_id`, `opponent_id`, exact `legs` (`stat`, `operator`, `threshold`), and `decimal_odds` or `american_odds`. Supply the documented `published_at`, `source_retrieved_at` or `source_url` when available. Saved offered odds and fair model odds are displayed separately. The adapter retrieves individual quoted markets. Theoretical EV requires an exact verified actual combined quote, current timestamps and recognized settlement terms. Market-independent analysis and shadow records still work when prices are unavailable. [Provider market list](https://the-odds-api.com/sports-odds-data/betting-markets.html)

`phase4 rollback --expected-version VERSION --reason 'reason'` switches back to the previous validated joint deployment and holds automatic reapproval. Use the `python -m src.phase4` prefix. `promote` rechecks the existing evidence gates. To restore a backup into an empty directory, use `python -m src.phase2 restore ARCHIVE --destination restored-nba`. The [Phase 4 report](docs/phase4-report.md) describes the architecture, preserved artifacts, validation and operating limits.

## Phase 3 continuous learning

Use the project virtual environment and run the service and dashboard in separate terminals.

```bash
python -m src.phase3 serve
python -m streamlit run app.py
```

**Settings → Research archive → Phase 3** in Streamlit shows saved player forecasts, historical player trends, model comparisons, training activity, controls, and experimental statistical simulations. A worker started before the upgrade must be restarted to load this version. Use `python -m src.phase3 stop` to request a graceful stop.

The existing service keeps its game-aware collection windows. At 3 a.m. Central a CPU-limited worker prepares a versioned point-in-time dataset and fits candidates when sufficient verified outcomes are available. Monday runs broaden the comparison. The first day of the month uses the larger research budget. The production pointer advances only after chronological and prospective shadow evidence pass the configured gates. Forecasts retain the model version actually used. [Learning configuration](phase3.toml)

```bash
python -m src.phase3 status
python -m src.phase3 usage
python -m src.phase3 readiness
python -m src.phase3 train --force --target regression:minutes --algorithm ridge
python -m src.phase3 benchmark --academic --extensive --seconds 190
python -m src.phase3 evaluate
python -m src.phase3 versions
python -m src.phase3 champions
python -m src.phase3 challengers
python -m src.phase3 learning
python -m src.phase3 rollback regression:minutes --reason "Restore the previous stable version"
python -m src.phase3 simulate 2544 --samples 10000 --threshold pts:19.5 --threshold reb:5
python -m src.phase3 joint-benchmark --academic --samples 2000
python -m src.phase3 backup --destination backups
python -m pytest -q
```

The core models use the existing pinned dependencies. Install the optional CPU families with `python -m pip install -r requirements-phase3-optional.txt`. XGBoost and LightGBM require an OpenMP runtime on macOS. The registry reports a family as unavailable when its import or native runtime fails. [XGBoost installation](https://xgboost.readthedocs.io/en/release_3.3.0/install.html) · [LightGBM installation](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html) · [CatBoost installation](https://catboost.ai/docs/en/installation/python-installation-method-pip-install)

Stat projections and simulations are conditional on participation. The threshold explorer uses complete earlier game outcomes with coherent joint statistics and reports sample support, expected values, intervals, and over, under and push probabilities. Keep historical measurements, shadow results, and production results separate when judging a model. See the [Phase 3 implementation report](docs/phase3-report.md) for the architecture, benchmarks, actual candidate decisions, coverage limitations, and recovery instructions.

## Autonomous game-aware service

Phase 2 uses the existing saved models to generate pregame probabilities for both rosters, retain scored inputs, evaluate validated results, and prepare labeled examples. **Settings → Research archive → Autonomous Engine** preserves the technical coverage, error analysis, API usage and daily learning reports. See the [Phase 2 implementation report](docs/phase2-report.md) for architecture, measured request counts, source limitations and complete file inventory.

From the project root with the virtual environment active:

```bash
python -m src.phase2 serve
python -m streamlit run app.py
```

Run those commands in separate terminals. The service works while Streamlit is closed. It needs a running, connected machine for scheduled data collection. Use Ctrl+C or run `python -m src.phase2 stop` from another terminal to request a graceful stop.

```bash
python -m src.phase2 status
python -m src.phase2 cycle
python -m src.phase2 update
python -m src.phase2 predict
python -m src.phase2 evaluate
python -m src.phase2 reconcile
python -m src.phase2 usage
python -m src.phase2 report
python -m src.phase2 joint 2544 --target pts:20 --target reb:5 --games 20
```

`cycle` runs one due game-aware cycle. `update` requests a full data refresh. `predict`, `evaluate`, `report`, and dashboard reads use local data. The original three-hour, two-hour, one-hour, 30-minute and 10-minute refreshes and T+150 result checks are available in Detailed mode. Economy uses two pregame refreshes and starts collecting finals around T+180. Every mode saves the official forecast near T−5 using cached inputs. Configure windows, retry caps, provider budgets and cache life in [phase1.toml](phase1.toml).

The default providers require no API keys or paid credits. The frozen models support 20+ points, 5+ rebounds, and 3+ assists. Configuring a different threshold registers the historical outcome definition and disables the unsupported probability. Review missing or stale inputs in the saved snapshot. The Phase 2 workflow prepares labeled data and measures performance. The current service also integrates the Phase 3 training worker and deployment gates.

Create a local backup and restore it into a new directory. The backup command prints the actual timestamped path.

```bash
python -m src.phase2 backup --destination backups
python -m src.phase2 restore "backups/ARCHIVE_NAME_FROM_COMMAND_OUTPUT" --destination restored-nba
python -m src.phase2 --root restored-nba status
python -m pytest -q
python -m pytest -q tests/test_phase2_service.py::test_autonomous_game_lifecycle
```

Copy the printed archive path in place of the example path and use quotes when paths contain spaces. If a backup encounters an active writer, retry after the current cycle or stop the worker first. Set `pipeline.root` in the TOML to point Streamlit and future service commands at a restored store after verifying it.

## Phase 1 adaptive data pipeline

Phase 1 collects and validates regular-season games, reports, and roster changes on the `v2-adaptive-engine` branch. It prepares point-in-time features in `data/phase1/` and supplies verified box scores in the original feature format to the **Upcoming Games** view. The dashboard's **Data Status** tab shows freshness, missing games, source failures, coverage, and player history. The existing saved models still score their original feature sets.

From the project root with the pinned environment active, run a manual update and open the app.

```bash
python -m src.phase1 update
python -m streamlit run app.py
```

The original scheduler command now starts the coordinated Phase 2 service. The manual Phase 1 update command remains available on macOS and Windows.

```bash
python -m src.phase1 serve
python -m src.phase1 status
```

Edit `phase1.toml` to change the timezone, morning refresh, recovery, injury-report lookback, feature horizon, and thresholds. A manual or scheduled update holds an operating-system lock. A competing manual command exits with status 2.

Use the following commands to run only reconciliation and to enrich seeded performance and starter records for a specific season. Repeat `--enrich-season` for additional seasons. Enrichment preserves original data and records when the additional fields were first observed.

```bash
python -m src.phase1 update --jobs reconcile features quality
python -m src.phase1 update --jobs reconcile features quality --enrich-season 2024-25
python -m src.phase1 --root /path/to/local/nba-store update
python -m pytest -q
```

The pipeline tries the NBA's live schedule and box feed, uses a public NBA Stats archive for backfill and fallback, and retrieves official NBA injury-report PDFs with publication timestamps. Current roster snapshots come from the public archive. Archive availability can lag game completion. Official injury coverage is limited to publications the system can obtain, and pregame lineups require a verified, authorized source. Coverage and issues are reported in `data/phase1/quality.json` and `data/phase1/pipeline.log`. The CLI returns status 1 for a failed job and prints the outcome of every job, including partial runs that used a fallback.

If an update fails, check the latest job and source issue in **Data Status**. Retry after connectivity returns or a provider cooldown expires. For repeated issues, inspect the URL, response, and validation message in `pipeline.log`. A blocked or incomplete source leaves earlier validated records available. The checked-in operational cache supports offline dashboard use. Persist or back up `data/phase1/` separately if you need to retain locally collected injury snapshots and feature history.

The autonomous service uses these snapshots and outcomes for prospective forecasts and evaluation. Phase 3 can evaluate projected minutes and richer feature schemas with chronological validation. Later correlation and paper-testing work can use joint outcomes preserved per player-game. See the [Phase 1 data reference](docs/phase1-data.md) and [implementation and verification report](docs/phase1-report.md).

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
2. Run the Phase 1 scheduler or use **Run data update** in **Data Status** to refresh data. **Refresh NBA Data** also remains available for the original operational cache. The dashboard starts from local snapshots and displays their retrieval times, the latest verified box-score date, and any known missing completed games. A failed refresh retains the previously successful copies.
3. Choose a matchup, switch to either team, and search for a player. **Generate Predictions** runs the validation-selected pipeline for each target by default. Select a different model or check **Compare available algorithms** to see other compatible fitted pipelines. The probabilities show the player's historical hit rate beside the model estimate.
4. **Generate Team Predictions** scores the selected roster. Enable **Include both teams** for the full matchup, sort by any probability column, and download the CSV. Roster members without NBA history remain listed with unavailable forecasts. Players with limited or older history are flagged.
5. **Save pregame prediction** records the generation time, NBA game and player IDs, matchup, model file hashes, probabilities, and statistical cutoff in local SQLite. Newly saved forecasts also retain the model input row and its fingerprint. **Saved pregame forecasts** compares those entries with verified box scores when available. A missing appearance remains unresolved.

### Data sources and offline demonstration

The NBA CDN schedule feed returned HTTP 403 in this environment. The app uses the NBA's public team profile pages, which expose regular-season schedules, game IDs, scheduled UTC tipoff, game status, arenas, and current roster snapshots. Dates and labels convert through `America/Chicago`. Game listings exclude games that have started, are past scheduled tipoff, or are marked postponed or canceled. Ages and timestamps identify the last verified snapshot during an outage. [NBA team directory](https://www.nba.com/teams) · [November 30 daily schedule](https://www.nba.com/games?date=2026-11-30)

For the legacy operational cache, the primary statistics source is the 2026–27 Hugging Face season file. A public archive of NBA Stats fills an entirely missing game only if the NBA schedule marks the game final and both archived team point totals match the official final scores. Stable NBA game and player IDs are used throughout. Original research files remain in `data/raw/` and `data/processed/`. [Hugging Face source](https://huggingface.co/datasets/cbratkovics/nba-game-logs) · [NBA Stats archive data dictionary](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md)

The included cache was fetched November 29, 2026. It contains 30 current roster snapshots, 1,226 regular-season matchups with defined teams and tipoffs from October 20, 2026 to April 11, 2027, and 6,368 completed 2026–27 player appearances through November 28. It includes all seven November 30 matchups. For an offline demo, retain the project’s `data/operational/`, `data/processed/`, and `models/` folders, launch locally, and use the cached November 30 slate. Use an earlier completed game in **Player Prediction** for a labeled historical backtest after tipoff. See the [cache provenance](data/operational/README.md).

Player availability and injury status are not verified by this model. Roster snapshots can lag transactions. If a roster snapshot is unavailable, the app labels its fallback as last-known affiliations. The forecast uses player appearances from dates before both generation and tipoff. This date-granular cutoff omits today's box scores, including any games completed earlier today. Model rest derives from the last recorded player appearance. Estimated schedule-based rest is shown separately if an intervening team game could affect the forecast. Cached schedule and roster changes may be unavailable during outages.

## 2026–27 external validation

Open **External Validation** and click **Run frozen-model evaluation** to score the completed 2026–27 games in the current local cache. The evaluation uses the saved models and the historical ten-game hit-rate baseline. It uses game statistics from strictly earlier player appearances and opponent game dates. The [permanent 2026–27 snapshot](results/tables/external_validation_2026-27.csv) contains six target-by-method rows for 6,368 player appearances across 286 games from October 20 to November 28, 2026. It includes accuracy, F1, ROC-AUC, and Brier score at full precision. The [2025–26 holdout evaluation](results/tables/test_results.csv) is stored separately. The dashboard may show newer external metrics if the operational cache is refreshed.

## Data and chronology

The pinned Hugging Face release supplied **130,414 usable appearances**, **1,027 players**, and **6,143 games**. The audit found zero raw missing cells, duplicates, or invalid rows. The source excludes players who did not participate and documents seven missing 2024–25 games. [Schema and acquisition details](data/DATASET.md) · [Original source](https://huggingface.co/datasets/cbratkovics/nba-game-logs)

Training uses 2021–22 through 2023–24 (77,608 rows), selection uses 2024–25 (26,158), and held-out evaluation uses 2025–26 (26,648). Past player statistics are shifted before rolling or expanding. A strict earlier-date join excludes same-day games from the opponent-defense proxy. Windows follow player IDs across seasons and trades, while season averages reset. Imputers, scalers, and opponent encoders are fitted on the training years. Later splits can use box scores from games already completed by their prediction date.

Pregame inputs include previous-game statistics, rolling averages and standard deviations, threshold hit rates, season-to-date averages, minutes, shooting activity, rest, and venue. The opponent-defense proxy averages points allowed across up to ten prior dates. Means and hit rates require one appearance, and standard deviations require two. The pipeline imputes missing numeric values with training medians and keeps missingness indicators. With zero history, the empirical baseline uses training prevalence and the average baseline uses the training mean. [Feature implementation](src/feature_engineering.py)

## Models and results

Logistic regression estimates a weighted score. A decision tree splits observations into groups, a random forest averages many trees, and histogram gradient boosting builds small trees sequentially. The multilayer perceptron transforms features through learned hidden layers. The baselines use the training majority, a recent historical average, or a recent empirical hit rate. Validation ROC-AUC determines the selected configuration, with Brier score used for exact ties. Logistic regression and the MLP use standardized numeric features. The common algorithm comparison uses ten-game contextual inputs. Controlled validation runs vary the rolling window across 3, 5, and 10 games or add player history and matchup context in stages. The selected pipelines retain their original training fit for the holdout. [Model configurations](src/train_models.py) · [Lookback results](results/tables/lookback_comparison.csv) · [Feature-group results](results/tables/feature_comparison.csv)

- **20+ points** — Five-game contextual histogram boosting. Test accuracy **88.04%**, F1 **0.539**, ROC-AUC **0.884**, Brier **0.087**.
- **5+ rebounds** — Ten-game player-history MLP. Test accuracy **75.85%**, F1 **0.640**, ROC-AUC **0.818**, Brier **0.164**.
- **3+ assists** — Ten-game contextual histogram boosting. Test accuracy **77.84%**, F1 **0.685**, ROC-AUC **0.842**, Brier **0.154**.

The fixed 0.5 cutoff defines classification metrics. ROC-AUC measures ranking, average precision summarizes the precision–recall curve, and Brier score and log loss assess probability errors. Relative to the empirical hit rate, paired accuracy gains were **0.72**, **1.81**, and **1.59 percentage points**. The 95% intervals from 1,500 date-cluster resamples were [0.47, 0.97], [1.42, 2.20], and [1.25, 1.94] percentage points. The selected models had lower Brier scores, and the historical hit rate had higher F1 at 0.5 on all three targets. The bootstrap samples 164 test dates as whole clusters using seed 42. It preserves within-date dependence and may miss dependence across dates from recurring players and teams. Reliability plots compare observed hit rates with mean predictions in ten probability bins. Permutation importance uses 4,000 validation appearances and five shuffles per feature. [All metrics](results/tables/test_results.csv) · [Bootstrap results](results/tables/bootstrap_results.csv) · [Feature importance](results/tables/feature_importance.csv) · [Reliability plots](results/figures/calibration_curves.png)

Probabilities assume the player participates. Injuries, lineups, coaching decisions, future rosters, and changes in expected minutes are unobserved. Further work could use timestamped pregame information and multiple held-out seasons to assess model drift and evaluate classification cutoffs for different error costs.

## Project layout

- `data/raw/` contains the five original files and the checksum manifest. `data/processed/` holds the cleaned games and pregame features.
- `src/` contains acquisition, cleaning, EDA, feature engineering, training, evaluation, visualization, and single-game prediction.
- `models/` contains fitted pipelines by target and family, plus the three validation-selected models and metadata.
- `results/` contains CSV summaries, holdout predictions, and PNG figures.
- `notebooks/` contains explanatory EDA.
- `tests/` covers cleaning, leakage, time boundaries, baseline behavior, model serialization, and both real-model dashboard prediction modes.

References include the NBA game-log source and the peer-reviewed scikit-learn description. [Dataset card](https://huggingface.co/datasets/cbratkovics/nba-game-logs) · [Scikit-learn paper](https://jmlr.org/papers/v12/pedregosa11a.html) · [Upstream box-score dataset](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) · [Bootstrap reference](https://doi.org/10.1201/9780429246593)
