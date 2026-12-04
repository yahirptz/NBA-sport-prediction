# Phase 3 implementation and verification

**Branch** `v3-continuous-learning` from Phase 2 commit `4de1dfa`  
**Verification** December 4, 2026 · Central Time

## What shipped

The service reads verified games, evaluates saved pregame forecasts, creates point-in-time training examples, and runs a separate local training process on its existing calendar. It fits point classifiers and conditional outcome regressors, compares calibrated and raw probabilities, records all candidate outcomes, and keeps historical benchmarks separate from promotion evidence. The same worker reviews saved shadow forecasts and publishes a qualifying champion atomically. It checks the health and prospective drift of active models and can restore the previous healthy version.

The application retains its Phase 1 and Phase 2 entry points. The Phase 3 dashboard adds player forecasts, historical trends, model performance, learning activity, training controls, and an experimental distribution and simulation explorer. Regression estimates and their versioned prediction intervals are stored beside pregame forecast evidence. Candidate values carry the shadow role. The classifier ledger preserves the official version, feature order, raw and calibrated probabilities, cutoff, publication timing, and eventual verified outcome.

## Architecture and timing

```mermaid
flowchart LR
  A[Game-aware service] --> B[Existing budgeted Phase 1 collector]
  B --> C[(Verified Parquet results and report snapshots)]
  C --> D[Pregame inference]
  D --> E[(Prospective forecasts and shadow ledger)]
  C --> F[Postgame evaluation]
  E --> F
  F --> G[Versioned labels]
  C --> H[Local nightly training worker]
  G --> H
  H --> I[Chronological fit, calibration, validation and holdout]
  I --> J[(Immutable model artifacts and evidence)]
  E --> K[Prospective gate and drift monitoring]
  J --> K
  K --> L[(Atomic champion pointers)]
  L --> D
  J --> M[Streamlit and local CLI]
  E --> M
  C --> N[Experimental joint simulator]
  N --> M
```

- Every completed game follows the original validation and ledger update path. The daily worker becomes due at **3 a.m. Central**. It can catch up after a restart and defers launch when a pregame job is imminent. A new nightly fit requires at least one new verified game and 20 played appearances. With insufficient outcomes it still reviews available shadow evidence and records the skip.
- Monday expands model, feature and lookback searches. The first day of the month runs the larger suite, including training window and optional algorithm experiments if the budget allows. The defaults are two CPU threads and wall-time limits of 240 seconds nightly, 900 seconds weekly and 1,500 seconds monthly. The worker owns a separate lock and runs at reduced priority on supported macOS/Linux systems.
- Morning, T−180, T−120, T−60, T−30, T−10, cached T−5 and postgame API windows continue through the Phase 2 scheduler. Training, calibration, simulated distributions, drift and local inference use disk data. They require no provider requests or paid API credits. The additional native model packages are optional.
- Training manifests capture source commit IDs, dataset hash, chronological boundaries, seed, feature schema and order, preprocessing, algorithm parameters, calibration, duration and software versions. Reconstructed operational feature rows are cached by their immutable pregame inputs and observed revisions. Statistical labels and box-score corrections remain versioned independently.

A service launched on the preceding branch was running during verification. Its API activity and records were preserved. Restart that service to activate Phase 3 on the production schedule. Deployment on another machine requires a persistent local volume, the same pinned environment, and one write-capable game service per data directory.

## Models, eligibility and temporal validation

The classification registry includes logistic regression, decision trees, random forest, gradient boosting, histogram gradient boosting, MLP, Extra Trees, voting ensembles, XGBoost, LightGBM and CatBoost. Regression includes Ridge, regression trees, random forest, gradient boosting, histogram gradient boosting, MLP, Extra Trees, ensembles, quantile regression and the three native boosters. Each native family is tested on import and can be skipped when its runtime is unavailable.

The target registry and experimental distribution support points, rebounds, assists, threes, steals, blocks, turnovers, minutes, field-goal attempts, free-throw attempts, points plus rebounds, points plus assists, rebounds plus assists, PRA, steals plus blocks, double-doubles and triple-doubles. Exact production projections require a compatible deployed regression artifact. Validated regression candidates are visible with their historical or shadow status. All estimates are conditional on participation. The current verified roster and report evidence supplies the availability status. The system has no fitted participation probability or unconditional scoring model because genuine timestamped availability and participation labels are too sparse.

Quantile artifacts label their point estimates as medians. The training feature builder separates legacy reconstructed and genuinely captured examples. Only completed, verified actual outcomes create labels. Legacy input uses earlier dates and a conservative overnight boundary. Revision selection honors publication and observation cutoffs. For novel deployments, the earliest model-selection date is October 20, 2026. Recent training uses a rolling 24-calendar-day selection and test region plus seven preceding observation dates reserved for calibration. The original academic holdout remains a fixed historical benchmark. Recent stored results first enter the untouched evaluation periods and become eligible for fitting as the boundary advances.

Projected minutes use prior playing time, recent trend, season history, workload, rest and matchup features. Downstream training computes minutes by chronological out-of-fold prediction. Current-game minutes never serve as a pregame predictor. Injury, teammate and lineup configurations require enough timestamped observations in fitting and validation. Missing status stays missing. Latest injuries and lineups are supplementary context even with injury-free fallback models.

## Deployment, shadow evidence and rollback

The historical gate compares paired outcomes on at least 300 observations and 10 game dates by default, with 97% paired coverage and a game-date bootstrap. Meaningful improvement is at least .002 Brier or .10 MAE. It also limits deterioration in log loss, ECE, AUC and RMSE, checks covered regression intervals, and checks runtime schema and resource limits. Calibration compares raw, sigmoid and isotonic probabilities on a distinct chronological selection block. Regression uses calibration residuals for conditional intervals. The final holdout evaluates the chosen recipe independently.

The default configuration requires 150 prospective shadow observations on at least five game dates, paired to the applicable production champion or recorded baseline. Shadow timestamps must precede actual or scheduled tipoff and all outcomes must follow it. A promotion writes an audited pointer to an immutable artifact that has passed its digest, ordered inputs and deterministic smoke test. The prior version stays available. Runtime failures trigger fallback and rollback, and sustained degradation requires separate adequately supported prospective windows. The policy can also compare changes in bias, coverage, missingness and input distributions. Suspected drift and recurring error cohorts are observations, with eligible cohorts generating bounded experiments in broader scheduled runs.

The current production classification references are the preserved academic points histogram booster, rebounds MLP, and assists histogram booster. The live ledger held zero pregame snapshots and zero evaluations at the audit, so no new champion passed the prospective gate. The real local candidate registry contains five fitted artifacts. The following runs used the same stored verification snapshot:

- Ridge minutes cleared the historical gate. It scored **4.773 MAE versus 5.112** for the recent-history reference on **1,788 paired appearances across 11 dates**. The game-date bootstrap interval for MAE improvement was **0.222 to 0.452**. On the later untouched test, MAE was **4.435**, RMSE **5.701**, with **82.5%** coverage for an 80% interval across **1,911** appearances. The approximate 10.0-second manual workflow included dataset preparation, fit and registration. Fitting itself took about 0.41 seconds. This artifact is eligible for shadow evaluation and awaits sufficient prospective outcomes. Its version begins `8650e700ef27`.
- HistGradientBoosting points, rebounds and assists regression improved paired validation MAE by **0.0803**, **0.0257** and **0.0003**. Each fell short of the .10 minimum. The points classifier improved Brier by **.00046**. It fell short of .002 and its game-date interval did not establish improvement. The four-candidate workflow took **17.7 seconds**. These candidates remain recorded as rejected or awaiting evidence according to their gates.

## Historical benchmark

The final benchmark used the preserved **130,414 appearances across 6,143 games**, CPU training capped at two threads and 12,000 fit observations per experiment. The fixed 2025–26 holdout contained **26,648** appearances. The comparison evaluated **36 experiments**, skipped four sparse context experiments, and took **61.9 seconds** after feature construction. The full machine-readable output is in `data/phase1/phase3/benchmarks/historical.json`.

- **20+ points classification.** Frozen Brier was **.087162**. Extra Trees achieved **.087019**, XGBoost **.087040**, projected-minutes HistGradientBoosting **.087036**, LightGBM **.087323**, CatBoost **.087313**, and MLP **.097568**. These differences did not establish a production promotion. The points histogram comparison using windows 3/5/10 scored **.087567** and windows 15/20/30 **.087078**. The matchup and workload ablations scored **.087325** and **.087220**. The three-season, two-season and 365-day recency-weighted experiments scored **.087275**, **.087600** and **.087539**. They were distinct experiments with the same fixed holdout.
- **5+ rebounds and 3+ assists classification.** Expanded HistGradientBoosting scored **.164330** and **.153942** in the better reported lookback configurations. The frozen references scored **.164090** and **.153693**. The existing references therefore remain the stronger benchmark for these comparisons.
- **Projected minutes.** On the 2025–26 holdout Ridge achieved **4.908 MAE**, **6.401 RMSE**, **3.909 median absolute error**, **+0.051 minute bias**, and **80.4%** coverage for an 80% interval. The weighted-history baseline MAE was **4.997**. The histogram minutes model achieved **4.969 MAE**. The operating candidate gate uses separate current-season evidence.
- **Exact outcomes.** Projected-minutes points regression scored **4.631 MAE**. Rebounds and assists models scored **1.926** and **1.363**. Their weighted averages scored **4.630**, **1.922** and **1.358** respectively. Further runs covered threes, steals, blocks, turnovers, attempts and PRA. Regression reports retain MAE, RMSE, median error, bias, R², coverage and comparison baselines.
- **Calibration.** The XGBoost points recipe selected sigmoid calibration with held-out Brier **.087040**, log loss **.285466** and ECE **.00768**. The same raw model scored **.087234**, **.287612** and **.01437**. Other candidates retained raw, sigmoid or isotonic predictions by the disjoint validation gate. Read the benchmark JSON for reliability bins, sample sizes and calibration slope/intercept.
- **Coverage.** The advanced-stat, injury, teammate and lineup ablations lacked sufficient point-in-time support in the historical fit and validation data and were skipped. Current storage contains more reports and actual starters than were available to those old pregame cutoffs.

A separate 8-second-budget academic benchmark completed end to end in **10.44 seconds** and measured a maximum resident set size of **1,669 MiB** on this Apple Silicon environment. The timing includes startup and feature construction. This was a short profile, so it does not establish a maximum for all monthly configurations.

## Custom thresholds and joint simulation

The experimental model samples complete earlier box vectors with learned historical weights. The conditional donor model keeps shared variation in minutes and player statistics, preserves shooting relationships and exactly calculates derived categories. It supports greater than, greater than or equal, less than and less than or equal, with explicit integer push mass and monotone probabilities. Reported uncertainty includes sample and effective-donor counts and conditional interval width. It does not estimate the chance of participation or guarantee player outcomes.

The historical joint benchmark scored **1,970 of 2,000 sampled records** across 164 game dates, for **98.5%** coverage. Conditioned, empirical joint and independence-reference Brier scores were:

- Points ≥20 and rebounds ≥5 · **.06417 / .06504 / .06449**.
- Points ≥25 and assists ≥5 · **.02745 / .02789 / .02752**.
- Points ≥20, rebounds ≥5, assists ≥3 · **.05051 / .05086 / .05067**.
- Threes ≥3 and points ≥20 · **.06497 / .06609 / .06739**.

The paired day-bootstrap difference versus independence for threes and points was **−.00413 to −.00093**. The other three intervals included zero. Independence scored better on log loss for the first three events, so the evidence is mixed. On standalone custom thresholds, Brier was **.09070** for points >19.5, **.05007** for points ≥25, **.09126** for rebounds >7.5, **.09939** for assists <4.5, **.11928** for threes ≥3, and **.05345** for PRA >34.5. The joint simulator's 80% minutes interval covered **71.5%**, below its intended coverage. The separate Ridge minutes model had stronger coverage.

This is a research foundation for Phase 4. The joint estimator still needs prospective validation, sample-size checks and reliability work before any Phase 4 market analysis.

## Verification, data and operational limits

- Phase 1 and Phase 2 started from **100 passing baseline tests**. The existing autonomous test reconfirmed schedule discovery, pregame saving, locking, final ingestion, evaluation, corrections and training examples. This phase fixed timestamp-alignment hazards when filtering empty prospective inputs, kept verified long-run operational outcomes available for training, and added a final-window fallback guard so extra inference yields to the original forecasts near the deadline.
- The Phase 3 deterministic simulation used real sklearn fitting and the actual service/ledger paths over multiple game dates. It trained after verified finals, rejected a weaker model, promoted a qualifying version, captured that version on a later pregame forecast, preserved earlier predictions, and rolled back a corrupted artifact. The mandatory-shadow variant earned evidence on two simulated dates under reduced sample thresholds. Those records are isolated from production.
- The standard environment completed **137 passing tests** with three optional-native skips. With the native packages and OpenMP available in an isolated temporary environment, **all 140 tests passed**. A real CLI smoke test started the upgraded service against a restored copy, spawned a scheduled local process, recorded its insufficient-new-data skip, and stopped cleanly. It made zero outbound provider requests.
- A read-only December 4 Philadelphia–Atlanta dry run used current cached inputs for both teams. It scored 81 frozen threshold forecasts and 27 Ridge minutes shadow projections for 27 of 35 roster entries in about 2.7 seconds. No prospective ledger records were added by that check.
- The local data quality snapshot contained **6,475 completed games**, **138,473 played appearances**, **12,950 team-game records** and **1,091 players** through December 3. It had **24 injury-report publications**, **729 matched player report rows**, submitted pregame reports for four games, and actual starters for **6,474 games**. There were zero eligible pregame lineup snapshots in this store. Availability and injury-aware behavior can improve as timestamped evidence accumulates.
- The prior public archive and injury feeds are unchanged. Direct NBA CDN access returned HTTP 403 in the prior limited live probe, so the archive can delay proof of finals. Phase 3 benchmarks, tests, real local training, and statistical simulations sent no NBA API requests. Live operation over a complete real game remains unverified for Phase 3. Windows execution was not run. Apple Silicon CPU-only fitting was exercised for XGBoost 3.4.1, LightGBM 4.7.0 and CatBoost 1.2.10 in a temporary environment with the existing local OpenMP runtime. [XGBoost installation](https://xgboost.readthedocs.io/en/release_3.3.0/install.html) · [LightGBM installation](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html) · [CatBoost installation](https://catboost.ai/docs/en/installation/python-installation-method-pip-install)
- The local Phase 2 store was backed up before changes. A separate backup and restore check reloaded all five Phase 3 candidates and verified their artifact and smoke-sample digests. The original studies, trained model bundles and tracked academic files were preserved. Thirty-three existing operational cache files were modified by activity outside this implementation during the session. Those edits were preserved.

## Run and inspect

With the project virtual environment active, run the service and dashboard in separate terminals:

```bash
python -m src.phase3 serve
python -m streamlit run app.py
```

```bash
python -m src.phase3 stop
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

Restore to a separate directory with `python -m src.phase2 restore "backups/ARCHIVE_NAME_FROM_COMMAND_OUTPUT" --destination restored-nba`. Inspect it with `python -m src.phase3 --root restored-nba status`. Backups refuse concurrent training or deployment mutations. A failed optional import leaves core algorithms available. Use `readiness` and `learning` to inspect skips, queued or interrupted workers, budget limits, and individual candidate results before retrying a manual run.

## File inventory

New package files under `src/phase3/` are `__init__.py`, `__main__.py`, `config.py`, `dashboard.py`, `dataset.py`, `deployment.py`, `distribution.py`, `evidence.py`, `inference.py`, `jobs.py`, `learning.py`, and `training.py`. New top-level files are `phase3.toml` and `requirements-phase3-optional.txt`. The new test files are `tests/test_phase3_dashboard.py`, `tests/test_phase3_deployment.py`, `tests/test_phase3_distribution.py`, `tests/test_phase3_lifecycle.py`, and `tests/test_phase3_training.py`. This implementation report is new.

The modified tracked project files are `README.md`, `app.py`, and `src/phase2/__main__.py`, `backup.py`, `config.py`, `ledger.py`, `service.py`, and `targets.py`. Model artifacts, dataset manifests, comparison files and benchmark reports are under the existing ignored local data root.
