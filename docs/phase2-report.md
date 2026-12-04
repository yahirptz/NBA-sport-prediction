# Phase 2 implementation and verification

**Branch** `v2-game-aware-predictions`  
**Baseline** `8141bb4` on `v2-adaptive-engine`  
**Verification** December 3, 2026 · America/Chicago

## Summary

The audit verified the original academic Parquet, model bundles, research tests and reports, and the Phase 1 schedules, roster snapshots, source archives, point-in-time features, ingestion, validation and scheduler. The Phase 1 baseline passed all 63 existing tests. The original models, academic data, results, figures and previously collected local datasets were preserved.

Phase 1 improvements centralize source requests, enforce per-provider limits, reuse cached responses, batch league-wide refreshes, and schedule provider calls around games. Phase 2 adds autonomous two-roster forecasts, immutable prospective evidence, official pregame snapshots, correction-aware evaluation, calibration and error reports, and versioned training examples. A local worker performs these steps with Streamlit closed. The database records missed, postponed and canceled games, and stores explicit eligibility decisions and partial source coverage.

## Architecture

```mermaid
flowchart LR
  A[Game-aware service] --> B[Phase 1 collection and validation]
  B --> C[Budgeted HTTP collector]
  C --> D[NBA and public archives]
  B --> E[(Existing Parquet commits)]
  C --> F[(API usage ledger)]
  A --> G[Cached roster and frozen-model inference]
  E --> G
  G --> H[(Prediction and outcome ledger)]
  E --> I[Correction-aware evaluation]
  H --> I
  I --> H
  I --> J[Reports and versioned labeled examples]
  A --> K[(Scheduler checkpoints)]
  E --> L[Streamlit Autonomous Engine]
  H --> L
  F --> L
  J --> L
```

Parquet remains the store for source facts and feature snapshots. SQLite provides atomic metadata and unique keys without requiring a server. The local directory contains `predictions.sqlite3`, `scheduler.sqlite3`, and `api-usage.sqlite3`. The prediction ledger separates games, schedule observations, payloads, coverage, snapshot references, target probabilities and outcome revisions. Unchanged inputs reuse an immutable payload. Window references still record which scheduled actions ran. A prediction stores its ordered feature values, schema, classification cutoff, model hash, actual creation timestamp, data cutoff, scheduled time, and source freshness. Observed actual tipoff is captured only if available from the source. The original manual forecast history remains separate.

The service uses the same OS writer lock as Phase 1 and a second worker lock for single-instance background execution. A restart reads committed jobs and outcomes. If the official cutoff has passed, a prospective final is marked missed. A known postponement or a newly observed tipoff permits a new schedule when the game is still verifiably pregame. An already locked official prediction is preserved; a later status or official stat correction cannot change the original probability. A final box revision adds new evaluation rows without erasing prior results.

## Scheduling and requests

Defaults are in `phase1.toml`. Internally all timestamps carry UTC offsets. The schedule and display use America/Chicago, including date boundaries and daylight saving transitions. A local check runs every 10 seconds and only due jobs request data. Recovery considers games from the first service day within a rolling seven-day horizon. The scheduler displays the next 48 hours of windows.

- **8 a.m. Central** updates the league schedule. Up to three morning attempts are allowed, 60 minutes apart. Recent validated finals are reviewed for corrections using the existing five-day policy and 12-hour cooldown. Uncollected games can re-enter collection when the morning schedule confirms a final.
- **T−180 minutes** refreshes rosters and official injury reports and records initial model forecasts. **T−120** refreshes injury and availability. **T−60** refreshes reports and recomputes matchup context from the cached box scores. **T−30** checks injury and lineup feeds. **T−10** runs the last scheduled schedule, injury and lineup requests.
- **T−5** saves the official forecast using cached data. The permitted default window is one minute, ending four minutes before scheduled tipoff. Tipoff closes the game for prospective predictions. A network guard avoids launching collection just before a final-only window.
- **T+150** begins status verification, using actual tipoff if supplied. Checks retry every 20 minutes, up to eight game-scoped attempts. Aggregate status can be fetched once for several games. Final box scores are collected only after final status. Stored finals stop routine game polling and can be checked by reconciliation later.

Compatible stage calls share per-update archive reads, short TTL caches and response reuse. The default TTL is 120 seconds for NBA CDN and archive data, 90 seconds for injury data, 300 seconds for NBA web pages, and 3,600 seconds for Hugging Face. Specific URL prefixes can override these settings. Same-window requests preserve the original retrieval timestamp on cache hits. Transport records include successes, failures, retries, redirects, cache hits, duplicate requests prevented, batching estimates, requested credits and any actual credits or remaining quota reported by providers.

The default daily/monthly request caps are 150/3,000 for NBA CDN, 250/5,000 for the NBA archive, 150/3,500 for official injury data, 100/1,500 for NBA web and 30/250 for Hugging Face. Every active provider has an estimated unit cost of zero. Optional paid integrations can configure separate credit caps, endpoint prices and credit/quota response headers. Set price estimates to a conservative charge when the provider does not quote cost in advance. The default warnings are 50%, 75%, 90% and 100%. Optional traffic is deferred at 90%. Hard limits block additional calls while local forecasts and evaluation continue. Rate-limit and authorization cooldowns persist across restarts. Logs omit credentials and query strings.

### Estimated and measured outbound traffic

- The former interval schedule created up to about **200 daily calls before PDFs or retries** in a healthy one-endpoint scenario. This estimate combines 144 ten-minute schedule checks, 48 thirty-minute injury-index checks and eight requests for four roster/identity refreshes. The default failed CDN plus archive fallback could add up to another 144 schedule attempts. These are estimates from configuration. Phase 1 did not persist request telemetry.
- A quiet day normally uses one schedule check, with a second attempt if a cold CDN fallback is needed. A recent or unresolved slate can also trigger morning reconciliation. An eight-game simultaneous slate using the archive has roughly **14 ordinary requests before PDF downloads, refusals or retries**, based on five shared injury-index reads, two roster/identity reads, three schedule reads, and four archive box/identity/status files. These are estimates. Staggered games, available direct box endpoints, overtime and publisher timing change the count.
- The capped live smoke test sent **four requests**, received **three successes and one failure**, and reused the cached archive for a fifth logical lookup. It charged **zero estimated credits**. Providers sent no actual-credit metadata. No paid accounts or credentials were used.

## Data sources and coverage

- The direct NBA CDN schedule returned HTTP 403 in the limited Phase 2 check. The public schedule archive returned HTTP 200. The NBA archive also provides team and player logs, identities, rosters and postgame participation. Phase 1 verified those files through live ingestion and replay. The archive supplies final evidence when the preferred feed is blocked and may lag the end of games. Both providers require no key or billable credits. [NBA CDN schedule](https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json) · [NBA Stats archive schema](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md)
- The public NBA injury index and the December 3 4:30 p.m. Eastern PDF both returned HTTP 200 in the Phase 2 probe. No API key or credits are required. The engine preserves publications, distinguishes uncertain or unknown status from availability, and excludes confirmed unavailable players from the scored roster snapshot. [NBA injury index](https://www.nba.com/players/injury-report) · [Verified PDF](https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-03_04_30PM.pdf)
- The original Hugging Face files remain pinned and verified locally. The public Hugging Face endpoint returned HTTP 200 in Phase 1. The automatic Phase 2 worker does not need to redownload them. The explicit legacy operational refresh and academic downloader share the same request budget if a download is needed. [Hugging Face data](https://huggingface.co/datasets/cbratkovics/nba-game-logs)
- The authorized optional pregame-lineup interface is present. No usable confirmed-lineup provider was configured. Actual starters are available as historical role evidence. The local prediction path works with missing lineup evidence. Direct results and most actual tipoff times remain dependent on the upstream source.

The verified local dataset currently contains **6,472 finals through December 2, 2026**, **138,408 player appearances**, **12,944 team-game records**, **1,089 players** and rosters for **30 teams**. It includes 322 current-season finals. Historical game `0022300810` still uses the original player record because an archive replacement lacked a stat line for a reported participant. At the stored snapshot the source listed 904 future assigned matches, and the store contained 24 official injury publications and actual starters for 6,471 games. There were zero missing finals in that schedule snapshot. Phase 2 verification preserved those counts and all earlier injury snapshots.

## Predictions, evaluation and learning

The automatic service uses the frozen 20+ points histogram boosting model, 5+ rebounds MLP and 3+ assists histogram boosting model. Their artifact hashes are recorded in each prediction and in the learning report.

- Points · `a558aa82f987117ec2a7e48d32896a19f1a247271f2ec0348519659a769e90b2`
- Rebounds · `9d7d2d2e3db6c459cc0020c3568d6af2e1afb6908962167d9eed15cf36525e5e`
- Assists · `075882b24c377098189be7b83bf342dce30138547ea90f796dcab879aac5e926`

The academic artifacts record their training and selection data boundaries. They do not contain a verified wall-clock training timestamp. The model scores only the original ordered columns with `academic-1` schema. It retains availability, roster, workload, recent start history and other Phase 1 evidence separately. Rookies lacking appearances, conflicting affiliations, missing model features and late or absent sources are recorded or flagged. Unsupported configured targets preserve their outcome definition without probabilities.

Each final or corrected outcome joins the saved player and game IDs, uses actual results as labels, and complements the saved baselines (training majority, recent historical mean and recent observed hit rate where supported). Nonparticipants are void and missing records remain unresolved. Model and baseline metrics include accuracy, precision, recall, F1, ROC-AUC, Brier, log loss, prevalence and confusion counts. Reports separate target, threshold, model version, stage and date range. Calibration measures mean prediction versus observed frequency with sample counts. Error analysis groups observed associations and qualifies directional findings with game-level intervals.

The worker publishes dated daily reports, prospective training Parquet versions and manifests. A new official correction updates the latest training label while retaining the original prediction and the preceding evaluation. Historical joint-outcome queries use statistics from the same player-game. Run `python -m src.phase2 joint 2544 --target pts:20 --target reb:5 --games 20` for observed joint hit rates. The registry can record candidate artifacts, training manifests, chronological comparisons and explicit promotion or rollback recommendations. The Phase 2 service always loads the frozen original model path. No weights were trained, recalibrated or replaced.

## Running and recovery

From the repository root with the environment from the README active:

```bash
python -m src.phase2 serve
python -m streamlit run app.py
python -m src.phase2 stop
python -m src.phase2 status
python -m src.phase2 cycle
python -m src.phase2 update
python -m src.phase2 predict
python -m src.phase2 evaluate
python -m src.phase2 reconcile
python -m src.phase2 usage
python -m src.phase2 report
```

The first two commands run in separate terminals. A stopped, sleeping or disconnected computer can miss a forecast window. Use the status, API usage and report commands to check coverage and failures. The CLI accepts `--config` and `--root` before the command. No environment variables are required for the bundled data providers. API keys for any future custom integration belong in environment or secret-manager configuration. Backups are local and can be copied to a separate drive.

```bash
python -m src.phase2 backup --destination backups
python -m src.phase2 restore 'backups/ARCHIVE_NAME_FROM_COMMAND_OUTPUT' --destination restored-nba
python -m src.phase2 --root restored-nba status
```

The backup contains Parquet batches, raw snapshots and usage checkpoints, transactional SQLite copies, feature history, versioned reports and labels, plus available legacy forecast and academic model metadata. It skips temporary files and worker locks. Restoring verifies each file's digest and size and requires a new destination. Keep the original store until the restored one is verified.

## Testing and limitations

The full suite passed **100 tests** in 14.43 seconds, including the 63 Phase 1 and academic baseline tests. The single joblib warning concerned unavailable physical-core discovery in the sandbox. Python compilation and the final Git whitespace check also passed.

`tests/test_phase2_service.py::test_autonomous_game_lifecycle` ran a full fixture-based game with the real frozen models and an injected clock. The scheduler discovered the game, produced initial forecasts on both rosters, reacted to the injury update, saved the cached-only final snapshot, and locked it at tipoff. It waited for a verified final, then evaluated the saved forecasts, kept nonparticipation void, computed Brier error, produced training examples, and applied a later morning correction. It wrote only to a temporary simulation ledger. The real source probe verified the collector, and a separate real cached-data inference check scored 87 targets for 29 players across both teams without saving forecasts.

A macOS CLI smoke test created a checksum-verified backup of the existing store, restored it into a separate directory, started a service process against the restored data, read its running status, and requested a graceful stop. The process exited successfully. Dashboard AppTests opened every autonomous panel and rendered a saved probability and an excluded player without a provider request.

Automatic forecasts, evaluations and training-label preparation are verified in the simulation using the production code paths. Genuine pregame inference was also exercised on observed cached data. The verification did not wait for a real game to complete and produce a prospective scorecard. Windows runtime and continuous long-horizon live operation remain unverified. Collect prospective volume before comparing accuracy or trusting small calibration or error cohorts. Phase 3 should evaluate projected minutes and richer inputs with temporal splits and controlled promotion criteria, including adequate injury and lineup coverage and reproducible holdouts.

## File inventory

**New application files**

- `src/phase2/__init__.py`, `src/phase2/__main__.py`, `src/phase2/backup.py`, `src/phase2/config.py`, `src/phase2/dashboard.py`, `src/phase2/evaluation.py`, `src/phase2/ledger.py`, `src/phase2/prediction.py`, `src/phase2/registry.py`, `src/phase2/runtime.py`, `src/phase2/scheduler.py`, `src/phase2/service.py`, `src/phase2/targets.py`, `src/phase2/usage.py`.
- `tests/test_phase2_dashboard.py`, `tests/test_phase2_ledger.py`, `tests/test_phase2_prediction.py`, `tests/test_phase2_service.py`, `tests/test_phase2_usage.py`.
- `docs/phase2-report.md`.

**Modified project files**

- `.gitignore`, `README.md`, `app.py`, `phase1.toml`.
- `src/download_data.py`, `src/nba_data.py`, `src/upcoming.py`.
- `src/phase1/__main__.py`, `src/phase1/http.py`, `src/phase1/injuries.py`, `src/phase1/pipeline.py`, `src/phase1/quality.py`, `src/phase1/sources.py`.
