# Phase 1 implementation report

**Branch** `v2-adaptive-engine`  
**Verification date** December 3, 2026 · Central Time

## Repository audit and preservation

The five-season academic project already had checksum-verified source files, cleaned player-game Parquet, chronological feature generation and training, five model families, held-out evaluation, a Streamlit dashboard, and an operational schedule, roster and box-score cache. It also recorded pregame forecasts in local SQLite. The baseline suite passed all 16 tests before the Phase 1 changes.

The original 130,414 appearances cover 6,143 games. The November 30 working-tree cache added 6,575 appearances across 296 2026–27 finals through November 29 and had 30 roster snapshots. The current source reconciliation identified the seven known 2024–25 gaps as `0022400524`, `0022400532`, `0022400537`, `0022400538`, `0022400617`, `0022400627`, and `0022400988`. Phase 1 recovered their validated box scores in its own store.

The tracked academic data, models, notebook, figures, reports, and evaluation outputs had no working-tree changes at final audit. The 34 operational cache files already modified at the start of the task were preserved as local changes. Phase 1 writes generated data, source bytes, checkpoints and logs under the ignored `data/phase1/` directory. Back up that directory to retain newly collected reports and feature snapshots.

## What changed

- Independent collection jobs update the schedule, collect validated finals and both teams' box scores, check recent results for corrections, reconcile historical coverage, and preserve source retrievals.
- Append-only Parquet commits publish complete updates, retain prior box revisions, and keep a record of removed players when a correction changes participation. An OS file lock prevents overlapping jobs. Retry backoff and provider cooldowns survive restarts.
- Normalized data retain stable NBA identifiers, basic and advanced statistics, actual starters, timestamped roster observations, inferred affiliation changes, official injury-report publications, and same-game joint outcomes. An optional interface accepts authorized pregame lineup data.
- The point-in-time feature builder supports configurable thresholds, rolling and season/career histories, venue and role splits, opponent defense and offense, player and team rest, workload, and confirmed teammate absences. It stores snapshots for the configurable upcoming horizon and permits explicit as-of queries for later research.
- **Data Status** shows collection status, coverage, failures and a player's recent history and availability. **Upcoming Games** can use verified Phase 1 box scores through the original model feature schema. New saved frozen-model predictions can preserve the scored input row, its fingerprint, generation cutoff, model hashes, and associated actual outcome.

## Verified data coverage

At the 4:09 p.m. Central quality snapshot the local store contained **6,472 completed games**, **138,408 played player-game records**, **12,944 team-game records**, and **1,089 players**. The store has 170,565 player rows when explicit nonparticipants are included. The schedule reported zero missing or incomplete finals, and current player and team keys had zero duplicates. The most recent stored date was December 2, 2026, with Minnesota at the LA Clippers the latest game by available tipoff time.

- 2021–22 · 1,230 games and 26,039 appearances.
- 2022–23 · 1,230 games and 25,894 appearances.
- 2023–24 · 1,230 games and 26,401 appearances.
- 2024–25 · 1,230 games and 26,306 appearances.
- 2025–26 · 1,230 games and 26,651 appearances.
- 2026–27 · 322 finals and 7,117 appearances. The source supplied 904 additional scheduled matchups with assigned teams and times.
- All 30 teams had roster data. The store held 24 official injury publications, 729 matched player-report observations, and four games with a submitted pregame report in the collected window.
- Actual starters were available for 6,471 games. The store had 138,389 appearances with reported advanced fields and 174 pregame feature snapshots across five matchups. The snapshot filled 93.4% of numeric feature values.

The archive's `0022300810` box asserted that NBA player `1628418` appeared but supplied no player stat line. Validation rejected that replacement and retained the original academic player data. This is the one source-validation issue in the observed run, and it explains the one game's starter and player advanced gap. Confirmed and projected pregame lineup coverage was zero.

## Source and runtime verification

- The public NBA Stats archive schedule, player and team logs, roster, identity, and participation feeds supplied usable Parquet. The pipeline reconciled all six seasons and enriched the seeded player and team records. A separate replay passed 1,552 archived finals across 2024–25 and 2026–27 through the production validator. The final live refresh reported zero changes to the 1,226 assigned current schedule rows and did not create new box revisions. [NBA Stats archive schema](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md)
- The official NBA injury index and linked PDFs downloaded and parsed successfully. A focused real-source test matched all 93 player entries in three December 3 reports and preserved 30 team submission markers. The index exposes recent publications. Older reports require accessible official PDF links and matching historical identities. [NBA injury index](https://www.nba.com/players/injury-report)
- The pinned Hugging Face seed files matched the manifest. The live 2026–27 Hugging Face endpoint returned HTTP 200 and was behind the public archive on the verification date. [Hugging Face dataset](https://huggingface.co/datasets/cbratkovics/nba-game-logs)
- The direct NBA CDN schedule and sample box endpoint returned HTTP 403 in this environment. Other sampled NBA Stats endpoints timed out. The public projected-lineup page was inaccessible from the pipeline environment, and the reachable lineup site reviewed prohibits automated collection without consent. Archive-backed collection can lag the end of a game. Its fallback datasets are published by season, so the collector caches downloads and only validates and replaces game records that need attention. [NBA projected lineups](https://www.nba.com/players/todays-lineups) · [RotoWire terms](https://www.rotowire.com/termsandconditions.php)
- The full suite ran successfully with **63 passed**. The existing joblib warning concerned physical-core discovery and the test used logical cores. Tests exercise interrupted writes, idempotent ingestion, corrected and deleted records, retry and cooldown behavior, injury publications, roster and lineup behavior, cutoff and overnight boundaries, scheduler overlap, and frozen-model compatibility.
- A real scheduler process initialized an isolated store, generated a report, and exited cleanly on SIGTERM. A Streamlit AppTest opened the real **Data Status** view with the local store. Windows execution remains unverified.
- The first live update including schedule reconciliation, 47 validated box inserts or revisions, official injury collection, and 174 feature snapshots took about 19 seconds. A seeded local feature integration took about 2.0 seconds and repeated unchanged in about 0.05 seconds. The enriched working store occupied about 54 MB.

## Temporal guarantees and Phase 2

The builder excludes the game being predicted, future outcomes, ineligible roster data, post-tipoff injuries, and postgame starters as pregame lineup evidence. It selects only revisions known by the feature cutoff and keeps the preceding version of any corrected box score. Date-only historical outcomes become eligible at 6 a.m. Eastern on the following calendar day. Archive enrichment observed in December 2026 remains unavailable to earlier cutoffs. The original academic preprocessing and chronological splits still govern the frozen models.

Phase 1 is ready to support Phase 2 experiments and prospective evaluation. Injury and lineup effects should be evaluated on dates with suitable pregame coverage. The system does not currently infer position-specific defensive assignments, and position labels are roster data. The next phase can record predictions prospectively, compare richer features and projected-minute models on chronological holdouts, calibrate probabilities, then define model promotion, rollback, and drift monitoring. Phase 2 implementation, retraining and model replacement have not started.

## File inventory

New configuration and documentation

- `phase1.toml`
- `docs/phase1-data.md`
- `docs/phase1-report.md`

New pipeline modules

- `src/phase1/__init__.py`
- `src/phase1/__main__.py`
- `src/phase1/bootstrap.py`
- `src/phase1/config.py`
- `src/phase1/dashboard.py`
- `src/phase1/features.py`
- `src/phase1/http.py`
- `src/phase1/injuries.py`
- `src/phase1/legacy.py`
- `src/phase1/pipeline.py`
- `src/phase1/quality.py`
- `src/phase1/sources.py`
- `src/phase1/storage.py`
- `src/phase1/validation.py`
- `src/phase1/venues.py`

New tests

- `tests/test_phase1_dashboard.py`
- `tests/test_phase1_features.py`
- `tests/test_phase1_ingestion.py`
- `tests/test_phase1_injuries.py`
- `tests/test_phase1_runtime.py`
- `tests/test_phase1_sources.py`

Modified files

- `.gitignore`
- `README.md`
- `app.py`
- `requirements.txt`
- `src/nba_data.py`
- `src/upcoming.py`
- `src/upcoming_ui.py`
