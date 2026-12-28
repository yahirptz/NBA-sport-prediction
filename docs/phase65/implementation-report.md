# CourtPredict V6.5 implementation report

December 27, 2026 · America/Chicago

## Daily predictions and research

Open **Daily Predictions** to scan a selected slate. The page reads the latest eligible pregame receipts for every scheduled game. It includes supported player thresholds, first-quarter and first-half player conditions, full-game team markets, and two- and three-leg paper research. It shows the used model version, evidence cutoff, availability, projected minutes when present, opponent samples, risks, and historical results behind the individual condition. Show all markets or filter by period, threshold, number of legs, or verified American odds.

The statistical publisher selects a bounded portfolio across games and periods. Same-game mixed-period research samples distinct players together from the existing possession simulator. Full-game combinations use the existing correlated slate research when available. Joint forecasts carry modeling and sample limitations. Cross-game independence is an approximation and the combinations have no demonstrated prospective edge.

Only **Run Daily Research** starts Ollama analysis. It reads cached pregame statistics and past verified reviews. Statistical publishing, result evaluation, and analyst memory all run locally without LLM inference. The existing Model Performance dashboard continues the V6.2–V6.4 prospective comparisons. This release completed the V6.4.1 stability work before adding the daily page and uses the existing validated production models. [V6.4 and V6.4.1 validation](../phase64/implementation-report.md)

## Chronological trend validation

The research panel preserves eligible appearances, genuine zeroes, pushes and source receipt times. It reports season and previous-season samples, recent 5/10/15/20 games, role, opponent, venue, rest, recorded teammate absences, comparable conditions, and one- or two-game streak transitions. Missing observations break a streak. The detail view shows the underlying dates, actuals, and transition logs. Exploratory patterns are compared with the player baseline and the complementary sample. Holdout checks account for repeated comparisons.

The replay fits only outcomes already received at each prior Central midnight, then compares a shrunk streak estimate with the player's unconditional baseline on identical outcomes. The holdout began November 1. The latest input cutoff was December 27 at 12:35 a.m. Central. Counts are matched comparisons and may include overlapping conditions on the same player outcome. Lower Brier scores are better. [Benchmark data and method](trend-backtest.json)

- **Full game.** 4,233 comparisons across 65 games and eight dates. Brier was **0.07971** for the baseline and **0.07856** for the streak estimate. The paired date-block interval for the difference was **−0.00268 to +0.00028**.
- **First quarter.** 669 comparisons across 27 games and four dates. Brier was **0.12963** for the baseline and **0.13018** for the streak estimate. The interval was **−0.00160 to +0.00318**.
- **First half.** 796 comparisons across 27 games and four dates. Brier was **0.08320** for the baseline and **0.08128** for the streak estimate. The descriptive interval was **−0.00717 to −0.00009**. Four dates provide limited evidence for a prospective effect across the tested conditions.

These trends remain descriptive. The production forecast probabilities do not use a streak adjustment. Period histories exclude records without matching verified play-by-play, final boxes, or defensible statistical attribution. The replay used zero external requests.

## Prices, archived results, and accountability

The archive freezes each publication before the earliest leg starts. It stores the original odds and forecast, the responsible analyst and model version, the pregame research, and the results of individual legs. Exact current and closing prices are timestamped receipts. Closing line value requires an explicit comparable close from the same provider and exact market. Manually reported prices are labeled and excluded from verified-price filters, closing line value, and paper ROI. Prices and payoffs for unavailable markets stay blank.

Paper grading uses verified final scores or player boxes. Period conditions also require verified period evidence. Pending, won, lost, push and void outcomes are stored separately from the frozen forecast. Corrections create a new settlement revision. Paper ROI uses a one-unit stake and requires both verified original pricing and enough information to determine the return. The calendar, calibration, Brier score and breakdowns by period, market, odds and analyst use the saved forecasts. All paper results are separate from the personal bankroll and transactions.

Postgame reviews compare verified leg outcomes with the frozen forecast and compare saved estimates with actual workload when the player data support it. They record whether a result matched the recent or matchup sample's majority when that sample was sufficiently populated. A verified result can illustrate the forecast's miss and cannot establish a cause by itself. The existing analyst database receives incremental review receipts for both successes and misses, available to subsequent manual research sessions.

## Live and isolated verification

- The December 27 cached slate contained **12 games**. A read-only pregame scan at about 10:05 a.m. Central found **132 research candidates**. These comprised 120 team or game singles, six two-leg combinations, and six three-leg combinations. The cache contained no eligible player snapshots or verified exact prices at that scan.
- V6.5 started at **8:53 p.m. Central**, after all 12 games on December 27 had started by the cached schedule. The new live paper archive had **0 December 27 publications, 0 graded December 27 results, and 0 verified original prices** at rollout. The existing historical archives are separate. No prospective V6.5 accuracy, calibration, ROI, or closing-line improvement can be inferred from this sample.
- An isolated December 28 run scanned **69 eligible players** with saved pregame snapshots for two of four scheduled games. It produced **689** distinct daily entries on the page, including **14 test publications** and **675 previews**. The isolated publications were six full-game, four first-quarter, and four first-half player singles. These are screenshots of the isolated application with real cached inputs. None of these publications went into the production archive.
- The browser verified the live Daily Predictions page and, in the isolated app, the populated paper history, performance calendar, threshold research, and responsive cards. The test suite exercised the manual research control with a stubbed launcher. Browser verification did not run an Ollama analysis. [Desktop screenshot](desktop.png) · [Mobile screenshot](mobile.png)
- The complete regression suite passed **653 tests**. The four skips were the optional XGBoost, LightGBM and CatBoost dependencies and the local OCR executable. V6.5 regressions cover immutable pregame publication, duplicate prevention, verified versus manually reported prices, exact market and period settlement, missing receipts, revision history, paper accounting, chronological streak transitions, data leakage, sample limits, the daily page and analyst memory.

## Operation and API use

V6.5 added zero provider requests in the measured slate scan and trend replay. The browser verification used local assets only. The background worker uses the existing provider schedule and does not make network calls for the new archive or research ledger. During the initial startup recovery the usage ledger recorded six NBA archive requests and one NBA CDN request. The primary NBA schedule request returned HTTP 403 and the configured fallback refreshed 12 schedule records. Startup added six previously missing final boxes, with 210 player rows and 12 team rows, and prepared 139 player feature snapshots across four matchups. At the 8:54 p.m. quality check, 471 of 472 completed regular-season games had verified boxes. Atlanta at San Antonio still lacked its final box at that check.

The single production worker completed its first cycle and wrote a heartbeat at **9:02:43 p.m. Central**. That cycle recorded **6,872** evaluations in the existing prediction ledger. The live dashboard returned a healthy response on port 8501. The first December 28 pregame job is scheduled for **3:30 p.m. Central**.

Before restart, local SQLite backups of the existing tracker, analyst research and experimental archive passed integrity and foreign-key checks. V6.5's paper archive lives in a separate SQLite database. The existing analyst store gains an additive table for review receipts.
