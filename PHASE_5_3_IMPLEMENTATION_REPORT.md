# CourtPredict Phase 5.3

December 19, 2026 · Central time

## Bet Tracker

Bet Tracker is available in the main CourtPredict navigation. It tracks previously placed wagers in a dedicated local SQLite database. The available views include P&L Calendar, Quick Add, Bet History, Bankroll, Personal Performance, and Data & Backup.

Quick Add recognizes common sportsbook terms, numeric lines, inclusive thresholds such as `2+`, quarter and half aliases, player nicknames, typos, and multiline slips. It resolves against locally cached player identities, roster assignments, and the NBA schedule. An editable preview exposes candidate players and games when a match is ambiguous. The user confirms changes before any wager is entered. NFL, NHL, MLB, soccer, tennis, college basketball, and custom selections can be recorded for manual verification.

Platform profiles include FanDuel, DraftKings, bet365, Chalkboard, Underdog, PrizePicks, BetMGM, Caesars, Fanatics, and configurable additions. The tracker distinguishes sportsbook singles and parlays from pick’em entries. It does not connect to platform accounts.

## Financial records and result verification

The SQLite schema tracks account starting balances, configurable unit size and exposure limit, platform cash flows, personal wager selections, screenshot fingerprints, research links, and separate append-only game and payment revisions. The database uses SQLite schema versions, foreign keys, transactions, and duplicate checks. File imports and exports stay local. The default production store is `data/phase1/phase53/tracker.sqlite3`. Simulation uses its own tracker. The normal local database and named private downloads are ignored by Git.

The tracker stores currency amounts in integer cents and uses decimal arithmetic for conversion and display. Returns include whatever stake the platform actually returned. A $100 bankroll with a $5 pending stake has $95 available. Upon an $11 total return, the recorded and available bankroll become $106. The net result is +$6 or +1.20 units at a $5 unit size. Each record retains its original unit size. Transfers cancel in the combined balance. Deposits, withdrawals, cash bonuses, and promotional credits are accounted for separately from realized wagering P&L.

The existing background report worker reads verified box revisions and cached game events. The tracker keeps the original terms and appends actual observations, evidence source, revision, and observation time. It never derives quarter scoring from a full-game total. Complete cached play-by-play must contain period boundaries and reconcile to the verified final team score. Supported player stats must also reconcile to the same player’s full box. Missing evidence stays pending. Verified nonparticipation can produce a voided condition while its cash return awaits the platform’s rule or the actual return.

The financial ledger applies an actual reported return or the original ticket terms explicitly confirmed in the tracker. Supported automatic terms cover clear wins or losses at recorded American or decimal odds, explicitly confirmed single pushes or voids, and exact pick’em multiplier schedules. Ambiguous ties, partial payouts, unverified flex rules, and period-player tickets require actual return confirmation. A later box correction can replace an automatic cash estimate and retains the earlier revision. An actual manually recorded return takes precedence. Manual leg results, cash-outs, and cash corrections may be entered independently.

The calendar defaults to settlement date in America/Chicago. It can group by event date, display dollars and units, filter by platform, sport and market, and switch between month and year. Every multi-game ticket contributes financial P&L once. A selected date opens its individual cards and leg outcomes. Personal Performance shows realized results, sample sizes, bankroll history, cumulative units, average stakes, pending exposure, drawdown, largest losses, streaks, and market, player, team, period, side, and record-type breakdowns. Grouped results may overlap when one wager contains several categories.

Exact links to published AI paper conditions use the committed game, subject, market, period, and original line. The link retains the original paper probability. Personal cash outcomes and paper outcomes remain separate in the display and in persistence. Wager amounts and cash returns are excluded from basketball inference, calibration, training, and analyst memory.

## Market coverage

- **Full-game NBA player counts and combinations.** Points, rebounds, assists, makes and attempts, threes, free throws, steals, blocks, turnovers, rebound splits, fouls, minutes, common combinations, double-doubles, triple-doubles and alternate lines are recordable. The verified aligned player box settles available statistics. A missing box statistic remains pending.
- **Full-game NBA team/game markets.** Moneyline, spreads, game and team totals, margin, both teams reaching a threshold and overtime can be evaluated with verified scores, identity, and game duration. Exact platform-specific payout rules remain separate.
- **NBA quarters, halves, regulation and overtime.** Moneylines, spreads, totals and supported player counts require complete, reconciled period evidence. First half is Q1 plus Q2. Second half excludes overtime. Overtime-only aggregates recorded overtime periods. Period minutes and uncovered tracking fields require manual verification. An ambiguous two-way or three-way moneyline tie requires confirmation.
- **Fantasy score.** A full-game points formula is recordable and settleable when the original platform’s scoring weights are explicitly configured and available box fields support each term. Proprietary rules, unavailable measures, and unsupported periods require manual verification.
- **Other sports and custom markets.** Recordable and manually settleable. No external collection or prediction dependency was added.
- **Prediction coverage.** Existing NBA model coverage is independent of recordability and result support. The exact saved condition needs matching prospective validation evidence before claiming it is validated. The tracker does not generate probabilities for additional sports or unvalidated period lines.

The read-only period audit checked the latest 12 available current-season play-by-play finals. All 12 reconciled their period boundaries and point totals with their existing verified team boxes. This measures the cached sample's period evidence. [Market coverage matrix](docs/phase53/market-coverage.csv)

## Prediction intelligence and measured results

The new paper calibration diagnostic preserves original probabilities and groups overlapping game dates. Its chronological intercept shadow fits only outcomes already observed and recorded before each held-out forecast. No financial records enter the analysis. The audit recovered **18** exactly settled AI combinations, with **5 wins and 13 losses** across five overlapping-date groups. Their original mean probability was **34.93%** compared with **27.78%** observed. Eleven estimates in the 20–40% band averaged **29.58%** against **27.27%** observed. Seven estimates in the 40–60% band averaged **43.33%** against **28.57%** observed. Four other archived combinations were pending at this audit.

The chronological calibration shadow had **12 matched cases across three date groups**. Original Brier was **0.14555**. The adjusted shadow scored **0.15459**, with a Brier improvement interval of approximately **−0.02893 to +0.00021**. The shadow also increased log loss from **0.47237 to 0.49055**. The limited sample supports retaining original probabilities and monitoring the 40–60% band. [Calibration receipts](docs/phase53/calibration.json)

The existing chronological minutes benchmark was rerun on **6,575 holdout player appearances over 39 dates**, with training and calibration windows preceding the holdout. Gradient quantiles reduced minutes MAE from **5.27 to 4.71**. The date-grouped paired difference was about **−0.69 to −0.45 minutes**, and nominal interval coverage decreased from **81.69% to 79.45%**. The downstream same-player joint Brier movement was small. All three measured joint-condition intervals crossed zero. A separate captured availability study used **384** held-out roster entries and improved participation Brier from **0.23961** for a pooled reference to **0.10235** using injury/availability designations. Neither result alone establishes a deployable improvement to the basketball forecast. [Minutes and availability audit](docs/phase53/minutes-validation.json)

CourtPredict retained its production selectors and existing collection, candidate-training and promotion gates. The analysis did not demonstrate new gains attributable to travel, fatigue, role changes, lineup context, defenders, or quarter-level features in a matched prospective forecast. The existing evidence and collection paths retain their source labels for observed data and proxies. This phase added no automated model promotion and no automatic Ollama research sessions.

## Operating the tracker

1. Open **Bet Tracker → Bankroll**. Select a platform, enter the starting cash amount, and save the unit size and accounting time zone.
2. Select **Quick Add** and paste a previously placed wager. Enter the event date if known. Review each player, game, threshold, period and recorded stake, then select **Confirm and save wager**.
3. Open **Bet History** after a game finalizes. Review cached leg results or enter a manually verified result. Enter **Total returned by platform** including any returned stake. The tracker updates financial totals and the settlement-date calendar.
4. Use **Import Bet Slip** to upload a screenshot for local OCR and review. A repeated image is recognized by its content hash. Use **Data & Backup** to import reviewed CSV wager terms, export CSV/JSON, back up the complete SQLite database, reconcile the cash ledger, or explicitly restore a backup.
5. To request immediate evaluation from cached evidence, use **Data & Backup → Check cached game results** or run the following commands from the repository.

```sh
.venv/bin/python -m src.phase42 start
.venv/bin/python -m src.phase53 evaluate
.venv/bin/python -m src.phase53 calibration
.venv/bin/python -m pytest -q -ra
```

Manual and scheduled tracker evaluation have no provider transport. OCR runs locally using Tesseract when installed or Apple Vision on macOS. If local OCR is unavailable, paste or transcribe the slip. No external odds, OCR, or AI service is required. The deterministic parser is available without Ollama. An optional, manually triggered local hint can rank existing ambiguous schedule matches. The user still confirms the original match.

## Verification and screenshots

The final suite finished with **456 passed and 3 skipped**. The skips are the unavailable optional XGBoost, LightGBM, and CatBoost modules. One pre-existing warning concerns macOS hardware core counting. Checks cover natural-language aliases and typos, period sources, pushes, voids, confirmed sportsbook and pick’em terms, cash-outs, exact settlement revisions, monthly timezone boundaries, backup/restore, original unit values, duplicate imports, and the ordinary background worker after restart. `git diff --check` passed.

The synthetic acceptance scenario began with **$100** and a **$5 unit size**. Quick Add resolved a placed Chalkboard slip with Wembanyama at least two first-quarter points and Tatum over 15.5 points. Missing quarter data left the first leg unresolved. A later verified synthetic period feed recorded four first-quarter points. A manually confirmed **$11 total return** produced exactly **+$6 and +1.20 units** in the calendar and **$106** in the bankroll. The same database reopened with that one return revision. The live tracker was kept free of synthetic transactions and wagers.

The browser verified an editable multiline preview, local Apple Vision screenshot transcription, saving after confirmation, selecting a calendar day, and opening the saved history and personal analytics. The mobile view fit a **390 px** viewport with no horizontal overflow. Tracker verification measured **zero external browser requests and zero tracker result-source calls**. The local worker restarted as one process, reached a healthy heartbeat, and found no missing completed games in its startup check. The original attachment contained the text brief. The calendar uses CourtPredict's existing dark theme.

- [Desktop P&L calendar](docs/phase53/calendar-desktop.png) · [Mobile P&L calendar](docs/phase53/calendar-mobile.png) · [Annual calendar](docs/phase53/calendar-year.png)
- [Quick Add confirmation](docs/phase53/quick-add.png) · [Screenshot import](docs/phase53/screenshot-import.png)
- [Bet history](docs/phase53/bet-history.png) · [Personal Performance](docs/phase53/personal-performance.png)
