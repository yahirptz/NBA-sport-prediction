# CourtPredict V6.3 implementation report

## What changed

- The playing-time model now returns a conditional distribution with an expected value, spread and percentiles. It uses recent 3-, 5-, 10- and 20-game windows, earlier minutes, observed rotation timing, role, rest and expected competitiveness when supported. The model distinguishes a confirmed lineup, a projected lineup and an unreported or stale lineup. It does the same for player availability. Historical teammate-out comparisons show sample sizes and matched workload changes for minutes, shot attempts, points, assists, rebounds and free throws. Usage inferred from a box score stays labeled as a proxy.
- Opponent profiles use verified finals for team and role allowances, pace, efficiency, three-pointers, turnovers, fouls and defensive rebounding. Adjustments account for offensive and shooter strength and shrink limited samples. The optional adjustment in the existing **Court map** tab compares restricted area, other paint, midrange, corner three and above-the-break three shots. Historical defender pairings remain partial observations. An upcoming assignment, height comparison or switching pattern appears only when the data supports the specific claim.
- The research simulator shares pace, scoring conditions and team minutes across player outcomes. It allocates field goals, free throws, missed shots, rebounds and assists from the same simulated possessions. Player points, team points and quarter and half sums reconcile. It can evaluate alternative injury scenarios and uses minutes distributions and historical efficiency. Forecasts for players are conditional on participating. It labels opportunities derived from play-by-play or box scores as estimated and leaves unavailable direct tracking fields unfilled.
- Manually triggered analysts can cite these estimates, verified historical comparisons, missing inputs and reviewed lessons. The research packet keeps the original statistical probability and the existing formatted report. It identifies inferred roles and unsupported defender assignments. There is no automatic Ollama inference.
- A background report job stages bounded local data. The final-pregame archive commits its V6.2 record first. A separate append-only V6.3 entry records estimates for the same frozen conditions only when the inputs are ready and simulation finishes before tipoff. Revised verified results flow through one grading process. The dashboard compares the challenger with production or the period baseline, with a separate comparison against V6.2 experimental estimates when both arms cover the same condition. No production model or promotion gate changed.

## Measured playing time

The replay used **1,445 matched player-games across 13 dates** and the original pregame cutoffs. V6.2 MAE was **4.9663 minutes**. V6.3 MAE was **4.6008 minutes**, a change of **−0.3655 minutes** with a paired date-block 95% interval of **−0.4496 to −0.3015**. RMSE fell from **6.4171 to 6.0685 minutes**. Nominal 80% intervals contained **74.19%** of actual minutes, so the distribution is still too narrow on this replay. [Minutes evidence](minutes-benchmark.json)

- Bench players (671 cases) improved from **5.4917 to 4.9767** MAE. Historical starters (595) improved from **4.1512 to 3.9878**. Variable roles (179) improved from **5.7061 to 5.2291**. These are roles from prior boxes. All 1,445 saved pregame lineups were unreported or unknown.
- Prior verified player and team rotation timing was available for **1,013** cases. Coach identity and new coach effects lacked verified evidence. The absence exercise found **299** comparable scenarios. Applying those shifts raised MAE from **4.6008 to 4.6111**, so the changes remain analyst evidence and optional scenarios. A season anchor and extra foul-risk weighting also slightly worsened MAE. Recent minutes made the largest contribution among the tested feature removals. The measured effects of role, rest and competitiveness were smaller. [Minutes evidence](minutes-benchmark.json)

## Measured defensive matchups and shooting

Three chronological folds held out **13,142 later player-games across 80 dates**. Points ≥20 held-out Brier was **0.088921** for the matched frozen V6.2 estimate. The team allowance challenger scored **0.088933**. Its paired change against the same refitted V6.2 scores was **−0.000005**, with a 95% interval of **−0.000161 to +0.000134**. Shooter-adjusted zone compatibility showed no reliable points benefit. [Defense and shot-zone evidence](defense-benchmark.json)

For 3PM ≥2, there was no matching frozen V6.2 artifact in this exercise. Against a chronological history baseline, shot mix lowered Brier from **0.179748 to 0.178481** (paired 95% interval **−0.002104 to −0.000586**). Defense zone compatibility lowered it from **0.179780 to 0.179366** (interval **−0.000600 to −0.000229**). These gains were retrospective. The tested archive contained **305,892** historical located shots and **240,839** historical observed defender records. No shot-zone or verified position rows qualified by the historical holdout's receipt dates because the archived inputs were ingested later. The full artifact includes probability ranges, player roles, sample sizes, Brier, log loss, calibration error, ROC-AUC and accuracy. [Defense and shot-zone evidence](defense-benchmark.json)

## Game environment and combinations

The historical replay used **78 games over 14 dates**, **384 draws per game** and **37 market-period comparisons**. Full-game points, rebounds and assists use locked production estimates for the same outcomes. PRA and full-game totals use documented count or empirical references where a frozen equivalent is missing. Quarter and half tests use V6.2 same-period comparators and verified play-by-play reconciled to the box score. The simulation models regulation. Overtime in official full-game results limits comparability. [Integrated simulation evidence](opportunity-integrated.json)

- Full-game points ≥20 Brier **worsened from 0.08631 to 0.09222** on 1,610 matched outcomes. The paired change interval was **+0.00203 to +0.01004**. Rebounds ≥5 changed **0.15429 to 0.15751** and assists ≥3 changed **0.15579 to 0.15652**, with intervals spanning zero. Made threes ≥2 changed **0.16437 to 0.16690** against its count-model reference. PRA ≥28 changed **0.10704 to 0.10443** against its count reference. Both were inconclusive.
- Full-game team total Brier changed **0.24820 to 0.24421** on 156 results, and full game total changed **0.24664 to 0.25054** on 78. Both intervals included zero. The live paired archive only includes exact matches to its official full-game and V6.2 period conditions. The historical full-game PRA and totals cohorts are recorded separately.
- Five of six period-assist slices improved on **1,439 observations over 12 dates**. First-quarter Brier moved **0.20591 to 0.19609**. First-half Brier moved **0.17722 to 0.16613**. Second-half Brier moved **0.16510 to 0.15639**. The nominal paired intervals for these five slices excluded zero. They are exploratory among 37 tests and need independent prospective confirmation. [Integrated simulation evidence](opportunity-integrated.json)

## API use and preservation

The research runs use existing local boxes, schedules, play-by-play, shots, injury reports, roster snapshots and forecast receipts. V6.3 added **zero provider requests** to the shadow, settlement, staging or manual evidence calculations and **zero new pollers**. V6.2 used the same request budget and league polling schedule. The usage ledger recorded **zero** requests in the five-minute idle baseline and **one** NBA archive request in the first five minutes after the reload. The latter was the normal startup schedule fallback. The two windows capture different worker states.

The tracker and AI research SQLite databases were backed up and passed integrity and foreign-key checks. The existing statistical forecast tables and financial transaction tables required no changes. At backup time the V6.2 shadow SQLite file did not yet exist. In an existing shadow archive, the new companion table writes independent rows and preserves old capture and grade payloads. The default UI and model registry remain in use.

## Rollout checks

- The live data preparation staged **655** player minutes histories, **466** simulation player profiles and **1,463** historically verified team-quarter games in **21.19 seconds** outside the final-pregame job. It made zero provider requests.
- An isolated dry run used the locally cached Detroit–Atlanta matchup and the production predictor. It retained **84** official-style full-game rows and **126** prior-period rows in the test archive. It saved **201** V6.3 conditions, rejected a duplicate capture and took **0.142 seconds** for the capture and summary. No results were labeled and no live forecast was published.
- A manually triggered, local evidence preparation smoke test assembled **four** shortlisted candidates and found sourced playing-time, opportunity, role-defense and shot-zone evidence. It made zero provider requests and invoked no language model. Analysts cite the archived evidence IDs for quantitative claims. Numerical facts are rendered from the saved packet. Desktop browser checks opened the adjusted court map and reliability panel. The reliability panel also rendered at a 390-pixel viewport.
- The full regression suite passed **620 tests**. The **four skips** were optional XGBoost, LightGBM, CatBoost and the local OCR executable.
- At **11:23 p.m. Central on December 22**, one worker held the service lock, emitted fresh heartbeats and completed recovery with zero missing verified final boxes. The bankroll reconciled after reload. Production V6.3 evidence had **zero captured games, zero forecasts and zero settled conditions**. The first scheduled final-pregame window was **December 23 at 5:55 p.m. Central**.

## Reproduction

```bash
.venv/bin/python -m src.phase63.minutes --output docs/phase63/minutes-benchmark.json
.venv/bin/python -m src.phase63.defense_benchmark --output docs/phase63/defense-benchmark.json
.venv/bin/python -m src.phase63.opportunity_benchmark --output docs/phase63/opportunity-simulation.json
.venv/bin/python -m src.phase63.opportunity_benchmark --integrated-minutes --output docs/phase63/opportunity-integrated.json
.venv/bin/python -m pytest -q -rs
```
