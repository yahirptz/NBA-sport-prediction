# CourtPredict V6.4 implementation and V6.4.1 validation

## Scope

V6.4 adds pregame lineup evidence, a calibrated playing-time interval, first-quarter and first-half research forecasts, and defensive matchup summaries. It archives the period specialist alongside the existing production, V6.2 and V6.3 estimates. V6.4.1 fixes workload cutoff handling, uses a floating-point tolerance in the rotation regression test, and exposes V6.4 capture and settlement counts in **Model Performance → Prediction Reliability**. The existing production model artifacts, promotion criteria, and archives remain in use.

## Pregame availability and lineup coverage

The V6.3 replay had no saved pregame lineup assertions for its 1,445 player-games. Its lineup archive primarily recorded starter identities from final boxes. The default NBA collector had no configured pregame lineup provider, and the prediction path correctly excluded final starters from pregame evidence. V6.4 uses cached, verified earlier starting rotations, current rosters and available injury reports to project lineups in the existing scheduled refresh. Projections stay labeled as projected. A timestamped, operator-authorized local bulletin can supply a confirmed lineup, an explicit workload cap or a reported injury return. Prediction inputs honor the provider publication time and the time CourtPredict received the evidence. The V6.4.1 fix returns an empty workload mapping when every record falls after the cutoff, including when a source published before cutoff and arrived later.

An isolated, read-only Dec. 23 replay projected **150 starters across 30 team-game sides in 15 games** with cached inputs. All 150 player availability records were missing at that replay cutoff. That exercise measured the projection path in isolation. [V6.3 baseline and coverage](../phase63/implementation-report.md)

## Playing-time uncertainty

The matched replay contains **1,445 player-games across 13 dates**. After the walk-forward warm-up, **880 player-games across eight dates** qualified for both V6.3 and V6.4 interval scoring. The nominal 80% interval's empirical coverage rose from **74.77% to 81.36%**, a gain of **6.59 percentage points** with a paired date-block interval of **4.87 to 8.40 points**. Mean width increased from **13.98 to 15.71 minutes** and interval score improved from **22.27 to 22.15**. On that same subset, point MAE was **4.640 minutes** and RMSE **6.145** for both editions. The V6.3 report's broader 1,445-case summary had different point MAE and coverage because it included dates before the V6.4 calibration warm-up. [Minutes benchmark](minutes-benchmark.json)

Coverage improved from **73.76% to 82.87%** for historical starters, **75.89% to 81.15%** for bench players, and **73.74% to 76.77%** for variable roles. The evaluated forecasts included **841** prior rotation observations and **zero** verified restrictions or known starting lineups. A small historical role-shift trial reduced MAE to **4.596** and changed 82 of 880 point estimates. It remains research. The default calibration adjusts the reported endpoints using earlier verified errors. [Minutes benchmark](minutes-benchmark.json)

## First-quarter and first-half forecasts

The chronological replay covered **76 games across 13 dates**, with **1,404 to 1,577** matched player outcomes per period and market. It verified 1,663 games in the broader play-by-play archive and required a matching final box before using period totals. The tests use period-specific points, rebounds, assists, made threes and points-plus-rebounds-plus-assists observations. The benchmark accounts for historical role, rotation timing, prior opportunities and opponent allowance. It had zero usable period-pace features and zero confirmed or projected lineups in the historical matched snapshots. [Period benchmark](period-benchmark.json)

Each line below gives Brier score for the same-period empirical reference followed by the V6.4 specialist. Lower is better. All ten paired date-block intervals against this reference included zero. [Period benchmark](period-benchmark.json)

- **First quarter.** Points ≥5, **0.15239 to 0.15338**. Rebounds ≥2, **0.16807 to 0.17037**. Assists ≥1, **0.20740 to 0.20831**. Made threes ≥1, **0.16335 to 0.16110**. Points + rebounds + assists ≥8, **0.12185 to 0.12016**.
- **First half.** Points ≥10, **0.11855 to 0.11854**. Rebounds ≥4, **0.12790 to 0.12696**. Assists ≥2, **0.17745 to 0.17539**. Made threes ≥1, **0.19314 to 0.19084**. Points + rebounds + assists ≥15, **0.10949 to 0.10958**.

The V6.3 simulator replay scored better on first-quarter points, first-quarter assists, first-half assists and first-half made threes, with paired intervals excluding zero in those four comparisons. The first-quarter assists scores were **0.19780 for V6.3** and **0.20760 for V6.4**, on **1,460** identical results. The first-half assists scores were **0.16681 for V6.3** and **0.17517 for V6.4** on the same sample size. These are retrospective comparisons. The coverage for potential assists, touches and directly tracked rebound opportunities remains limited. [Period benchmark](period-benchmark.json)

## Full-game simulation diagnostics

The full-game replay covered **79 games and 14 dates**, with **1,631** matched results per market. The V6.3 simulator's points Brier score was **0.09262** versus **0.08671** for the validated production estimate. Its paired change interval was **+0.00208 to +0.01000**. Rebounds changed from **0.15393 to 0.15726** and assists from **0.15711 to 0.15764**. Both intervals included zero. The chronological blend tests covered **996** matched rows per market and showed no clear improvement over production. [Simulation diagnostics](simulation-diagnostics.json)

- A recent-history baseline predicted minutes with **4.63 minutes MAE** versus **5.02** for the simulator. The simulator averaged **2.16 minutes low** and underpredicted three-point attempts by **0.27** per appearance. Three-point-attempt error was higher than the simpler baseline. Its effective field-goal percentage and offensive and defensive rebound count errors were lower than the baseline. The resulting full-game probabilities still did not improve reliably.
- Estimated possession error was **3.12** for the simple baseline and **3.19** for the simulator across 79 games. The regulation-only simulator's points probability errors were greater in the 59 overtime player outcomes than in regulation, but the overtime sample has only three dates. Postgame margin cohorts are descriptive. All 1,631 evaluated rows fell within the recorded-absence cohort, which prevents a matched effect estimate for injury scenarios in this replay. [Simulation diagnostics](simulation-diagnostics.json)

## Defensive and analyst research

The defensive additions summarize observed role and zone coverage, rim and perimeter outcomes, rebounding, free throws and fouls. Absence comparisons use verified boxes and observed prior absences with sample-size minimums. They remain observational. Analyst passages cite saved evidence IDs and carry the source and sample limits, including unverified roles and defensive assignments. AI inference remains manually triggered. The report reads original stored probabilities and reasoning, with prospective grades appended to the existing record.

## Production verification and prospective evidence

The production archive was audited at **12:03 a.m. Central on December 27, 2026**. The worker had been running the V6.3 build. The audit read the final pregame snapshots for **27 games and 54 team-game sides**. All 54 had a fresh submitted team injury report at the cutoff. Of **951** player-game roster rows, **277** carried an explicit player status (223 unavailable, 52 available and 2 uncertain) and **674** were unreported. The most recent publication used was **9:00 p.m. Central on December 26**. All 951 had unknown pregame lineup status. The cache held **67,170** postgame starter rows over **6,680** games and zero projected or confirmed pregame rows. The Dec. 23 isolated projection count is separate from these production facts. [Point-in-time audit](prospective-validation.json)

- **V6.2** archived **5,556** conditions across 27 games. Of those, **3,978** were settled, **1,245** pending and **333** void.
- **V6.3** archived **5,334** conditions across 27 games. Of those, **3,861** were settled, **1,221** pending and **252** void.
- **V6.4** archived **zero** production conditions by the audit cutoff. There were zero V6.4 pairwise or three-edition observations. The V6.4 benchmark results above are historical replays. [Point-in-time audit](prospective-validation.json)

On **3,861 identical settled conditions** across **26 games and three dates**, the V6.2 Brier score was **0.17504** and the V6.3 score was **0.17698**. V6.3 minus V6.2 was **+0.00194**, with a date-block interval of **+0.00002 to +0.00233**. The sample contains three independent date blocks, and the period subset spans two. Log loss was **0.51930 and 0.52415**, respectively, and expected calibration error was **0.01401 and 0.01505**. Full-game Brier was **0.13087 versus 0.13183** on 1,665 pairs. Period Brier was **0.20853 versus 0.21121** on 2,196 pairs. Full-game assists improved **0.14927 to 0.14671** on 555 pairs. First-quarter assists moved **0.18807 to 0.18486**, while first-half assists moved **0.16527 to 0.17392**, each based on 100 pairs over two dates. [Point-in-time audit](prospective-validation.json)

Before reloading the worker, the verified SQLite backup covered the shadow archive, wager tracker and AI research store. The earlier December 23 backup also retained the production forecast and slate databases. V6.4.1 prepared all **ten** pregame period and market combinations locally and calibrated minutes from **2,249** verified rows over **18** dates. This staging made zero provider requests and created no live archive entries.

The complete regression suite finished with **638 passed and four skipped**. The skips cover the optional XGBoost, LightGBM and CatBoost dependencies and the local OCR executable. The suite reproduced both reported failures before the fix, then verified that late, missing and invalid workload clocks produce an empty result. It also checked that a rejected late revision leaves an eligible earlier record in place and that the rotation estimate passes within a floating-point tolerance. The V6.4 forecast, pending, settled and void counts rendered on the standard dashboard at 1,360 and 390 pixels wide.

The previous worker stalled during a midnight report and did not respond to two graceful requests. It had no open database descriptors when it was terminated. The replacement completed its first cycle and emitted a heartbeat at **12:17 a.m. Central on December 27**. The shadow, tracker and AI databases passed SQLite checks, the bankroll reconciled and the three production artifact hashes matched. One recent final box was still unavailable from the usual feed at startup. V6.4 still had zero live captures and the next final-pregame window was **2:25 p.m. Central on December 27**.

The three saved benchmarks and the prospective audit recorded **zero provider requests**. The V6.4 lineup projection uses saved inputs on the existing schedule, the optional bulletin is local, and the stability fixes add no polling loop. The usage ledger counted **zero requests** in the measured five-minute idle baseline and **two requests** in the first five minutes after restart. The standard startup schedule refresh made one NBA CDN request and used the NBA archive fallback after a 403. Prospective comparisons require the same game, subject, period, market, operator, threshold and verified final result in both editions. A missing counterpart yields no paired score.

## Reproduce the saved benchmarks

These commands use local data and the recorded cutoffs. Archive revisions can change a later run's input population.

```bash
.venv/bin/python -m src.phase64.minutes --as-of 2026-12-21T23:45:38.513592+00:00 --output docs/phase64/minutes-benchmark.json
.venv/bin/python -m src.phase64.periods --as-of 2026-12-23T15:42:01.716912+00:00 --output docs/phase64/period-benchmark.json
.venv/bin/python -m src.phase64.simulation --as-of 2026-12-23T15:41:40.764197+00:00 --output docs/phase64/simulation-diagnostics.json
.venv/bin/python -m src.phase64.prospective --as-of 2026-12-27T06:03:11.636755+00:00 --output docs/phase64/prospective-validation.json
.venv/bin/python -m pytest -q -rs
```
