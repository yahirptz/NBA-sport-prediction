# CourtPredict Phase 4.5 implementation report

December 12, 2026 · America/Chicago · branch `v4.5-advanced-tracking-joint-reliability` from checkpoint `0c42fb9`

CourtPredict now stores revision-verified play-by-play opportunity profiles, collects prospective rebounds and assists challenger forecasts, and preserves research expectations for grading against verified results. The production points 20+, rebounds 5+ and assists 3+ classifiers still supply official probabilities. The team and joint alternatives remain experimental. Combination research is prospective paper testing.

The initial regression checkpoint had 307 passing tests and three optional skips. The pre-change Dec. 10–11 ledger had 1,122 locked forecasts, 924 scored forecasts and 198 voids. It recorded 751 correct outcomes, 81.28% accuracy, .747 balanced accuracy, .86801 ROC-AUC and .12883 Brier. Forecast quality below uses unchanged, matched condition sets.

## Advanced data and opportunity reconstruction

The Dec. 12 operating check at 8:19 p.m. Central found 423 completed games with two verified team boxes for 2026–27, including preseason. The preceding season has 1,230 verified finals. The table reports the latest committed records and counts missing games against those same denominators. Player rotations and five-player lineup stints are different data units.

| Evidence | Stored rows across both seasons | 2025–26 covered / missing | 2026–27 covered / missing | Latest game |
|---|---:|---:|---:|---|
| Play-by-play events | 804,536 | 1,229 / 0.08% | 417 / 1.42% | Dec. 12, 2026 |
| Located shots | 292,216 | 1,230 / 0.00% | 417 / 1.42% | Dec. 12, 2026 |
| Observed historical defender matchups | 240,839 | 1,230 / 0.00% | 0 / 100% | Apr. 12, 2026 |
| Published, locally verified player rotation stints | 31,280 | 0 / 100% | 407 / 3.78% | Dec. 11, 2026 |
| Verified five-player lineup stints | 50,630 | 1,159 / 5.77% | 385 / 8.98% | Dec. 12, 2026 |
| Play-by-play-derived player opportunities | 34,180 | 1,151 / 6.42% | 398 / 5.91% | Dec. 12, 2026 |
| Direct optical tracking and unavailable categories below | 0 | 0 / 100% | 0 / 100% | Unavailable |

The latest verified current-season event and shot batch arrived at 8:16:22 p.m. Central on Dec. 12. It added 490 events and 177 located shots, and the local reconstruction added 33 five-player lineup stints and 25 player-game opportunity rows from Milwaukee–Memphis. Published rotation stints were last retrieved at 10:52:09 p.m. Central on Dec. 11. Historical defender records were last retrieved at 10:42:58 p.m. Central on Dec. 4, while their most recent game remains Apr. 12. The cutoff-filtered registry displays the conservative set available to pregame readers. Its raw-event counts can lag fully validated same-day storage when an explicit completion timestamp is unavailable.

- **Bill Mill NBA Data** documents public query and download access for its incrementally published season assets. CourtPredict uses the locally validated event, shot and player rotation records. The existing event and rotation releases contain no optical tracking fields. [Public access instructions](https://github.com/llimllib/nba_data#query-everything-from-one-url) · [Published field definitions](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md)
- **HoopsMatic NBA Data Archive** supplied the historical event, shot and defender records. The publisher releases these assets under Apache-2.0. The archived defender possessions describe historical observed matchups. Current defender assignments remain unavailable. [Archive and license](https://github.com/jsierrahoopshype/nba-data-archive)
- **NBA Stats and NBA CDN** publish player-tracking categories and game feeds. One authorized normal request for the current-season player-tracking box of game `0022601226` at 3:04 p.m. Central timed out after nine seconds, with zero retries, usable rows or charges. The normal worker also encountered NBA CDN access refusals and used its existing public archive fallback. Bulk reuse rights for tracking remain unverified. [NBA Stats source catalog](https://www.nba.com/stats/quicklinks)
- **SportVU mirror and Ramiro Bentes archive** were investigated for historical research. The former documents a partial 2015–16 optical sample, and the latter documents historical play-by-play, possessions and lineups. Data redistribution permission and useful current-season tracking coverage remain unverified for those candidates. [SportVU mirror](https://github.com/linouk23/NBA-Player-Movements) · [Historical lineup and possession archive](https://github.com/ramirobentes/nba_data)

Direct rebound chances, offensive and defensive rebound chances, contested and uncontested rebound counts, potential and secondary assists, passing and touches, time of possession, drives, paint and post touches, shot types by catch-and-shoot or pull-up status, openness and contests, current matchup possessions, pick-and-roll, isolation and transition classifications remain unavailable. They retain explicit missing-data status. Reconstructed exposures provide opponent and teammate misses, teammate makes, verified field-goal and free-throw attempts, team scoring while confidently on court and selected other identifiable events. They represent on-court opportunities derived from event and lineup records. Opponent misses are a rebound-opportunity proxy. Teammate makes are an assist-opportunity proxy. Full offensive or defensive possessions, physical tracking and future defender identities require separate evidence.

The complete historical replay reconstructed 34,155 player-game rows across 1,548 games in 22.99 seconds with zero external requests. It contributed 24,926 rows for 2025–26 and 9,229 for 2026–27 through Dec. 11. Each accepted game has verified player and team identifiers, the exact final box revision and a trustworthy rotation. The reconstruction cross-checks reported minutes, five players per side and player-level action counts. It keeps offensive and defensive missed-shot exposures, teammate makes, observed attempt and turnover events, and on-court time. It excludes ambiguous assignments around overlapping substitutions and clock boundaries. The historical batch identified 47,920 such events in 2025–26 and 19,131 through Dec. 11 in 2026–27. The historical source left 20,524 team rebound events and 1,679 turnover events without a reliable named player. All 34,155 published replay rows matched their exact box revisions and passed the own-count checks.

Pace counts based on counted box or event inputs are estimates. Total possessions, proximity to the ball, potential assists, drives, touches, contest distances and a defender matchup require their own published evidence. Teammate makes and on-court opponent misses are exposure proxies, with no attribution to the player who could have assisted or rebounded. A scoring-possession replay that assigns individual paths or ball tracking remains unavailable.

The store appends revised evidence when a final box, event file or verified rotation changes and records source lineage and materialization time. Previous observations remain readable at their original cutoff. Pregame features require evidence available by the cutoff, and production shadow eligibility also requires local materialization by that cutoff. Historical replay reconstructs earlier game appearances in date order. The local receipts for the historical bulk archive postdate the evaluation period, so that replay measures retrospective feature behavior. For example, the Spurs–Celtics Cup game supplied zero opportunity rows at its Dec. 11 6:55 p.m. original cutoff, and supplied 22 after its 10:52 p.m. archive receipt.

## Player projections and probabilities

The matched holdout was Oct. 20 through Nov. 29, 2026, with 5,954 played appearances on 39 game dates. There were 6,307 eligible holdout appearances before requiring all feature sets. Training used 17,424 earlier appearances from Nov. 1, 2025 through Feb. 28, 2026. Dispersion and model selection used 2,468 March 1–15 cases. A subsequent 4,638 appearances from March 16 through April 12 supplied earlier interval and calibration work. Calibration fitting and selection used distinct consecutive slices within that period. Every arrow in the table compares a box-history ridge to the combined model on the same holdout cases. Intervals in the last column are paired by game date, and negative Brier changes favor the challenger.

| Player condition | MAE | RMSE | Brier | Log loss | ROC-AUC | ECE | 80% interval coverage | Paired Brier difference, 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Points ≥20 | 4.677 → 4.604 | 6.043 → 5.968 | 0.08659 → 0.08599 | 0.2883 → 0.2843 | 0.8851 → 0.8884 | 0.0214 → 0.0216 | 80.1% → 80.2% | [-0.00122, -0.00009] |
| Rebounds ≥5 | 1.914 → 1.889 | 2.515 → 2.500 | 0.17094 → 0.16915 | 0.5247 → 0.5179 | 0.8075 → 0.8106 | 0.0477 → 0.0310 | 78.2% → 79.6% | [-0.00289, -0.00055] |
| Assists ≥3 | 1.367 → 1.348 | 1.839 → 1.827 | 0.16403 → 0.16174 | 0.5121 → 0.5049 | 0.8317 → 0.8360 | 0.0636 → 0.0569 | 80.7% → 80.9% | [-0.00335, -0.00135] |
| Threes made ≥2 | 0.930 → 0.915 | 1.264 → 1.247 | 0.18446 → 0.18092 | 0.5572 → 0.5461 | 0.7805 → 0.7900 | 0.0681 → 0.0700 | 78.6% → 78.6% | [-0.00469, -0.00242] |
| Three-point attempts ≥5 | 1.540 → 1.523 | 2.077 → 2.056 | 0.14882 → 0.14715 | 0.4583 → 0.4537 | 0.8509 → 0.8552 | 0.0414 → 0.0486 | 79.4% → 79.9% | [-0.00227, -0.00107] |
| Free-throw attempts ≥5 | 1.673 → 1.640 | 2.300 → 2.275 | 0.10914 → 0.10722 | 0.3650 → 0.3568 | 0.8320 → 0.8402 | 0.0435 → 0.0397 | 78.2% → 78.7% | [-0.00243, -0.00136] |
| Free throws made ≥4 | 1.378 → 1.351 | 1.936 → 1.918 | 0.11864 → 0.11727 | 0.3942 → 0.3876 | 0.8203 → 0.8264 | 0.0433 → 0.0455 | 77.5% → 78.4% | [-0.00194, -0.00082] |
| Blocks ≥1 | 0.531 → 0.523 | 0.741 → 0.736 | 0.20712 → 0.20429 | 0.6316 → 0.6261 | 0.6996 → 0.7065 | 0.0642 → 0.0678 | 75.9% → 76.0% | [-0.00413, -0.00160] |
| Steals ≥1 | 0.726 → 0.725 | 0.939 → 0.938 | 0.23505 → 0.23455 | 0.6819 → 0.6751 | 0.6667 → 0.6681 | 0.0607 → 0.0621 | 79.4% → 78.4% | [-0.00142, +0.00058] |
| Turnovers ≥2 | 0.938 → 0.923 | 1.222 → 1.203 | 0.18957 → 0.18624 | 0.5747 → 0.5636 | 0.7682 → 0.7765 | 0.0526 → 0.0545 | 77.7% → 77.6% | [-0.00479, -0.00187] |
| Offensive rebounds ≥2 | 0.912 → 0.898 | 1.226 → 1.217 | 0.17771 → 0.17556 | 0.5677 → 0.5555 | 0.7367 → 0.7438 | 0.0396 → 0.0409 | 77.3% → 77.2% | [-0.00320, -0.00098] |
| Defensive rebounds ≥4 | 1.553 → 1.527 | 2.030 → 2.013 | 0.17113 → 0.16829 | 0.5216 → 0.5124 | 0.7954 → 0.8013 | 0.0486 → 0.0415 | 79.5% → 80.7% | [-0.00369, -0.00193] |
| Field-goal attempts ≥10 | 2.759 → 2.707 | 3.549 → 3.492 | 0.12378 → 0.12139 | 0.3976 → 0.3903 | 0.8951 → 0.8988 | 0.0459 → 0.0395 | 80.8% → 81.5% | [-0.00383, -0.00128] |
| Field goals made ≥5 | 1.778 → 1.756 | 2.284 → 2.253 | 0.15250 → 0.15004 | 0.4776 → 0.4693 | 0.8462 → 0.8514 | 0.0638 → 0.0594 | 79.7% → 80.3% | [-0.00352, -0.00154] |
| Points + rebounds + assists ≥25 | 6.098 → 5.998 | 7.794 → 7.688 | 0.10982 → 0.10884 | 0.3567 → 0.3513 | 0.8870 → 0.8896 | 0.0323 → 0.0240 | 79.9% → 81.0% | [-0.00169, -0.00030] |
| Points + rebounds ≥25 | 5.606 → 5.509 | 7.173 → 7.082 | 0.09410 → 0.09330 | 0.3085 → 0.3038 | 0.8816 → 0.8850 | 0.0208 → 0.0185 | 80.4% → 80.6% | [-0.00147, -0.00002] |
| Points + assists ≥25 | 5.136 → 5.058 | 6.622 → 6.536 | 0.07506 → 0.07475 | 0.2514 → 0.2484 | 0.9051 → 0.9073 | 0.0230 → 0.0212 | 79.8% → 81.0% | [-0.00092, +0.00020] |
| Rebounds + assists ≥8 | 2.642 → 2.594 | 3.415 → 3.381 | 0.15995 → 0.15754 | 0.4908 → 0.4830 | 0.8308 → 0.8350 | 0.0442 → 0.0320 | 79.0% → 79.8% | [-0.00358, -0.00144] |
| Steals + blocks ≥2 | 0.951 → 0.943 | 1.232 → 1.226 | 0.20196 → 0.20067 | 0.6006 → 0.5964 | 0.6898 → 0.6955 | 0.0391 → 0.0397 | 79.3% → 80.2% | [-0.00214, -0.00027] |

The rebound opportunity-only variant gave .16913 Brier versus .16997 using minutes features alone, with a paired 95% change interval of [−.00130, −.00036]. The two-stage rebound proxy gave .17025. For assists the combined model gave .16174 versus .16239 with minutes alone, and its incremental interval [−.00146, +.00002] crossed zero. The two-stage assist proxy gave .16217. The points quantile challenger reached MAE 4.583 and RMSE 6.013, with 90.0% coverage for a nominal 80% interval and .08673 Brier on 20+. Negative-binomial variants reached Brier .10536 for five free-throw attempts, .11523 for four makes and .19255 for one block. The hurdle variant scored .22753 for one steal and .18325 for two turnovers. Those distribution results remain comparative research. The benchmark also tests minutes, opponent role, rotation and historical shot-zone groups individually. It took 19.35 seconds on two CPU threads.

The calibration comparison picked a method on March data before scoring the later holdout. Pooled threshold Brier moved from .08963 to .08934 for points, .11766 to .11640 for assists, .14145 to .13899 for threes, .13221 to .12957 for free-throw attempts and .14315 to .13817 for free throws made. Rebounds changed from .121208 to .121208 at six displayed decimals. Pooled ECE moved from .01392 to .00955 for points, .02294 to .00745 for assists, .03392 to .01111 for threes, .03843 to .01129 for free-throw attempts and .04851 to .01214 for makes. Rebounds ECE was .01553 before and after. The report command emits reliability buckets by threshold, log loss, AUC and same-date ablations. The live audit also breaks the frozen ledger down by role, direction, model version and availability. Evaluated thresholds include integer equality and half-point over and under. Support and complements come from the same distribution. Individual tail probabilities remain research.

The separate production shadow candidate is narrower than the ablation benchmark. It is limited to the exact existing rebounds 5+ and assists 3+ official conditions. Its historical match included 15,902 fit, 4,370 calibration and 6,114 later holdout rows across 39 dates. Rebounds Brier moved from .16772 to .16740 with a paired change interval of [−.00086, +.00020]. Assists moved from .15790 to .15739 [−.00093, −.00006], with ECE increasing from .02309 to .02485. The measured Brier change is below the promotion threshold. The artifact was staged at 3:16 p.m. Central in 3.56 seconds. Its immutable ID is `42999c8f866236b15c749cabb648a2b53edabbd3b6d03a077abe075bf767e2f2`.

## Minutes, rotation and availability

The archived minutes comparison matched 6,575 played appearances on 39 dates from Oct. 20 through Nov. 29, 2026. The gradient quantile median reduced MAE by .572 minutes versus the weighted baseline, with a paired day interval of [−.697, −.459] minutes. Histogram boosting had lower RMSE than the gradient quantile median. Minute estimates are conditional on participation and retain actual participation and availability evidence separately.

| Minutes model | MAE | RMSE | 80% interval coverage |
|---|---:|---:|---:|
| Weighted recent mean | 5.268 | 6.846 | 81.69% |
| Phase 4.3-style ridge | 5.022 | 6.467 | 82.34% |
| Histogram gradient boosting | 4.794 | 6.116 | 83.79% |
| Gradient quantile median | 4.697 | 6.132 | 79.30% |

The existing shared draw path attaches each simulated player's statistics to that player's sampled minutes and keeps the same draw for related conditions. The marginal ablation evaluates the effect of a better minutes feature. A complete team rotation simulator that enforces 240 player-minutes while allocating all possessions across every player remains experimental. Historical roster and injury receipts still lack sufficient denominators for a separate, chronologically validated participation model. Verified scratches and late lineup news stay in the existing availability path, and verified nonparticipation remains void.

## Team score and outcome research

The later comparison used 52 verified regular-season finals, Dec. 1–11 across nine dates. The larger diagnostic used 619 finals across 80 dates from Jan. 16 through Apr. 12. Shared draws produce integer home and away scores, signed spreads, totals and push probabilities. The pace estimate uses observable box inputs. Tests verify complement, away spread sign and push handling. Recent opponent-adjusted pace did worse for win probability and point margin. The recent total MAE change was −.153 points, with a paired interval of [−.782, +.488]. Simple shared pace worsened recent home-win Brier by .00090 [−.00051, +.00198]. The older opponent-adjusted win Brier change was −.00649 [−.01032, −.00220], and older margin MAE changed by −.253 points [−.410, −.067]. Both windows leave team model promotion unsupported.

| Dec. 1–11 comparison | Original rates and rest | Opponent-adjusted pace and efficiency |
|---|---:|---:|
| Home-win Brier / log loss / AUC / ECE | .24339 / .68067 / .61556 / .13404 | .25195 / .69832 / .59704 / .17936 |
| Home −4.5 Brier / log loss / AUC / ECE | .23209 / .65572 / .62673 / .10604 | .23858 / .66768 / .59601 / .16894 |
| Total over 225.5 Brier / log loss / AUC / ECE | .24357 / .67903 / .63852 / .14327 | .23676 / .66435 / .68148 / .11349 |
| Home score MAE / RMSE / 80% coverage | 10.253 / 12.674 / 78.85% | 9.867 / 12.296 / 76.92% |
| Away score MAE / RMSE / 80% coverage | 7.927 / 9.733 / 88.46% | 8.078 / 9.875 / 90.38% |
| Margin MAE / RMSE / 80% coverage | 11.447 / 14.854 / 84.62% | 11.560 / 15.064 / 84.62% |
| Total MAE / RMSE / 80% coverage | 13.949 / 17.032 / 84.62% | 13.796 / 16.446 / 84.62% |

The older opponent-adjusted model reached .19354 home-win Brier versus .20003 for rates and rest and .19349 for Elo. Elo had .29272 on the recent set. Team models ran 1,200 draws per game in .91 seconds for the recent window and 1.59 seconds for the larger one, at process peaks of about 368 and 365 MiB.

## Joint evidence and simulation precision

The independent audit regraded 307 legs and all 132 selected Dec. 10–11 sets. Among 125 resolved original conditions, the mean forecast was 26.57% and 16.8% won. Original Brier and log loss were .14480 and .46372. The product of the same saved marginals gave .14357 and .46083, and retained 97.5% of the aggregate forecast gap. The 125 records formed only two connected game blocks, of sizes 115 and 10, with a block-size effective count of 1.17. The overlap makes the observed shortfall insufficient for a prospective calibration decision.

There were 50 unique selected scoreable conditions. Their mean forecast was 52.97% and 40.00% hit. Matching on market, stat, line, operator and probability band covered 45 of those legs. Their mean forecast and hit rate were 53.05% and 40.00%, while their matched nonselected pool averaged 53.24% and 54.63%. Selected Brier was .22924 and the matched nonselected weighted Brier was .24596. Selection preserves dependencies and covariates that the matching cannot remove. Team game totals hit 1 of 10 with mean prediction 48.09%. Played player conditions with matched minutes averaged 2.08 fewer actual minutes than projected in a ten-case diagnostic. Five of those cases fell outside their saved intervals. The audit found no equivalent frozen production points, rebounds or assists conditions among those selected shadow legs, so an exact live marginal replacement comparison remains unavailable.

A historical replay ran the existing joint selection path across 64 dates and 349 games with 1,500 scenarios per game. It selected 3,790 conditions, of which 3,230 were scoreable. There were 1,985 distinct earlier calibration legs. The later matched comparison had 1,080 resolved sets over 22 dates with 19.41 weight-effective dates. The donor-weighting experiment addresses marginal calibration while preserving shared samples. A raw half-link ablation and an independent model fitted with the same calibrated marginals are also included in the export. Its weighted half-link variant blends the linked joint with the product of the calibrated marginals. Live scoring continues to use the existing shared-game linkage.

| Later replay | Joint Brier | Log loss | ECE | Brier change vs original, grouped 95% CI |
|---|---:|---:|---:|---:|
| Original linked sampler | .18972 | .56227 | .03946 | Reference |
| Original marginal product | .19212 | .56837 | .02344 | [−.00087, +.00573] |
| Calibrated donor weights with full linkage | .18923 | .56138 | .02785 | [−.00286, +.00199] |
| Calibrated donor weights with half linkage | .18914 | .56113 | .02871 | [−.00306, +.00197] |

The original probability averaged 32.09% and the half-link proposal averaged 30.88%, with 28.15% observed. Of 889 distinct later menu legs, 502 entered selected sets, where forecast minus observed averaged +2.31 percentage points versus +.17 among unselected legs. The exploratory two- to five-leg replay had 1,006 later resolved rows. Original and half-link Brier were .20748 and .20671 on 545 two-leg rows, .15633 and .15470 on 328 three-leg rows, .11612 and .11587 on 112 four-leg rows, and .07239 and .07089 on 21 five-leg rows. The pooled change interval was [−.00312, +.00134]. Five-leg rows span nine dates. The cross-game common score mode selected zero shared weight from 1,381 earlier matched cases. On 665 later cases the raw cross-game Brier was .18191, compared with .18257 using full common-score coupling [−.00012, +.00172]. The replay exports the remaining direction, family, length and reliability metrics. The same-player subset had two rows and was too small for a comparison. Subgroups share underlying slate outcomes, so overlapping group counts are descriptive.

| Dependence group | Resolved sets | Original Brier | Weighted half-link Brier |
|---|---:|---:|---:|
| Same team | 269 | .19531 | .19413 |
| Opposing players | 28 | .16215 | .15380 |
| Same game, other grouping | 116 | .22705 | .22876 |
| Cross-game | 665 | .18191 | .18151 |
| Player only | 234 | .17931 | .17657 |
| Team only | 495 | .18863 | .18934 |
| Mixed player and team | 351 | .19818 | .19725 |

The shared game bank preserves same-player minute draws and exact stat accounting for field goals, points, free throws and rebound splits. It enforces logical implications and contradictions of conditions on every draw. Player-to-team possession, complete lineup allocations and pace/late-game effects remain approximations. Historical reweighting has no role in the production engine until a later genuine prospective comparison justifies it.

The local sample-budget test used three frozen combinations. It reproduced the stored 5,000-draw values. Between-seed ranges were 4.00, 2.00 and 3.54 percentage points at 1,000 draws, .22, .92 and 2.15 at 5,000, .24, 1.03 and .96 at 10,000, .29, .79 and .32 at 25,000, .11, .64 and .09 at 50,000, and .21, .49 and .19 at 100,000 on the three cases. The local adaptive prefix met the ±1-point Monte Carlo tolerance first at 10,000, 25,000 and 25,000 draws. The run took about .93 seconds and 533 MiB process peak. The Full Slate manual combination path can report numerical precision from its cached local bank. Numerical sampling error, model calibration error and uncertain lineup or availability remain distinct. The primary replay took 17.78 seconds and about 1,972 MiB process peak.

## Research feedback and continuous learning

The existing game research includes evidence-backed opportunity descriptions and pregame estimates based on prior verified records. In the first production capture the engine preserved the report ID, original publication time, data cutoff and field-level provenance for 43 claims across two upcoming games. The separate grade is keyed to final box and opportunity revisions so that later receipts can add a measurable result while preserving the original claim. The Learning Activity route renders claims coverage and grade counts alongside existing learning history. The isolated lifecycle independently scored 36 measurable pregame expectations over two games.

The Dec. 12 nightly run completed at 3:31 a.m. Central. It used one newly available game and 20 appearances, fit six challengers in 34.65 seconds and registered no adaptive production promotion. The registry counted 119 versions. Its ridge minutes comparison matched 1,650 played rows over ten dates and reached 4.473 MAE, an improvement of .200 minutes over its matched reference. The decision had zero genuine paired rows. Some classifications missed the .002 minimum Brier gain, a positive paired interval or the required fraction of improving game days. These candidates continue to accumulate evidence under the existing coverage, drift, artifact compatibility and rollback rules. The default comparison requires at least 150 matched prospective rows on five dates as well as historical quality gates.

On the first completed Dec. 12 game, 25 gradient-quantile minute shadows had genuine matched played results. Weighted recent projections gave 4.260 MAE and 6.130 RMSE. Gradient quantiles gave 3.671 MAE, 4.760 RMSE and 88% nominal-80% coverage. This first game supplies one date, which is insufficient for a paired game-day interval. Recent evidence reinforces tracking minutes errors, team totals and calibration separately. The Phase 4.5 opportunity candidate has an exact-condition prospective pair when it is captured with the same player, snapshot, cutoff and evaluation as the live model. The other specialized count models, opponent-adjusted team models and weighted joint variants remain chronological experiments. The original joint and independence probabilities continue to be collected as an ongoing matched paper comparison.

## Production verification and resource use

The worker restarted at 8:15:47 p.m. Central on Dec. 12. It rebuilt the startup checkpoint and found zero missing and zero incomplete finals. Zero completed games or box records needed startup recovery. The same startup ingested the verified Milwaukee–Memphis advanced batch described above. The dashboard was relaunched independently on port 8501 and returned an HTTP success from its health endpoint. A Learning Activity application smoke test loaded current local data with outbound HTTP disabled. It displayed newly available opportunity coverage, saved research expectations and the latest registered challengers.

The eight-game Dec. 12 slate had 657 saved initial production forecasts across all eight games before their scheduled tips. At 8:21 p.m. Central, six games had official locks with 477 player forecasts, 75 scored and 402 awaiting outcomes. The first game had 59 correct forecasts with Brier .13370, log loss .40165, ROC-AUC .860 and ECE .08722. Across Dec. 10–12, 204 distinct paper-testing shadow combinations had been saved at that check. Of the 126 with scoreable original conditions, 22 won and the mean probability was 26.76%. Matched joint Brier was .14555 versus .14431 for the marginal product. The audit independently confirmed 322 comparable leg grades and 133 full-set grades across the window. Reports still record partly resolved and pending conditions.

The managed request ledger counted 68 transports on Dec. 10 with 61 successes, 72 on Dec. 11 with 46 successes, and 64 at 8:21 p.m. on Dec. 12 with 58 successes. The Dec. 12 breakdown at that check was 48 NBA injury requests, 11 public archive requests and five NBA CDN requests. The lone direct tracking probe was outside the managed ledger. No sportsbook provider requests or paid credits were recorded. The reconstructed opportunity refresh and benchmark experiments made zero additional external requests.

At 8:25:05 p.m. Central, Denver–Utah snapshot 99 saved 78 production forecasts and 50 Phase 4.5 shadows. All 50 shadows use the exact production condition and the same 8:25:01 p.m. cutoff, with 25 rebounds 5+ and 25 assists 3+. Its scheduled tip was 8:30 p.m. The first genuine set has zero scored shadow outcomes at this report cutoff. The 8:25 p.m. audit counted 555 final-capture production forecasts across seven games for Dec. 12, with 75 scored and 480 awaiting results. It also counted 185 gradient-quantile minutes forecasts in seven official snapshots, including 25 scored on the first game. The Dec. 10–12 audit had 216 saved shadow combinations, of which 126 were scoreable. Atlanta–Portland has 78 initial production forecasts saved and its 8:55 p.m. final capture remains scheduled ahead of 9 p.m. tip. One existing worker is running in Economy mode.

The first research archive saved at 8:16:29 p.m. Central captured 19 player, team and exposure expectations for Denver–Utah and 24 for Atlanta–Portland. Both referenced preserved reports, and all of their input cutoffs preceded capture and tipoff. The first capture contained 18 play-by-play-derived expectations. The production claim grader shows zero concluded games with pregame Phase 4.5 claims at this cutoff.

The isolated full lifecycle completed 576 Phase 2 prediction evaluations, 328 individual slate evaluations, 40 locked paper combinations, 12 partial first-game combinations and 72 reliability rows. It graded 36 pregame research expectations, exercised candidate readiness and rejection, and wrote zero production records. Existing isolated cases verify successful promotion and rollback under qualifying evidence. The simulation made zero external requests. The final saved-code regression suite passed 334 tests with three optional native-library skips. The macOS physical-core detection warning appeared and joblib used logical cores. `git diff --check` passed.

## Reproduce and operate

Run from the checkout using the pinned environment. These audit and experiment commands use local data. The Phase 4.5 store command can write a new local derived revision if source inputs changed. The shadow command stages an immutable artifact at the specified destination. Use a scratch destination for a replay.

```sh
.venv/bin/python -m src.phase42 status
.venv/bin/python -m src.phase42 advanced-status
.venv/bin/python -m src.phase42 usage
.venv/bin/python -m src.phase42 paper --mode shadow --limit 25
.venv/bin/python -m src.phase45.audit --start 2026-12-10 --end 2026-12-12 --output /tmp/cp45-live-audit.json
.venv/bin/python -m src.phase45.sources --output /tmp/cp45-sources.json
.venv/bin/python -m src.phase45.store
.venv/bin/python -m src.phase45.opportunities --output /tmp/cp45-opportunities.parquet --audit /tmp/cp45-opportunities-audit.parquet
.venv/bin/python -m src.phase44.minutes --output /tmp/cp45-minutes.json --projections /tmp/cp45-minutes-projections.parquet
.venv/bin/python -m src.phase45.marginals --opportunities /tmp/cp45-opportunities.parquet --minutes /tmp/cp45-minutes-projections.parquet --output /tmp/cp45-marginals.json
.venv/bin/python -m src.phase45.shadow --source-root data/phase1 --root /tmp/cp45-shadow-stage --opportunities /tmp/cp45-opportunities.parquet
.venv/bin/python -m src.phase45.team --output /tmp/cp45-team-recent.json
.venv/bin/python -m src.phase45.team --start 2026-01-16 --end 2026-04-12 --output /tmp/cp45-team-history.json
.venv/bin/python -m src.phase45.joint --slates 64 --games 6 --samples 1500 --out /tmp/cp45-joint.json
.venv/bin/python -m src.phase45.joint --slates 64 --games 6 --samples 1500 --lengths 2 3 4 5 --out /tmp/cp45-joint-lengths.json
.venv/bin/python -m src.phase45.precision --limit 3 --out /tmp/cp45-precision.json
.venv/bin/python -m src.phase42 simulate --destination /tmp/cp45-simulation
.venv/bin/python -m pytest -q
```

Use one worker. `.venv/bin/python -m src.phase42 start` starts the combined service, or use `serve` with a separate `dashboard`. Startup recovery and scheduled background ingestion continue through the existing worker. It protects approaching locks, reuses its provider cache and evaluates new finals when verified results arrive. The advanced receipt, opportunity refresh, grading and report worker remain subject to existing Economy mode policies.
