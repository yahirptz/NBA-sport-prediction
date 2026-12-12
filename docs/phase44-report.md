# CourtPredict Phase 4.4 prediction reliability

Development branch `v4.4-prediction-reliability`, from checkpoint `27727de`.

The original suite passed 279 tests with three optional native-library skips before this phase. The implementation retains official predictions, saved claims, evaluations, data revisions, training history and model registry decisions. The production classifiers are the frozen points and assists boosting models and rebounds MLP. Promotion still requires the existing chronological and prospective champion/challenger evidence.

## Verified prospective performance

The audit counted one locked forecast per game, player, threshold and comparison, using the latest recorded evaluation revision. Played cases supplied binary outcomes. Nonparticipation stayed void. The historical and majority comparisons use matched conditions.

| Ledger window | Games | Locked | Scored | Void | Correct | Brier | Log loss | ROC-AUC | F1 | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dec. 10 | 13 | 1,032 | 858 | 174 | 696 | .12982 | .40591 | .86386 | .63839 | .02737 |
| Dec. 11 Cup final | 1 | 90 | 66 | 24 | 55 | .11596 | .35142 | .91413 | .70270 | .14755 |
| Both dates | 14 | 1,122 | 924 | 198 | 751 | .12883 | .40201 | .86801 | .64330 | .02645 |

At 6:55:03 p.m. Central the engine locked snapshot 77 for Spurs–Celtics before its 7 p.m. scheduled tipoff. Final ingestion published a verified box revision and evaluation at 10:45:43 p.m. All 90 official forecasts reached an evaluation state. The 12 shadow combinations resulted in three wins, eight losses and one void. Ten scored under their original exact conditions. One game is insufficient to draw a calibration conclusion.

- **Dec. 10 matched baselines.** Historical hit-rate Brier was .14360 and majority Brier was .19562, compared with production .12982. Production accuracy was 81.12%, but precision was 69.42%, recall 59.09%, balanced accuracy 74.43%, PR-AUC .71247 and negative prediction success 84.82%.
- **Dec. 10 categories.** Points 20+ accuracy was 87.06% alongside 41.30% recall. Rebounds 5+ accuracy was 79.37% and recall 60.00%. Assists 3+ accuracy was 76.92% and recall 66.67%. A large share of easy negatives masks missed threshold hits. The audit CLI includes breakdowns by role, version, threshold, availability and other observed inputs.
- **High probabilities.** On Dec. 10, 31 forecasts in the 90–100% bucket averaged 94.98% and hit 90.32%. Across both dates the 34 forecasts averaged 94.95% and hit 91.18%. This group covers two dates with shared games and players. The gap warrants observation and supplies insufficient support for a general probability cap.
- **Selected individual research.** On Dec. 10, 1,085 of 1,155 scoreable selected positive conditions hit. The same player can contribute multiple nested conditions. This is a selected-pool result, with .05039 Brier and .50 balanced accuracy. It measures different evidence from the entire production ledger.
- **Prospective specialized models.** Dec. 10 Extra Trees free throws made 4+ Brier was .12507 versus .12923 for the historical baseline on 286 cases. Free-throw attempts 5+ was .11170 versus .11284, and double-double was .05389 versus .05353. The rebounds challenger recorded a .00314 Brier improvement on 286 matched cases on one date. Paired day uncertainty is unavailable with one date and each candidate remains in shadow.

Production probability reliability across both dates follows. Each row reports the mean predicted probability and the observed event rate within that band.

| Band | Scoreable forecasts | Mean forecast | Observed |
|---|---:|---:|---:|
| 0–10% | 304 | 4.0% | 3.3% |
| 10–20% | 142 | 14.6% | 9.9% |
| 20–30% | 96 | 24.4% | 25.0% |
| 30–40% | 75 | 34.9% | 29.3% |
| 40–50% | 84 | 44.6% | 42.9% |
| 50–60% | 50 | 54.6% | 50.0% |
| 60–70% | 34 | 64.4% | 58.8% |
| 70–80% | 51 | 74.5% | 72.5% |
| 80–90% | 54 | 84.6% | 79.6% |
| 90–100% | 34 | 94.9% | 91.2% |

## Minutes and participation

The gradient-quantile option won the earlier Feb. 19–Mar. 15 selection window. Its final historical comparison covered 6,575 played box rows on 39 dates from Oct. 20 to Nov. 29, 2026. Point models trained through Mar. 15 with a 25,000-row fit cap, and baselines needing residual intervals used Mar. 16 through Apr. 12. The archived seed reconstructs features from earlier appearances. This evidence is historical and distinct from genuinely saved pregame forecasts.

| Method | MAE in minutes | RMSE in minutes | Bias in minutes | Nominal 80% coverage |
|---|---:|---:|---:|---:|
| Weighted recent mean | 5.268 | 6.846 | +0.977 | 81.69% |
| Phase 4.3-style ridge | 5.022 | 6.467 | +0.495 | 82.34% |
| Role-feature ridge | 4.879 | 6.245 | +0.449 | 82.89% |
| Recency-weighted role ridge | 4.882 | 6.250 | +0.473 | 82.72% |
| Random forest | 4.869 | 6.205 | +0.373 | 82.97% |
| Extra Trees | 4.883 | 6.223 | +0.450 | 83.09% |
| Ridge/tree ensemble | 4.829 | 6.167 | +0.390 | 83.13% |
| Histogram gradient boosting | 4.794 | 6.116 | +0.256 | 83.79% |
| Gradient quantiles, median | 4.697 | 6.132 | −0.013 | 79.30% |

Gradient quantiles reduced MAE against the weighted baseline by 0.572 minutes, with a day-clustered 95% interval of −0.697 to −0.459. Histogram boosting had slightly lower RMSE than gradient quantiles. A separate fixed ridge produced expanding-fold projected-minute features for downstream experiments. Weighted residual mixtures report minute distribution means, medians, intervals and reduced or expanded role probabilities. The gradient-quantile point is the median. Optional XGBoost, LightGBM and CatBoost were unavailable in the pinned local environment.

Genuine official outcomes on the Dec. 10 slate gave the saved minutes estimate MAE 4.900 and 76.33% nominal-80% coverage across 283 matched appearances. The existing shadow ridge scored MAE 4.234, RMSE 5.284 and 84.97% coverage across 286, versus matched recent-mean MAE 4.276 and RMSE 5.544. A separate three-date availability audit verified 596 explicitly identified roster cases. Zero of 144 confirmed-unavailable players appeared, 19 of 21 confirmed-available players appeared and 353 of 431 with unreported availability appeared. The historical appearance index lacks sufficient point-in-time roster denominators for a separate fitted participation model. Eligible player projections remain conditional on participation, and the ledger voids verified nonparticipation.

## Statistical distributions and calibration

The comparison used 45,575 earlier fit rows through Feb. 28, 2,509 March 1–15 rows for count dispersion, 4,722 Mar. 16–Apr. 12 rows split further for calibrator fit and selection, and the same 6,575 Oct.–Nov. holdout appearances. The simulator draws minutes, shooting attempts, bounded conditional makes and separate offensive and defensive rebounds. It preserves points, made-shot, free-throw and combined-stat identities in every draw. Separate shot attempts and efficiency are box-score measurements. Player tracking remains unavailable for verified chances, touches, pass opportunities and drives. The experiment limits minutes to regulation. It is a player distribution experiment and does not jointly allocate complete team shots, minutes or points.

| Condition | Direct ridge MAE | Component MAE | Direct residual Brier | Fixed-minutes Poisson Brier | Variable-minutes count Brier |
|---|---:|---:|---:|---:|---:|
| Points 20+ | 4.556 | 4.895 | .08237 | .09160 | .09194 |
| Rebounds 5+ | 1.876 | 1.887 | .16418 | .16309 | .16259 |
| Assists 3+ | 1.335 | 1.340 | .15579 | .15425 | .15326 |
| Three-pointers made 2+ | .894 | .902 | .17989 | .16911 | .16940 |
| Free-throw attempts 5+ | 1.640 | 1.642 | .10317 | .10212 | .10064 |
| Free throws made 4+ | 1.346 | 1.355 | .11383 | .11105 | .10990 |
| Offensive rebounds 2+ | .881 | .884 | .17557 | .16736 | .16655 |
| Defensive rebounds 4+ | 1.512 | 1.517 | .16301 | .16213 | .16159 |
| Blocks 1+ | .516 | .518 | .20651 | .18804 | .18724 |
| Steals 1+ | .711 | .713 | .24623 | .22724 | .22533 |
| Turnovers 2+ | .913 | .914 | .18809 | .17796 | .17826 |
| PRA 25+ | 6.007 | 6.314 | .10437 | .10976 | .11117 |

Component point estimates generally trailed the direct models. Example 80% interval coverages were 84.26% for points, 89.66% for rebounds and 91.45% for assists, compared with 80.20%, 79.22% and 81.51% for the matched direct residual intervals. The discrete low-count intervals are often wider than needed. The CLI also reports field goals and attempts, two-point attempts and makes, three-point attempts, rebound splits, minutes, and other combined categories across multiple thresholds.

Platt, isotonic, beta and temperature calibrators fit separate dates and preserve threshold ordering. Artifacts carry the source model version and reject same-period application. Selection used Mar. 30–Apr. 12 only, after the Mar. 16–29 calibration partition. Holdout comparisons apply day-cluster uncertainty with a multiple-comparison adjustment. The table reports category-level results pooled across predeclared thresholds, so cases repeat within the same appearance.

| Category and selected method | Pooled forecasts | Raw Brier → calibrated | Raw log loss → calibrated | Raw ECE → calibrated | ROC-AUC | Raw F1 → calibrated |
|---|---:|---:|---:|---:|---:|---:|
| Points, Platt | 32,875 | .09347 → .09374 | .30009 → .29767 | .01525 → .01829 | .90165 | .61476 → .62385 |
| Rebounds, raw | 26,300 | .11785 → .11785 | .38025 → .38025 | .00882 → .00882 | .89082 | .69202 → .69202 |
| Assists, beta | 26,300 | .11284 → .11283 | .35936 → .35305 | .00796 → .00768 | .89852 | .68979 → .68921 |
| Free-throw attempts, Platt | 26,300 | .12736 → .12716 | .42220 → .40296 | .02152 → .02134 | .85989 | .57640 → .61340 |
| Three-pointers made, beta | 26,300 | .13288 → .13294 | .41648 → .41041 | .00967 → .01066 | .86052 | .63419 → .63419 |

These are comparisons of experimental distributions. The frozen production models have genuine prospective scores above. The results support further testing of selected thresholds, especially when the count distribution better reflects skew. The mixed calibration results provide no deployment basis for the calibrators.

## Basketball context, team models and joint selections

The team candidate adjusts offense and defense per 100 possessions for opposing quality using only earlier verified boxes. On Nov. 24–Dec. 10, 97 games across 15 dates, home-win Brier was .23772 for basic score history, .23655 for existing rates/rest, .23791 for adjusted ratings and .28354 for Elo. For adjusted minus existing Brier, the paired 95% interval was −.00764 to +.01124. Margin MAE went from 11.148 to 11.218 and total MAE from 13.811 to 13.969. On 258 games in the earlier Oct. 20–Nov. 23 check, adjusted team total MAE improved from 15.889 to 15.200 while win Brier worsened from .21435 to .22110. The adjusted model remains experimental.

The Phase 4.3 ablation reproduced earlier trends, box-based opportunity proxies, role history, estimated opponent rates and dated offensive/defensive shot context under different historical windows. The full multiple-feature variant improved rebounds Brier by .00147, worsened points by .00092 and worsened assists ECE. The new experiments add explicit conditional counts, projected-minute dispersion and opponent quality-adjusted team features. Point-in-time lineups, teammate availability, shot openness and directly observed defender assignments remain too sparse for a controlled current-season ablation. The earlier full feature comparison remains available. [Phase 4.3 ablation results](../results/tables/phase43-context-benchmark.csv)

The Dec. 11 saved contextual report audit recomputed 219 factual split claims from 23,413 saved observation references and checked their source clocks. All 219 matched. The updated discovery requires a Holm-adjusted result on both earlier discovery and later validation for confirmation. Directional agreement alone remains exploratory. None of the audited split families passed both stages.

Dec. 10 joint research preserved 120 settled selections in the nonmonetary shadow ledger, with 18 successful and 102 unsuccessful outcomes. Of the 115 cases scoreable under their original conditions, mean probability was 26.42% and observed success was 15.65%. Linked Brier was .13784 versus .13831 for the exact same sets of independent marginals. Matching changes in the joint calculation moved mean probability by about 0.11 percentage points. The scoreable pool reused just 43 distinct conditions and seven were player conditions. Game total conditions scored one of nine distinct cases and player conditions two of seven. These are small, selected, dependent samples.

The revised historical replay uses the live statistical selector, including the shrinking slate at successive earliest-tipoff locks. It supplies prior-history eligibility proxies when dated rosters or injuries are unavailable. On Jan. 1–Apr. 12 it selected 1,387 combinations across 24 dates and 137 games. It scored 1,143 and used 453 on ten held-out dates after the fit period. The unlinked alternative selected using earlier data worsened holdout Brier and calibration on the same cases.

| Jan.–Apr. replay holdout, 453 combinations | Brier | Log loss | ECE |
|---|---:|---:|---:|
| Existing linked simulation | .20786 | .60195 | .03378 |
| Earlier-selected independent linkage alternative | .20881 | .60419 | .03733 |

The paired change was +.00096 with a day-clustered 95% interval from −.00024 to +.00231. A separate Nov. 24–Dec. 10 replay selected 748 across 14 dates and 67 games, with 678 scored and 253 on the final six dates. The earlier selection retained the existing dependence model. Weaker linkage comparisons were inconclusive in Brier and worsened ECE. The two genuine Dec. 10–11 slates have 132 saved combinations, 125 scoreable, mean forecast 26.57% and observed success 16.80%. There are too few recorded dates for a prospective joint calibrator, especially for four- and five-condition sets. Combination arithmetic now rejects inconsistent shot counts and points at scenario construction.

## Data, errors and learning

The existing public NBA stats archive supplied a current-season file after the official CDN returned HTTP 403 during normal collection. Verified production import added 215,261 play-by-play events and 72,879 located shots for 416 games from Oct. 3 through Dec. 11. Six other completed games failed exact final score verification. The historical baseline remains 588,785 events and 219,160 located shots, and historical observed defenders cover 240,839 rows through Apr. 12. New receipts retain their actual Dec. 11 timestamp. Earlier predictions cannot consume newly obtained observations. The existing public archive publishes substitutions and shot coordinates, and the NBA publishes tracking summaries separately. Raw current-season tracking, rebound chances, potential assists, drives, touches and defender assignments still lack a verified local source. [Public archive and access documentation](https://github.com/llimllib/nba_data) · [Event and rotation schema](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md) · [NBA Stats categories](https://www.nba.com/stats/quicklinks)

The production import also recovered 31,280 verified player stints across 407 games. Fifteen other games failed completeness, provider verification or matching actual minutes, points or plus-minus. Existing reconstruction verified 13,092 historical five-player stints across 384 games. Those are retrospective rotation observations and carry no predicted starter designation. Two bounded free HTTP responses supplied the new event and rotation data. The imports reused those responses and issued zero further requests.

The automatic collector checks one current-season event archive batch per worker day through the existing lock, budget and persistent cache. Startup, morning refresh and reconciliation can recover recent missing advanced records from verified final boxes. A guard protects imminent pregame windows. Rotation imports use the documented operator command on their separate published season file. [Historical archive](https://github.com/jsierrahoopshype/nba-data-archive)

The new error archive keys records by official snapshot, box revision and prediction ID. It keeps measured playing-time and shot-attempt residuals separate from conversion discrepancies, verified participation and game environment. The implementation preserves a reference to original forecast, features and research records. It withholds unavailable tracking comparisons, checks historical cohort sizes across game dates, and stores drift advisories for review. The existing Phase 3 learning supervisor still owns challenger comparisons and rollback. The initial error snapshot found only three scoreable dates per production version before the Cup final. Live retention and final counts are included below.

The Dec. 11 3 a.m. Central run completed six player challenger fits after 12 new games and 266 verified appearances in 57.7 seconds. A subsequent manual run retained six earlier matching versions after a 26.1-second comparison. None qualified for promotion. The actual lifecycle evidence includes schedule refresh, cutoff features, official lock, verified final capture, grading, report generation, candidate fitting and comparison. The isolated two-game simulation separately generated 328 individual research outcomes, evaluated 576 Phase 2 forecast rows, recorded 72 reliability rows across two games, locked 40 shadow combinations and verified 12 partial settlements after the first game. It exercised training readiness, a candidate comparison and a valid rejection. The fixture used zero external requests or production writes. Existing lifecycle tests cover successful promotion and rollback under qualifying evidence.

The minutes benchmark bounded fits to two CPU threads and 25,000 rows per fit. Its last recorded model experiment took 9.5 seconds and the process peak was 1.62 GiB, including data preparation. The component benchmark used two threads, 300 draws per holdout appearance and 10.3 seconds. The two joint rehearsals took approximately 11 and 7 seconds. The new team benchmark took about 0.8 seconds for the later window. No dedicated GPU or new dependencies were required.

The gradient-quantile artifact staged at 10:57 p.m. Central on Dec. 11 uses 24,915 fit rows through Mar. 15, 2026. The existing predictor loads compatible metadata and saves new projections as shadow after the registration time. It bypasses the artifact for earlier snapshots. A read-only run against the next scheduled game produced 26 shadow projections and verified all 78 original production probabilities were identical. That run created no official forecast. Official final evaluations will compare the shadow's matched residuals, day-level MAE differences and interval coverage before considering promotion.

The production worker restarted at 10:59 p.m. Central. Startup verified zero missing and zero incomplete completed games through Dec. 11 and completed its advanced check. Its first Phase 4.4 archive run retained 1,434 official forecast records across 18 games, including 1,167 saved minutes comparisons and 1,272 team score comparisons. The three frozen versions had only four scored dates, and zero recurring cohorts met the multi-date requirement. The worker was running in Economy mode at the final check, and the dashboard health endpoint responded.

Production transport logs recorded 68 attempts and 61 successes on Dec. 10, and 72 attempts and 46 successes on Dec. 11. No sportsbook provider transport or paid credits appeared. The two separately measured public archive requests described above were successful and free. Research, benchmarks, cache imports, the read-only forecast check and the simulated lifecycle made zero external requests.

The final saved-code regression suite passed 307 tests with three optional native-library skips. The existing macOS thread detection warning remained. `git diff --check` passed.

## Production readiness

| Model or category | Readiness | Evidence |
|---|---|---|
| Frozen points 20+, rebounds 5+ and assists 3+ | Validated production | Existing model selection and genuine scored records |
| Gradient-quantile minutes | Promising challenger | Improved archived holdout MAE with nominal interval coverage near 80% |
| Extra Trees rebounds, FTA and FTM | Promising challenger | Some matched prospective improvement, currently concentrated on one date |
| Custom thresholds, counted opportunities and conversion | Experimental research | Coherent bounds, mixed threshold scores and incomplete prospective history |
| Threes, steals, blocks, turnovers, rebound splits, attempts, combined categories | Experimental research | Historical comparisons completed and prospective promotion evidence remains limited |
| Team score, moneyline, margin and total | Experimental research | Competing models show inconsistent out-of-time gains |
| Individual participation and assignment models | Insufficient data | Missing contemporaneous dated roster, rotation and tracking evidence |
| Points component replacement and weakened joint linkage | Failed comparative validation | Worse point and joint scores than the matched references |

## Reproduce and operate

Run these commands from the checkout using the pinned local environment. The audit and benchmark commands below use local data. The published-season command uses the shared provider budget and cache.

```sh
.venv/bin/python -m src.phase42 status
.venv/bin/python -m src.phase44.audit --start 2026-12-10 --output /tmp/cp44-live-audit.json
.venv/bin/python -m src.phase44.errors --destination /tmp/cp44-errors
.venv/bin/python -m src.phase44.minutes --output /tmp/cp44-minutes.json --projections /tmp/cp44-minutes-projections.parquet
.venv/bin/python -m src.phase44.shadow_minutes --root data/phase1 --threads 2
.venv/bin/python -m src.phase44.components --minutes /tmp/cp44-minutes-projections.parquet --output /tmp/cp44-components.json --samples 300
.venv/bin/python -m src.phase44.team --output /tmp/cp44-team.json
.venv/bin/python -m src.phase44.joint --slates 24 --games 6 --samples 1500 --out /tmp/cp44-joint.json
.venv/bin/python -m src.phase42 published-events 2026-27
.venv/bin/python -m src.phase42 published-rotations 2026-27
.venv/bin/python -m src.phase42 advanced-status
.venv/bin/python -m src.phase42 simulate --destination /tmp/cp44-simulation
.venv/bin/python -m pytest -q
```

Use one `.venv/bin/python -m src.phase42 start` process, or one `serve` process with an independent `dashboard`. `status` reports the running worker. The model registry and rollback commands remain documented in the [README](../README.md).
