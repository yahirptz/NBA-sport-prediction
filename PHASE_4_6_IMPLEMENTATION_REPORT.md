# CourtPredict Phase 4.6 implementation report

December 13, 2026 · Central time · `v4.6-production-expansion-selection-reliability` · checkpoint `059afd2`

The worker is running Phase 4.6. Its production scope is points 20+, rebounds 5+ and assists 3+. Eleven count-model categories qualified for monitored shadow capture across 32 supported thresholds. Current automatic slate review records an abstention when the model, condition or available data lacks evidence for endorsement. The original forecasts and outcomes remain available for prospective paper evaluation. The registered production models and the historical comparison artifacts are preserved.

## Operational baseline

The pre-change test run passed 334 tests with three optional native-library skips. The first read-only ledger audit at 11:47 p.m. Central on Dec. 12 found 1,752 original Dec. 10–12 production forecasts. It counted 1,254 scored, 276 nonparticipation voids and 222 pending. The NBA CDN returned access refusals on the evening collection path. The existing public archive fallback supplied the remaining verified finals overnight. The next audit at 9:51 a.m. Central on Dec. 13 found all eight Dec. 12 games evaluated under their original snapshots and conditions. Of the 1,752 cumulative forecasts, 1,455 were scoreable and 297 void. The Brier score was .13319, log loss .41215 and ROC-AUC .85905. This is the Dec. 10–12 cohort. The live readiness registry also reports a wider rolling 60-day window.

The archived academic models were trained on 2021–22 through 2023–24, selected on 2024–25 and held out on 2025–26. Points uses histogram gradient boosting with a five-game context window, rebounds uses a 10-game MLP with layers 32 and 12, and assists uses histogram gradient boosting with a 10-game context window. Their stored academic selection Brier scores were .08505, .16250 and .14791. The separate archive extension for 2026–27 matched 6,368 appearances across 286 Oct. 20–Nov. 28 games. Frozen Brier compared with historical hit rate was .08384 vs .08972 for points, .16634 vs .17619 for rebounds and .15211 vs .16411 for assists. These captures support keeping exact-threshold production inference and preserving the original archives. The Phase 4.6 research comparisons use separately matched rows and references. [Academic selection metadata](models/metadata.json) · [Current-season holdout](results/tables/external_validation_2026-27.csv)

The Phase 4.5 checkpoint had 216 saved combinations, 126 scoreable and 22 wins. Their average probability was 26.76% with 17.46% observed. The earlier condition audit measured 52.97% predicted and 40.00% observed across 50 distinct selected conditions. Reproducing the earlier Dec. 10–11 scope gives approximately 97.5% of the aggregate overestimation persisting when the joint probability is replaced by the product of the original marginals. As the Dec. 12 slate resolved, the totals moved to 228 saved combinations, 218 exact-condition scores and 45 wins. Mean probability was 27.24%, observed success 20.64%, Brier .15811 and independence Brier .15486 on those same cases. There were two void records. Eight other settled records had component voids or pushes that prevented assigning a binary score to the original precise condition. The 218 scores cluster into three game blocks of 115, 93 and 10. The block-size weight-equivalent count is 2.16. Among 86 currently scoreable unique selected conditions, the forecast averaged 54.23% and 47.67% hit. The stages and denominators differ from the original preliminary sample.

The genuine Dec. 10–12 team baseline on 22 original snapshots had moneyline Brier .24563 and log loss .68534. Home and away score MAE were 11.08 and 11.32 points, margin MAE 13.46 points and total MAE 16.44 points. Interval coverage for those four outputs was 72.7%, 72.7%, 81.8% and 77.3%. The separate individual research audit counts original experimental menu cases by condition family. Saved point estimates and threshold probabilities are scored separately in the accompanying machine results.

## Player distributions and scope

The historical test matched 6,307 played appearances across 39 dates from Oct. 20 to Nov. 29, 2026. Family fitting used Nov. 1, 2025 through Feb. 20, 2026. The residual, family-selection and calibration windows were Feb. 21–28, March 1–15 and March 16–April 12. Threshold-family selection uses the earlier selection population before calibration. Among the fixed alternatives, the benchmark compares box residual distributions, role-sensitive residual distributions, Poisson, negative binomial, and shared shooting and rebound component draws in the supported families. Minutes and verified play-by-play exposures receive separate matched ablations. Forecasts are conditional on playing. The reconstruction uses earlier event dates for archive matches, and the live worker checks actual local receipt and artifact release timestamps.

Each model emits a normalized distribution over nonnegative integer counts. Calibrating the cumulative model preserves ordered thresholds, exact integer equality and complementary probabilities. The shared component experiment derives shooting makes from attempts and enforces points, rebounds and combined-stat identities in each draw. The validated production scope consists of the exact frozen classifier lines. The Phase 4.6 count distributions are independent marginal experiments and are available as labeled threshold comparisons. The existing linked sampler continues to generate combined research probabilities.

| Exact condition | MAE | RMSE | Brier | Log loss | AUC | Precision | Recall | F1 | ECE | 80% coverage | Pooled Δ Brier day interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Points ≥20 | 4.727 → 4.739 | 6.056 → 6.078 | 0.0861 → 0.0871 | 0.2837 → 0.2853 | 0.8854 → 0.8849 | 0.6853 → 0.6693 | 0.3853 → 0.4492 | 0.4933 → 0.5376 | 0.0201 → 0.0296 | 81.6% → 83.1% | [-0.00024, +0.00133] |
| Rebounds ≥5 | 1.930 → 1.905 | 2.503 → 2.501 | 0.1688 → 0.1662 | 0.5283 → 0.5038 | 0.8089 → 0.8090 | 0.7115 → 0.7069 | 0.5678 → 0.5669 | 0.6316 → 0.6292 | 0.0482 → 0.0212 | 86.4% → 88.8% | [-0.00311, -0.00004] |
| Assists ≥3 | 1.391 → 1.366 | 1.836 → 1.826 | 0.1615 → 0.1562 | 0.5013 → 0.4783 | 0.8327 → 0.8372 | 0.7426 → 0.7266 | 0.6176 → 0.6496 | 0.6744 → 0.6860 | 0.0530 → 0.0245 | 88.0% → 92.5% | [-0.00438, -0.00281] |
| Threes made ≥2 | 0.973 → 0.913 | 1.266 → 1.236 | 0.1818 → 0.1710 | 0.5496 → 0.5043 | 0.7822 → 0.7933 | 0.6298 → 0.6249 | 0.4910 → 0.5076 | 0.5518 → 0.5601 | 0.0685 → 0.0087 | 89.6% → 95.1% | [-0.00981, -0.00774] |
| Three-point attempts ≥5 | 1.597 → 1.540 | 2.082 → 2.062 | 0.1467 → 0.1438 | 0.4510 → 0.4357 | 0.8539 → 0.8561 | 0.7171 → 0.6997 | 0.5772 → 0.6055 | 0.6396 → 0.6492 | 0.0428 → 0.0184 | 86.3% → 91.3% | [-0.00382, -0.00230] |
| Free-throw attempts ≥5 | 1.739 → 1.730 | 2.304 → 2.303 | 0.1076 → 0.1036 | 0.3583 → 0.3412 | 0.8328 → 0.8375 | 0.6187 → 0.6226 | 0.3446 → 0.3726 | 0.4427 → 0.4662 | 0.0413 → 0.0241 | 86.1% → 92.9% | [-0.00503, -0.00245] |
| Free throws made ≥4 | 1.442 → 1.421 | 1.935 → 1.941 | 0.1176 → 0.1141 | 0.3894 → 0.3754 | 0.8209 → 0.8203 | 0.6333 → 0.6697 | 0.3275 → 0.2581 | 0.4317 → 0.3726 | 0.0499 → 0.0205 | 85.7% → 93.9% | [-0.00604, -0.00301] |
| Blocks ≥1 | 0.588 → 0.522 | 0.752 → 0.741 | 0.2062 → 0.1929 | 0.6387 → 0.5844 | 0.6962 → 0.6946 | 0.5676 → 0.5704 | 0.3606 → 0.3091 | 0.4410 → 0.4009 | 0.0852 → 0.0245 | 92.3% → 94.0% | [-0.00955, -0.00625] |
| Steals ≥1 | 0.746 → 0.719 | 0.942 → 0.935 | 0.2371 → 0.2277 | 0.7069 → 0.6468 | 0.6692 → 0.6703 | 0.5771 → 0.5990 | 0.7619 → 0.6217 | 0.6567 → 0.6101 | 0.0848 → 0.0134 | 93.4% → 94.5% | [-0.00681, -0.00339] |
| Turnovers ≥2 | 0.951 → 0.940 | 1.220 → 1.223 | 0.1869 → 0.1841 | 0.5683 → 0.5493 | 0.7691 → 0.7660 | 0.6774 → 0.6479 | 0.4638 → 0.4965 | 0.5506 → 0.5622 | 0.0530 → 0.0160 | 89.5% → 93.9% | [-0.00436, +0.00040] |
| Offensive rebounds ≥2 | 0.926 → 0.896 | 1.215 → 1.218 | 0.1764 → 0.1715 | 0.5635 → 0.5262 | 0.7354 → 0.7342 | 0.6038 → 0.6249 | 0.3427 → 0.3278 | 0.4372 → 0.4300 | 0.0509 → 0.0335 | 88.8% → 91.7% | [-0.00566, +0.00010] |
| Defensive rebounds ≥4 | 1.565 → 1.545 | 2.020 → 2.017 | 0.1688 → 0.1659 | 0.5161 → 0.5031 | 0.7958 → 0.7970 | 0.6776 → 0.6650 | 0.4791 → 0.5108 | 0.5613 → 0.5778 | 0.0451 → 0.0223 | 87.9% → 91.2% | [-0.00322, -0.00018] |
| Field-goal attempts ≥10 | 2.783 → 2.779 | 3.558 → 3.559 | 0.1196 → 0.1215 | 0.3842 → 0.3860 | 0.8986 → 0.8998 | 0.8008 → 0.7740 | 0.7005 → 0.7299 | 0.7473 → 0.7513 | 0.0301 → 0.0490 | 83.5% → 89.1% | [-0.00212, +0.00010] |
| Field goals made ≥5 | 1.797 → 1.803 | 2.285 → 2.299 | 0.1480 → 0.1480 | 0.4633 → 0.4545 | 0.8485 → 0.8488 | 0.7231 → 0.6937 | 0.6155 → 0.6408 | 0.6650 → 0.6662 | 0.0421 → 0.0382 | 86.3% → 91.4% | [-0.00211, -0.00005] |
| Points + rebounds + assists ≥25 | 6.147 → 6.115 | 7.819 → 7.786 | 0.1069 → 0.1091 | 0.3458 → 0.3528 | 0.8895 → 0.8866 | 0.7599 → 0.7509 | 0.5706 → 0.5613 | 0.6518 → 0.6424 | 0.0180 → 0.0265 | 82.4% → 87.5% | [-0.00071, +0.00090] |
| Points + rebounds ≥25 | 5.653 → 5.606 | 7.189 → 7.166 | 0.0926 → 0.0934 | 0.3010 → 0.3053 | 0.8833 → 0.8790 | 0.6992 → 0.7152 | 0.4197 → 0.4130 | 0.5245 → 0.5237 | 0.0203 → 0.0219 | 82.4% → 87.6% | [-0.00082, +0.00151] |
| Points + assists ≥25 | 5.188 → 5.179 | 6.642 → 6.624 | 0.0747 → 0.0749 | 0.2473 → 0.2499 | 0.9059 → 0.9023 | 0.7100 → 0.7053 | 0.4114 → 0.4160 | 0.5209 → 0.5233 | 0.0175 → 0.0177 | 81.6% → 87.9% | [-0.00042, +0.00115] |
| Rebounds + assists ≥8 | 2.659 → 2.653 | 3.410 → 3.411 | 0.1568 → 0.1557 | 0.4820 → 0.4761 | 0.8333 → 0.8342 | 0.7126 → 0.6984 | 0.6060 → 0.6357 | 0.6550 → 0.6656 | 0.0403 → 0.0313 | 84.5% → 87.8% | [-0.00209, +0.00068] |
| Steals + blocks ≥2 | 0.973 → 0.946 | 1.238 → 1.232 | 0.2012 → 0.1972 | 0.6049 → 0.5785 | 0.6927 → 0.6912 | 0.5291 → 0.5492 | 0.2896 → 0.2602 | 0.3744 → 0.3531 | 0.0554 → 0.0179 | 91.4% → 93.9% | [-0.00514, -0.00149] |
| Two-point attempts ≥6 | 2.094 → 2.056 | 2.713 → 2.667 | 0.1308 → 0.1251 | 0.4168 → 0.3899 | 0.8863 → 0.8934 | 0.7232 → 0.7102 | 0.6937 → 0.7283 | 0.7082 → 0.7191 | 0.0630 → 0.0474 | 82.9% → 91.7% | [-0.00731, -0.00308] |
| Two-pointers made ≥4 | 1.464 → 1.431 | 1.879 → 1.855 | 0.1376 → 0.1327 | 0.4363 → 0.4138 | 0.8494 → 0.8550 | 0.6671 → 0.6564 | 0.5474 → 0.5754 | 0.6013 → 0.6133 | 0.0616 → 0.0479 | 86.0% → 93.4% | [-0.00722, -0.00357] |

| Category | Current production scope | Lines admitted for shadow |
|---|---|---|
| Points | ≥20 | None |
| Rebounds | ≥5 | ≥3, ≥5 |
| Assists | ≥3 | ≥2, ≥3, ≥5, ≥8 |
| Threes made | Research | ≥1, ≥2, ≥3, ≥4 |
| Three-point attempts | Research | ≥2, ≥4, ≥5, ≥6 |
| Free-throw attempts | Research | ≥2, ≥3, ≥5, ≥7 |
| Free throws made | Research | ≥1, ≥2, ≥4, ≥6 |
| Blocks | Research | ≥1, ≥2 |
| Steals | Research | ≥1, ≥2 |
| Turnovers | Research | None |
| Offensive rebounds | Research | None |
| Defensive rebounds | Research | ≥2, ≥4 |
| Field-goal attempts | Research | None |
| Field goals made | Research | ≥3 |
| Points + rebounds + assists | Research | None |
| Points + rebounds | Research | None |
| Points + assists | Research | None |
| Rebounds + assists | Research | None |
| Steals + blocks | Research | ≥1, ≥2, ≥3 |
| Two-point attempts | Research | None |
| Two-pointers made | Research | None |

The pipeline retained Platt calibration on the count survival curves for the staged candidates. Phase 4.5 separately evaluated beta, temperature and isotonic calibration with distinct training and calibration windows. Increasing flexibility per role or per tail requires more contemporaneous labels. A detection gate treats unsupported lines as experimental and the new bundle admits a threshold only when it has both outcome classes in sufficient numbers. The stage checks at least 300 later rows and 15 dates, a pooled Brier gain of .001 or more, a grouped interval below zero and at least 40 events and 40 nonevents in the release line's calibration and test samples. It then requires a favorable earlier line comparison and a nonworse held-out line result. These are gates for **shadow capture**. Production promotion still uses the stronger existing model, coverage and paired prospective requirements.

The points count replacement missed the comparative target. Three-point attempts qualified at four tested lines. Two-point attempt and make models had favorable historical results and remain research because the serving and outcome registry does not cover them. Turnovers and offensive rebounds had a favorable pooled point estimate but did not produce a release-ready threshold set. Field goals made 3+ qualified while field goals made 5+ did not. Combined points, rebounds and assists, and all their component pairs, remain experimental. Total steals plus blocks qualified for shadow capture. Doubles, free-throw percentage, usage and remaining unsupported custom thresholds did not receive a new production classification. The registry distinguishes supported research distributions, insufficient evidence, exact proven production lines and compared challenger lines.

The new count bundle stages only certified line candidates. Its pregame worker always prioritizes free-throw attempts and makes, and rotates two further eligible categories by game, conserving the existing shadow slots. The snapshot saves the original candidate and an identified box-history reference for the same players, cutoffs, lines and verified box result. Manual player profiles show matching captured challenger lines with their own interval and version. The automatic ranking continues to use the existing research inputs during the matched comparison. Two real upcoming games were replayed locally against the final staged artifact. Boston–Brooklyn matched 87 identical production probabilities and generated 351 shadow-reference pairs in 3.99 seconds, including cold feature work. Toronto–Oklahoma City matched 72 identical production probabilities and generated 276 pairs in .77 seconds with a warm cache. That smoke check wrote zero forecasts. Genuine outcomes will accrue only from the normal pregame windows after release.

## Projected minutes and downstream statistics

Gradients remain a promising shadow. The overnight result gave 177 played same-snapshot matches over all eight Dec. 12 games and one independent game date. Weighted reference MAE and RMSE were 4.868 and 6.467 minutes, with median absolute error 3.753 minutes. Gradient quantile MAE and RMSE were 4.266 and 5.781 minutes, with median absolute error 3.357 and bias +.126 minutes. Its nominal 80% interval covered 87.01%. The mean absolute-error improvement was .602 minutes and a grouped interval cannot be estimated from one date.

The historical minutes experiment used 45,575 earlier count-fit rows, 2,509 dispersion rows, 4,722 interval-calibration rows and 6,575 holdout appearances over 39 dates. It ran in 14.30 seconds with two numeric threads. It records pinball loss for the 10th, 50th and 90th percentiles and breakdowns by prior minute role. An explicit training-window comparison found historical MAE 4.880 for recency-weighted role ridge and 4.870 for the longer-window role ridge, leaving recency weighting unsupported as a general replacement. These comparisons hold game timing and played eligibility fixed. Availability labels remain separate from expected minutes. Injury-return and lineup transition groups lack enough verified contemporaneous dates for an individually validated model.

| Method or downstream condition | Weighted recent | Gradient quantiles | Ridge and tree ensemble |
|---|---:|---:|---:|
| Minutes MAE / RMSE | 5.269 / 6.847 | 4.708 / 6.142 | 4.819 / 6.158 |
| Nominal 80% minutes interval coverage | 81.69% | 79.45% | 83.19% |
| Points 20+ Brier | .09332 | .09282 | .09353 |
| Rebounds 5+ Brier | .16389 | .16210 | .16274 |
| Assists 3+ Brier | .15389 | .15297 | .15341 |
| Three-pointers 2+ Brier | .16951 | .16870 | .16905 |
| Free-throw attempts 5+ Brier | .10102 | .10093 | .10128 |
| Points 20+ and rebounds 5+ Brier | .06462 | .06446 | .06472 |
| Rebounds 5+ and assists 3+ Brier | .11065 | .11022 | .11055 |
| Points 15+ and threes 2+ Brier | .11545 | .11490 | .11514 |

The historical gradient minute MAE difference had a paired 95% interval of [−.688, −.447] minutes. In this sensitivity analysis the model, sample and simulation seed were fixed while the minutes features and intervals varied. Paired Brier intervals for points 20+, rebounds 5+ and assists 3+ were [−.00094, −.00004], [−.00244, −.00103] and [−.00172, −.00017]. These estimates describe downstream player-count distributions under the modeled assumptions. The league's prospective observations currently validate the shadow's minute estimates against minutes. They do not yet compare real downstream probabilities generated under both minute models.

## Automatic selection

The replay re-used the actual bounded menu and selection procedure across 90 dates and 491 games. It used 1,500 shared scenarios per game, elapsed about 32 seconds and reached a roughly 1,978 MiB process peak. Policy fit was Jan. 1–Mar. 15, choice of abstention settings was Mar. 17–Apr. 10 and holdout was Oct. 20–Dec. 12. There were 1,340 eligible held-out menu conditions, 1,274 scoreable. Team conditions accounted for 840 menu entries and 498 of the 751 unique selected conditions. The player menu was dominated by points because the early per-game, per-player and market quota admitted nearest-mean lines before the remaining categories. The generator uses historical support and proximity to the configured individual and joint probability targets. Saved model probability and recent hit rate had correlation .978 in the frozen individual menu, so the two ranking inputs provide substantially overlapping signals.

Selected overs and wins averaged 7.65 percentage points above results, compared with 2.75 points for matching unselected directions. Selected unders averaged 5.70 points below the observed rate. Selected game-total conditions had about 16.95 points of overestimation in 64 cases, and spread conditions about 8.88 points in 78 cases. Broader and narrower minutes intervals had similar selection gaps, and frequently re-used conditions had a smaller gap than the remaining selected conditions. These are grouped diagnostics rather than estimates of causation.

| Archived policy | Captured | Scored | Coverage | Mean probability | Observed | Brier | Log loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All eligible | 1340 | 1274 | 100.0% | 49.0% | 48.0% | 0.2454 | 0.6841 | 0.0385 |
| Existing selection | 751 | 716 | 56.0% | 54.8% | 51.0% | 0.2488 | 0.6910 | 0.0546 |
| Highest probability | 751 | 717 | 56.0% | 57.0% | 53.8% | 0.2495 | 0.6924 | 0.0444 |
| Random same count | 751 | 719 | 56.0% | 48.7% | 48.1% | 0.2458 | 0.6849 | 0.0294 |
| Historical hit rate | 494 | 429 | 36.9% | 50.2% | 50.3% | 0.2506 | 0.6949 | 0.0654 |
| Frozen-event equivalents | 142 | 110 | 10.6% | 50.0% | 50.0% | 0.2572 | 0.7079 | 0.0841 |
| Player research only | 357 | 323 | 26.6% | 50.0% | 50.2% | 0.2480 | 0.6898 | 0.0596 |
| Earlier-fitted filter | 556 | 537 | 41.5% | 54.2% | 55.1% | 0.2443 | 0.6818 | 0.0543 |

The fitted filter withheld 195 of 751 originally selected conditions. Its Brier difference had a paired day interval of [−.00963, +.00105]. Applying its corresponding filter to joint sets withheld 927 of 1,668, leaving 720 scoreable sets. Retained joint Brier was .21200 versus .18818 across 1,462 original scoreable sets, with a same-date comparison of +.01739 to +.04712. The model probabilities and selected populations differ, so this quantifies the coverage and ranking trade-off. Choosing simply by highest probability produced easier outcomes and failed to establish added predictive information. The replay contains no jointly validated production combinations. Matching a frozen classifier's integer event is distinct from using its frozen probability. Random, player-only and historical-hit-rate controls provided no reliable advantage.

The separate true prospective individual menu audit compared 12,636 frozen forecasts across 22 games, with 9,086 scored and 6,242 eligible. The original Phase 4 recommendation gate marked 2,100 conditions with 1,693 scored. Their mean was 94.31%, observed 93.33%, Brier .05362 and ECE .01168. The equally sized top-probability set forecast 98.13% on its scoreable cases and had Brier .02710, indicating a materially easier portfolio. This menu-level result has a different forecast population from the legs of automatically selected combinations. Exact, same-snapshot rebound pairs showed Extra Trees .15540→.15232 on 283 cases on one date and histogram boosting .14348→.13974 on 130 cases on two dates. Neither supplies enough independent dates.

The worker preserves the paper cohort and makes the automatic endorsement decision explicit. It records threshold readiness, participation, history, stale context, team model and joint validation reasons as applicable. The chronological feed at 9:55 a.m. Central had six games with team previews and 12 reviewed combinations. All 12 abstained due to experimental team probabilities and lack of validated joint probabilities. Manual combination research continues. The data-fitted filter remains a replay option supported by the measured coverage tradeoff.

## Team and joint probability experiments

The team replay compared Elo, historical home-team frequency, recent-weighted joint score errors, score-history and regularized opponent-adjusted pace and efficiency. It used exact integer score pairs for positive and negative spreads, team totals, game totals and pushes. The December holdout has 60 verified games on 10 dates, 5,085 earlier fit games and 1,276 calibration games. The supplementary January–April comparison had 619 holdout games on 80 dates. Its earlier fit and calibration sets had 4,353 and 1,093 games. The recent and larger replays took 1.42 and 2.72 seconds.

| Dec. 1–12 held-out metric | Rates and rest | Recent-weighted paired scores | Opponent-adjusted components |
|---|---:|---:|---:|
| Home win Brier / log loss / AUC / ECE | 0.2377 / 0.6685 / 0.6504 / 0.1606 | 0.2365 / 0.6666 / 0.6700 / 0.1479 | 0.2443 / 0.6819 / 0.6369 / 0.1492 |
| Home −4.5 Brier / log loss / AUC / ECE | 0.2206 / 0.6319 / 0.6616 / 0.1168 | 0.2157 / 0.6215 / 0.6839 / 0.1011 | 0.2251 / 0.6396 / 0.6369 / 0.1229 |
| Away +4.5 Brier / log loss / AUC / ECE | 0.2206 / 0.6319 / 0.6616 / 0.1168 | 0.2157 / 0.6215 / 0.6839 / 0.1011 | 0.2251 / 0.6396 / 0.6369 / 0.1229 |
| Game total over 225.5 Brier / log loss / AUC / ECE | 0.2444 / 0.6808 / 0.6335 / 0.1178 | 0.2517 / 0.6954 / 0.5712 / 0.1029 | 0.2397 / 0.6703 / 0.6652 / 0.1129 |
| Game total under 220 Brier / log loss / AUC / ECE | 0.2286 / 0.6496 / 0.6545 / 0.1244 | 0.2361 / 0.6650 / 0.6071 / 0.1159 | 0.2214 / 0.6337 / 0.6973 / 0.1186 |
| Home team total over 110.5 Brier / log loss / AUC / ECE | 0.2461 / 0.6856 / 0.5826 / 0.1333 | 0.2425 / 0.6784 / 0.5977 / 0.1126 | 0.2366 / 0.6650 / 0.6211 / 0.0879 |
| Away team total under 110 Brier / log loss / AUC / ECE | 0.2312 / 0.6536 / 0.6234 / 0.0420 | 0.2330 / 0.6575 / 0.6143 / 0.0910 | 0.2377 / 0.6672 / 0.6057 / 0.1011 |
| Home score MAE / RMSE / cover | 10.284 / 12.528 / 78.3% | 10.301 / 12.573 / 78.3% | 9.949 / 12.200 / 76.7% |
| Away score MAE / RMSE / cover | 8.447 / 10.377 / 86.7% | 8.689 / 10.457 / 86.7% | 8.555 / 10.478 / 88.3% |
| Margin MAE / RMSE / cover | 11.375 / 14.582 / 85.0% | 11.374 / 14.508 / 85.0% | 11.428 / 14.745 / 83.3% |
| Game total MAE / RMSE / cover | 14.599 / 17.794 / 81.7% | 14.813 / 18.011 / 80.0% | 14.581 / 17.315 / 81.7% |

On the longer window the recency-weighted opponent-adjusted win model scored .19256 versus .20003 for rates and rest, with a paired day change interval [−.01107, −.00342]. Elo scored .19349. Home −4.5 changed from .20714 to .20073 [−.01057, −.00209]. The two recent game-total alternatives moved in opposite directions, and the older opponent-adjusted spread success did not generalize across all Dec. 1–12 team conditions. Totals and spreads remain experimental with separate readiness and no single champion.

The primary joint replay kept the original selector, drawing across 64 dates and 359 games. Its 22 later dates provided 1,143 exact matched binary outcomes out of 1,275 selected sets and 933 scored skipped sets. The weight-equivalent date count was 20.68. Original joint forecast averaged 31.90% and 24.50% won. The pooled calibrated half-link averaged 31.37%. Its better Brier and log loss coexist with a calibration gap of approximately 6.88 points. The earlier family gate tested seven families and admitted none, so the narrowed candidate reproduced original marginals. The all-menu pooled marginal Brier change was −.00119 with a paired interval [−.00255, +.00022]. Pooled calibration was evaluated prospectively only as a historical replay recipe. It lacks the runtime artifact binding to original model and condition versions needed for deployment.

| Matched combination method | Brier | Change interval vs original |
|---|---:|---:|
| Original linked sampler | .18119 | Reference |
| Product of original marginals | .18140 | See machine results |
| Half link using original marginals | .18101 | [−.00036, +.00002] |
| Phase 4.5 pooled calibrated full link | .17948 | [−.00297, −.00043] |
| Phase 4.5 pooled calibrated half link | .17931 | [−.00320, −.00062] |

Original log loss was .54636 and pooled half-link log loss .54203. The separate length sensitivity had 1,044 later scores. Original versus pooled half-link Brier was .20444→.20244 for two conditions (567 cases), .12770→.12618 for three (348), .07013→.06893 for four (120), and five conditions had nine cases. The four-condition Brier interval [−.00241, +.00043] crosses zero. Same-player evidence had two matched records. The machine results contain player-only, team-only, mixed, same-team, opposing-player and cross-game results with grouped uncertainty. The sampler's bounds check tests finite marginals, intersection bounds and duplicate logical events. The primary replay took 27.38 seconds and 1,772 MiB process peak, and the longer run took 28.85 seconds and 2,007 MiB. Genuine joint results still favor the independent reference on Dec. 10–12. Both saved original probabilities remain available on the same outcomes.

## Learning, memory and validated operations

The Dec. 13 nightly job finished at 3:00:55 a.m. Central. Eight new games and 177 appearances triggered six challenger fits. Fit and comparison took 48.61 seconds, bringing registered adaptive artifacts to 125 with zero adaptive deployments. The new count artifact is separate from that count. Registered challengers must match the existing 300 historical rows on ten dates, 150 prospective rows on five dates, coverage, grouped confidence, improvement and device-budget requirements. Promising candidates have independent version keys and exact-snapshot comparisons. Rejected promotion decisions and experimental evidence remain inspectable, with zero retired artifacts during this phase. The prior Phase 4.5 opportunity shadow recorded 96 original official conditions. Of 86 matched played conditions on one Dec. 12 date, pooled Brier was .00390 worse than production. This is insufficient for promotion. The new count challengers begin with zero genuinely scored cases.

Research claims remain immutable and are graded against new verified revisions. The last carried-forward grading before the release showed two games and 29 graded expectations with 22 unavailable actual measures. The report writer publishes the current report pointer after writing its claim receipts. Original statistical projections, forecast clocks, availability, market rules, push, void and unavailable reasons remain preserved. Prediction History displays the saved cutoff and recorded evaluation reason. Model Performance now shows readiness, exact lines, calibration, prospective volume and known promotion requirements. Learning Activity displays fit duration, graded claims and persistent failure evidence.

The failure registry consumes the existing immutable error archive and updates when an official evaluation revision changes. It counts one comparison per appearance for each player metric and one per game for team-score projections. It tests only saved pregame contexts and requires 30 measurements over five independent dates with a simultaneous interval and a material effect. It records evidence versions, date bounds, examples, counterexamples and a review status. With 2,064 analyzed prediction rows, it found four supported patterns across 77 tested cohorts. Usual reserves' actual minutes and field-goal attempts averaged 1.62 minutes and 1.03 attempts below projections across 252 appearances each. Three-point conversion was 5.42 points below its proxy estimate for the 15–25-minute group across 139 cases, and field-goal conversion was 5.16 points below for variable-start players across 77. These measured discrepancies remain under review. Three frozen model drift records currently report insufficient independent evidence.

The worker restarted once at 9:55:21 a.m. Central and completed startup recovery at 9:55:54. It recovered zero finals because all known completed games were present. There were zero missing and zero incomplete games, and the advanced check completed. The startup refresh produced 44 new derived player-game opportunity records from two Dec. 12 finals using saved event receipts. That brought current-season opportunity coverage to 9,298 player-game rows across 400 games. The dashboard health endpoint responded. Read-only app tests rendered Today’s Games, Model Readiness, Learning Activity and Full Slate with outbound requests blocked. The next scheduled pregame capture is 11 a.m. Central. No Phase 4.6 count forecasts had been officially captured by 9:59 a.m. The engine had six Dec. 13 team previews and was running in Economy mode.

The before-and-after restart integrity check matched all three hashes exactly. It covered 12,790 original official ledger rows from forecasts through Dec. 12, 56,528 saved slate selections including the individual menu, and 41,898 evaluation rows. Recovery graded 51 original research expectations on two games after the required derived evidence arrived. Their earlier evaluations and original captures remain archived. The updated claim summary had zero unavailable measures for those games.

Through the 9:59 a.m. check the managed ledger recorded 18 provider transports on Dec. 13, with 14 successes, four failures, seven cache hits and 30 requests avoided by batching. The usage ledger counted 89 Dec. 12 transports with 78 successes. Estimated and budgeted paid credits were zero. Historical experiments, staged calibration, inference smoke and application checks made zero external requests. The service used its existing archive fallback when the NBA CDN returned HTTP 403.

The isolated two-game simulation exercised schedule discovery, captured availability, local prediction windows, immutable official forecasts, automatic paper slate review, verified final revisions, original-label settlement and candidate rejection. It recorded 576 Phase 2 evaluations, 328 slate individual evaluations, 40 frozen shadow combinations, 12 partial first-game settlements, 72 reliability rows and 36 graded research expectations. All 40 shadow combinations received a recorded abstention while remaining available for evaluation. A separate staged distribution test captured and graded an exact candidate/reference pair. The simulation used fixture responses and zero external requests or production writes. Existing regression cases cover qualifying promotion and rollback.

The final regression suite passed **362 tests**, with **three optional native-library skips** and the pre-existing macOS core-count warning. Twenty-eight passing cases were added relative to the baseline. `git diff --check` passed. The count benchmark took 27.82 seconds on two threads. The isolated shadow artifact version is `267c055e11f4f1bcf5134362e52cb6054d1473ba5172059709e0663881cf2dba`.

## Reproduce locally

Run from the repository root with the pinned environment. Use either the combined start command or the single-worker and dashboard commands separately.

```sh
.venv/bin/python -m src.phase42 start
.venv/bin/python -m src.phase42 serve
.venv/bin/python -m src.phase42 dashboard
.venv/bin/python -m src.phase42 stop
.venv/bin/python -m src.phase42 status
.venv/bin/python -m src.phase42 usage
.venv/bin/python -m src.phase45.audit --start 2026-12-10 --end 2026-12-13 --output /tmp/cp46-audit.json
.venv/bin/python -m src.phase46.registry --output /tmp/cp46-readiness.json
.venv/bin/python -m src.phase46.failures --destination /tmp/cp46-failure-review
.venv/bin/python -m src.phase45.opportunities --output /tmp/cp46-opportunities.parquet --audit /tmp/cp46-opportunity-audit.parquet
.venv/bin/python -m src.phase46.distributions --opportunities /tmp/cp46-opportunities.parquet --output /tmp/cp46-player.json --candidates /tmp/cp46-player-candidates.json
.venv/bin/python -m src.phase46.distribution_shadow --root /tmp/cp46-shadow-check --environment simulation --candidates /tmp/cp46-player-candidates.json
.venv/bin/python -m src.phase46.minutes --output /tmp/cp46-minutes.json
.venv/bin/python -m src.phase46.selection --output /tmp/cp46-selection.json
.venv/bin/python -m src.phase46.team --out /tmp/cp46-team-recent.json
.venv/bin/python -m src.phase46.team --start 2026-01-16 --end 2026-04-12 --out /tmp/cp46-team-history.json
.venv/bin/python -m src.phase46.joint --out /tmp/cp46-joint.json
.venv/bin/python -m src.phase46.joint --lengths 2 3 4 5 --out /tmp/cp46-joint-lengths.json
.venv/bin/python -m src.phase42 simulate --destination /tmp/cp46-simulation
.venv/bin/python -m pytest -q
```

The diagnostic and benchmark commands consume saved local data. The service's regular scheduled recovery and collection use the existing shared transport, access-refusal policy, cache and Economy mode. The [machine-readable evidence](results/phase46-benchmarks.json) contains compact verified benchmark metrics and the source windows for the comparisons above.
