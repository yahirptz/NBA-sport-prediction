# Phase 4.1 joint probability calibration

## Purpose and evaluation boundaries

The Phase 4 benchmark reported 94.2% mean probability and 76.1% observed success for 46 selected combinations with a raw estimate of at least 90%. The selected cohort picks the strongest supported examples from one menu. This is a different forecasting task from scoring fixed events across all eligible appearances. The corresponding fixed-event tail in the original report had 21 events, with a mean estimate of 93.4% and an observed rate of 85.7%.

The research replay uses the same generated menu and candidate quality thresholds as the prior report. It retains complete player-game box scores, imposes the same earlier-outcome embargo and resamples intact joint outcomes with the original 10,000 draws and seed 42. Donor revisions visible at the start of each cohort are frozen. Fit and method-choice labels use revisions visible before the next cohort. The final holdout uses verified labels available at the report cutoff. Within each season, eligible player-games are sampled evenly through their sorted chronological order.

- Fit on games from October 24, 2023 through April 14, 2024.
- Choose the calibration method on games from October 22, 2024 through April 13, 2025 using Brier score, then log loss for ties.
- Evaluate the chosen method on games from October 21, 2025 through April 12, 2026.

Every partition has distinct game dates. The earlier Phase 4 audit already used the holdout season to establish that calibration was a problem. This evaluation tests fitting and method selection out of time. It does not replace a separate prospective trial.

## Methods

All three candidates fit a regularized logistic model. The first calibrates the raw joint log odds. The second also accounts for effective donor support, uncertainty in historical minutes and the number of legs. The third also fits earlier per-leg labels with a deduplicated player-game and condition identity. All joint estimates respect the Fréchet bounds of the marginals used by their method. A candidate can remain overconfident when the unchanged individual marginals already imply an unusually high lower bound, which motivates testing joint and marginal correction together.

The high-tail comparison holds the original raw selection cohort fixed. That prevents a method from appearing better by moving difficult forecasts out of the selected evaluation subset. A separate breakdown records each method's new 90%+ set. Brier comparisons and signed calibration gaps use 95% game-day clustered bootstrap intervals. Multiple forecasts for the same player across different game days can still be dependent.

## Observed results

The original 1,600-query cohort reproduced the published numbers exactly. The 46 high-tail selections spanned 34 game days. Their calibration gap was **+18.13 percentage points**, with a 95% game-day interval from +5.57 to +31.14 points. The original values were 94.2124% estimated and 76.0870% observed. Donor revisions and the historical Monte Carlo seed matched the prior benchmark.

The fitting cohort contained 8,834 selections from 3,130 successful player-game forecasts. Method choice used 8,717 selections from 3,126 forecasts. The support-aware joint and marginal model had the lowest method-choice Brier score, 0.202203. The support-aware joint-only model scored 0.202406 and the bounded one-logit model scored 0.202588. The test cohort contained 13,131 selections from 4,707 successful forecasts across 164 game days.

- Original Phase 4 joint estimates scored 0.200224 Brier, 0.589823 log loss and 0.017148 expected calibration error on the holdout.
- The chosen candidate scored 0.199603 Brier, 0.584749 log loss and 0.009392 expected calibration error. The paired Brier difference was −0.000621, with a 95% game-day interval from −0.001003 to −0.000256.
- The Phase 3 joint reference scored 0.199635 Brier. The independence diagnostic scored 0.198916 Brier and 0.026900 expected calibration error. The calibrated model has lower holdout calibration error than both. Independence still had lower Brier on this menu, so the experiment gives no basis for replacing the joint model.
- Brier improved by 0.000492 for two legs (6,321 cases), 0.000770 for three legs (4,053) and 0.000698 for four legs (2,757). Each paired game-day interval excluded zero in this test.

The expanded holdout's original 90%+ cohort had 150 selections, 130 distinct player-games and 87 game days. It averaged 94.00% predicted and 90.00% observed. The candidate averaged 92.33% on those exact entries. The raw gap interval was −1.01 to +9.52 percentage points. The candidate gap interval was −2.69 to +7.87 points. The larger cohort overlaps the original season and uses more player-game queries. Its smaller observed gap illustrates the original tail's sensitivity to the sampled cases.

The expanded high tail had median effective donor support of 70.6 and median weighted historical playing-time variability of 4.41 minutes. For 92% of those entries the raw marginal lower bound already exceeded the high-tail cohort's pooled observed rate. That is consistent with overconfidence extending to the margins. These sample characteristics do not identify a cause for a particular player or combination. Coverage of historical injuries and confirmed lineups was insufficient to measure their contribution. The current estimated model intervals and prospective gates remain unchanged.

## Reproduction

Run the historical comparison from the repository root. It reads local verified boxes and writes an experimental report with coefficients, version, provenance, cohort sizes, calibration bins and performance metrics. It does not update a model registry, fetch data, or score new games.

```bash
.venv/bin/python -m src.phase4.calibration
```

The optional dashboard report lives under `data/phase1/phase4/benchmarks/calibration.json` by default. It is separate from the operational Phase 4 benchmark and shadow ledger. Its scope is the original fixed selection menu, conditional on playing. The live dashboard uses an adaptive threshold menu. A future promotion would require a matched prospective trial for that live menu, alongside the existing champion gates. These experiments do not establish market returns or price advantages.

The complete local run took about 181 seconds. The combined calibration and existing joint tests passed 13 tests.
