# CourtPredict V6.2 implementation report

## Production and experiments

V6.2 adds a paired forecast archive to the existing final-pregame job. It freezes each official prediction and any available version-matched experiment, including the snapshot ID, model versions, source cutoffs, lineup status and availability coverage. The full-game experiments test a separately fitted sigmoid calibrator and a probability adjustment toward the market's historical rate when pregame evidence is incomplete. They use the exact production condition as the comparator. Quarter and half experiments compare player, team or matchup-specific estimates with the corresponding pooled period baseline. Each period has its own historical labels. Period labels require verified play-by-play and a matching final box. Nobody receives a binary loss for a verified nonappearance, and unavailable results remain unresolved.

The same worker settles the archive through its existing report executor and retains revisions. Captures are unique per official snapshot, reject late clocks and preserve the original values after grading. The worker continues to collect results, update rolling features and grade production, research and analyst forecasts. Its existing learning thresholds and model registry still govern retraining, drift monitoring, promotion and rollback. The V6.2 benchmark candidates remain experimental. No production model was replaced for this release.

**Model Performance → Prediction Reliability** separates real pregame evidence from chronological comparisons. It offers paired Brier scores and intervals, calibration charts, recent results by market, training and promotion logs, and a link to settled AI research. Personal wagers and the bankroll use their existing store.

## Chronological model and calibration results

The walk-forward tests used three folds with ordered training, ensemble-weight selection, calibration and test dates. Each line had **13,186 held-out player-game observations over 80 dates**. Same-day game outcomes stayed outside feature construction for each forecast. Brier scores are smaller when probabilistic forecasts are more accurate. The reports also include log loss, expected calibration error, reliability bins, ROC-AUC, accuracy, precision and recall. [Model benchmark data](model-benchmarks.json)

- **Points ≥20.** The frozen selected approach scored **0.088712**. The best observed archived constituent, an MLP, scored **0.088489**. The paired interval included zero.
- **Rebounds ≥5.** The frozen selected approach scored **0.166387** and the equal-weight rolling ensemble scored **0.166268**. The paired interval included zero.
- **Assists ≥3.** The frozen selected approach scored **0.159227** and the weighted rolling ensemble scored **0.158662**. The paired interval included zero.
- **Points + rebounds + assists ≥28.** The weighted rolling ensemble scored **0.093513** versus **0.150587** for the training-window event rate. The paired interval for the Brier change was **−0.06081 to −0.05180**. That market has no comparable production model in this benchmark.

Regularized logistic regression, random forest, histogram gradient boosting and ensembles ran locally. The archived individual approaches were also evaluated on the matched holdout. XGBoost, LightGBM and CatBoost were unavailable in this environment. Refitting sigmoid or isotonic calibration to the selected archived full-game approaches worsened Brier for all three individual markets in the long holdout.

The separate replay of **496 locked predictions per market over four test dates** found one promising calibration result. Sigmoid calibration reduced points Brier from **0.090448 to 0.089107**, with a paired change interval of **−0.002124 to −0.000478**. The **0.001341** gain fell below the configured **0.002** threshold and the replay had fewer than five test dates. Sigmoid calibration worsened rebounds and assists. The replay's 25% shrink toward 50% worsened all three Brier scores by **0.00656 to 0.00922**. The live uncertainty experiment uses the fitted historical event rate as its anchor and needs separate prospective results.

## Player and matchup evidence

The date-locked archive returned **5,331 official rows with result receipts**. Of these, **4,428** were scored across **69 games and 13 dates**, and **903** were voided for nonparticipation. Overall Brier was **0.13140**. Forecast probabilities averaged **1.02 percentage points** above the observed event rate. The audit includes both outcomes, splits by player, team, market, direction and context, and attaches uncertainty to sufficiently covered cohorts. It also separately audits research and exact paper selections. [Error audit data](error-analysis.json)

Projected playing time missed by **4.97 minutes on average in absolute terms** across **1,445** measured player-games. Missing the minutes projection by at least five was associated with probability bias after adjustment for the number of comparisons. Actual minutes are known after the game. The data supports this diagnostic association and leaves its causes unresolved. Opponent points-allowed context was recorded for all **4,428** scored rows, while injury availability was recorded for **270** and no official rows had usable expected-starter assertions. Historical opinion about starting roles cannot establish pregame lineup coverage.

The V6.1 feature comparisons remain the reference for separate matchup groups. Projected playing time improved held-out minutes MAE from **5.210 to 4.976**. Opposition allowance, pace, on-court opportunity and team efficiency showed small exploratory gains in some rebound or assist lines. Points results were inconclusive. The earlier tests also covered shot zones, rotation roles, schedule, opponent history and recent form. Position-specific allowance and injury-driven redistribution lacked enough comparable verified pregame dates. Historical shot locations and on-court activity were available for retrospective work, with limited contemporaneous lineup and player-tracking evidence. These tests supported no production feature change. [V6.1 matchup trials](../phase61/implementation-report.md)

## Combination reliability and analyst learning

- An existing statistical shadow archive yielded **607** unique settled combinations with exact condition matches. Original Brier was **0.20710** and the product of the saved marginal probabilities scored **0.20586**. The paired interval for independence minus original was **−0.00490 to +0.00174**. There were **zero** exact settled statistical paper publications in the comparable cohort. [Combination benchmark data](joint-evidence.json)
- A chronological dependence adjustment compared the existing joint estimate with its independent baseline by shared-game relationship. It covered **234** cases across **seven** independent date blocks. Its Brier was **0.22238**, or **0.00059** worse than the matched original. The paired interval was **−0.00630 to +0.00688**. Evidence for distinct cross-game effects was insufficient. The research output and existing recommendation rules remain in use. [Combination benchmark data](joint-evidence.json)
- The AI publication archive contained **15** settled experimental combinations, of which **4 won and 11 lost**. Brier was **0.20741** and log loss was **0.60497**. **10 of 22** distinct legs won. Removing duplicate combination identities left **13** for the joint-versus-independent comparison. The five-method matched study covered one qualifying slate with identical picks across methods. It provides no measurable selection advantage. [Error audit data](error-analysis.json)

The measured memory archive contained **674** records. Future manually triggered analyst sessions give greater weight to verified same-player and same-market lessons, including counterexamples. The prompt requires analysts to separate correlation from causal evidence and count repeated citations to one observation once. Original reasoning, archived forecasts, failed outcomes and stored reviews remain available. Postgame grading and evidence retention run without Ollama inference. The release leaves language model weights and training unchanged.

## Verification and API usage

The tracker and AI research databases were snapshotted locally and verified with SQLite integrity and foreign-key checks before deployment. The financial totals reconciled after restart. Historical performance reports and calibration banks used only local data and made **zero provider requests**. The new shadow hooks also make zero provider requests. The standard worker continues to use its existing polling and fallback rules for schedules, injuries, final boxes and play-by-play.

The full regression suite completed with **603 passed and four skipped**. The skips were XGBoost, LightGBM, CatBoost and the local OCR executable. The suite covers pregame eligibility and leakage, retry and duplicate safety, missing finals and nonparticipation, corrected result revisions, and existing model promotion and rollback. A browser check opened all three reliability panels and AI Prediction History on desktop, then loaded the reliability page at 390 pixels wide.

The single worker was reloaded after the December 22 pregame windows. It completed startup recovery, resumed heartbeats and refreshed the experimental bank with **1,670 labels per calibrator** and **30 period models**. Startup recovered **zero finals**, with **one final box still missing** from the fallback archive as of 10:26 p.m. Central. Unverified outcomes remain pending and follow the normal retry schedule. The V6.2 prospective archive had **zero captured games and zero scored conditions** at rollout. The next scheduled final-forecast window was December 23 at **5:55 p.m. Central**. The archived and replay cohorts described above provide separate measurements.

Benchmarks can be reproduced with the three local entry points below. The saved artifacts record their original evidence cutoffs. An exact replay also requires the corresponding versions of the data archives.

```bash
.venv/bin/python -m src.phase62.models --output docs/phase62/model-benchmarks.json
.venv/bin/python -m src.phase62.errors --output docs/phase62/error-analysis.json
.venv/bin/python -m src.phase62.joint --output docs/phase62/joint-evidence.json
```
