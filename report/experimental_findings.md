# Experimental findings

## Dataset and class balance

The five seasons contain 130,414 original and usable appearances, 1,027 players, and 6,143 games. There were no missing raw cells, duplicate records, or invalid records removed. Overall, 20,928 appearances reached 20 points (16.05%), 48,527 reached 5 rebounds (37.21%), and 48,392 reached 3 assists (37.11%). The 2025–26 holdout had 26,648 appearances, with 4,178 scoring hits, 9,815 rebound hits, and 10,189 assist hits. The training and validation splits had 77,608 and 26,158 rows. [Counts by split](../results/tables/split_distribution.csv)

Mean, median, and standard deviation were 10.72, 9, and 8.80 for points, 4.13, 3, and 3.43 for rebounds, 2.45, 2, and 2.61 for assists, and 22.37, 23.21, and 10.66 for minutes. Historical 10-game minutes and points had Pearson correlation 0.846, and historical field-goal attempts and points had correlation 0.969. Home appearances averaged 10.78 points, 4.15 rebounds, and 2.47 assists. Away appearances averaged 10.66, 4.12, and 2.42. These are pooled descriptive comparisons and reflect the mix of players appearing in each group. [Descriptive statistics](../results/tables/descriptive_statistics.csv) · [Historical correlations](../results/tables/historical_correlations.csv) · [Home and away](../results/tables/home_away_summary.csv)

## Held-out results and model selection

- **20+ points** — Validation selected histogram gradient boosting with a five-game contextual window, 150 iterations, a 0.05 learning rate, and up to 23 leaves. Test accuracy was **88.04%**, balanced accuracy **70.35%**, F1 **0.5389**, ROC-AUC **0.8836**, average precision **0.6226**, and Brier score **0.0872**.
- **5+ rebounds** — Validation selected a multilayer perceptron with 32 and 12 hidden units, L2 regularization of 0.05, and a ten-game player-history window. Test accuracy was **75.85%**, balanced accuracy **72.17%**, F1 **0.6397**, ROC-AUC **0.8176**, average precision **0.7363**, and Brier score **0.1641**.
- **3+ assists** — Validation selected histogram gradient boosting with a ten-game contextual window, 100 iterations, a 0.075 learning rate, and up to 15 leaves. Test accuracy was **77.84%**, balanced accuracy **75.01%**, F1 **0.6849**, ROC-AUC **0.8416**, average precision **0.7832**, and Brier score **0.1537**.

Among the five fixed 10-game contextual classifiers, the highest observed test ROC-AUC came from the MLP for points (0.8847), and from boosting for rebounds (0.8179) and assists (0.8416). The margins over the validation-selected configurations were small. All five families ranked cases better than the historical hit-rate baseline across all three tasks. These test rankings describe the holdout and did not change the models selected for the dashboard. [Validation candidates](../results/tables/validation_results.csv) · [Held-out results](../results/tables/test_results.csv)

### Historical baselines and paired intervals

On the held-out season, the selected models beat both historical baselines on accuracy. Compared with the empirical hit-rate baseline, the model-minus-baseline accuracy differences and paired 95% date-bootstrap intervals were:

- Points **+0.72 percentage points** [0.47, 0.97], with a Brier difference of **−0.0051** [−0.0060, −0.0041].
- Rebounds **+1.81 percentage points** [1.42, 2.20], with a Brier difference of **−0.0121** [−0.0133, −0.0109].
- Assists **+1.59 percentage points** [1.25, 1.94], with a Brier difference of **−0.0120** [−0.0131, −0.0109].

The estimated gains persisted across the central 95% of the paired resamples. The hit-rate baseline nevertheless achieved higher F1 at 0.5 for points (0.5597), rebounds (0.6478), and assists (0.6867), with higher recall in all three. Empirical hit rates produce discrete probabilities, including many exact 0.5 ties, and ties count as hits at the fixed cutoff. The points majority prediction achieved 84.32% accuracy with zero positive recall. These findings show why the use case and the metric matter. [Bootstrap intervals](../results/tables/bootstrap_results.csv) · [Baseline comparison figure](../results/figures/baseline_comparison.png) · [F1 comparison figure](../results/figures/model_f1.png)

### Lookback and feature contribution

- Points validation ROC-AUC was 0.89289, 0.89436, and 0.89432 for windows of 3, 5, and 10 games. The five- and ten-game settings were effectively tied at the reported precision of three decimal places.
- Rebounds validation ROC-AUC was 0.81560, 0.81533, and 0.81842. The ten-game window was strongest among the contextual rebound runs.
- Assists validation ROC-AUC was 0.84722, 0.84848, and 0.84889. The ten-game window led by a small margin.

Adding broader player history to the ten-game target-only model improved validation ROC-AUC from 0.89163 to 0.89354 for points, 0.81565 to 0.81862 for rebounds, and 0.84475 to 0.84789 for assists. Context improved the points and assists scores modestly, to 0.89432 and 0.84889. Rebounds changed from 0.81862 to 0.81842 with context. These comparisons evaluate groups together and do not isolate individual context variables. [Lookback table](../results/tables/lookback_comparison.csv) · [Feature group table](../results/tables/feature_comparison.csv)

Validation permutation importance ranked five-game field-goal attempts and season-to-date points highest for scoring (mean AUC drops 0.0574 and 0.0521). Season-to-date rebounds and ten-game rebounds led for rebounds (0.1162 and 0.0575). Ten-game assists and season-to-date assists led for assists (0.0699 and 0.0314). Previous-game minutes ranked third for rebounds and assists. These values describe predictive model reliance and can reflect correlated statistics. [Permutation results](../results/tables/feature_importance.csv)

### Calibration and errors

The selected models' probabilities in the 0.80–0.90 bin averaged 84.4%, 85.0%, and 85.1% for points, rebounds, and assists respectively. Observed frequencies were 85.3% (537 cases), 83.8% (1,504 cases), and 85.8% (1,928 cases). This is one portion of the reliability curve and should be read alongside the full calibration and confidence figures. [Calibration bins](../results/tables/calibration_results.csv) · [Confidence bins](../results/tables/confidence_results.csv)

For scoring, accuracy was 73.1% for players averaging more than 28 prior minutes (7,844 appearances) and 98.8% for those averaging at most 15 (6,132 appearances). The underlying scoring hit rate was 39.3% versus 1.2%. Scoring accuracy was 78.8% in the higher-variability group (9,217) versus 92.9% in the lower group (17,223). Back-to-back appearances had scoring accuracy of 86.7% (3,953) versus 87.9% for one to six days of rest (20,708). Players without history had few scoring positives and apparent accuracy was high. Group differences can reflect class prevalence, player mix, and opportunity, so they cannot establish causal effects. The extended-rest group includes offseasons and other absences. [Error analysis by target and group](../results/tables/error_analysis.csv)

## Conclusions

Recent and season-to-date player performance carried most of the signal. Machine learning improved probability ranking and squared probability error over the empirical baseline while missing more actual hits at a 0.5 cutoff. The strongest feature groups and model families differed by threshold. Unexpected minutes changes, injuries, trades, starting lineups, and coaching decisions can alter outcomes. The model has no live roster, injury, or schedule feeds and only studies players who participated in the regular season. A useful follow-up would evaluate multiple future-season holdouts, add timestamped availability and minutes information, and examine operating thresholds for different error costs.

Recommended report figures include [class proportions](../results/figures/target_class_distribution.png), [held-out baseline comparison](../results/figures/baseline_comparison.png), [validation lookbacks](../results/figures/lookback_comparison.png), [validation feature groups](../results/figures/feature_comparison.png), [reliability diagrams](../results/figures/calibration_curves.png), and the [scoring importance plot](../results/figures/importance_pts.png).
