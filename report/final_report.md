# Predicting NBA Player Performance Using Machine Learning

## Ensemble learning, neural networks, and predictive uncertainty

**CS 565 Data Mining · Final Project**  
**Western Kentucky University**  
**Senior Computer Science project**  
**November 29, 2026**

---

## Introduction and motivation

Player box scores vary with opportunity, role, and the opponent. This project asks whether pregame player history can improve predictions over a simple average or recent threshold hit rate. It estimates separate probabilities that a participating player reaches 20 points, 5 rebounds, or 3 assists. The research compares five models, three recent-game windows, feature groups, and the reliability of their probabilities.

## Dataset and preprocessing

The analysis used 130,414 real NBA player-game observations covering the 2021–22 through 2025–26 regular seasons. The data covered 1,027 players and 6,143 games. Schema validation identified zero missing raw cells, conflicting game keys, duplicates, or invalid rows. The source excludes nonparticipants and postseason games and reports seven missing regular-season games in 2024–25. Dataset documentation includes exact coverage, column types, preprocessing decisions, and checksums. [Dataset documentation](../data/DATASET.md)

## Approach and methodology

Separate classifiers learn from past game statistics and pregame matchup facts. The technique comparison includes logistic regression, a decision tree, a random forest, histogram gradient boosting, and a multilayer perceptron. The pipeline shifts player statistics and uses strictly earlier dates for team defense. Training spans the first three seasons. The fourth season selects hyperparameters and features by ROC-AUC, and the final season provides the held-out evaluation. The study also uses the majority, recent average, and recent hit-rate baselines. [Detailed methodology](methodology.md)

## Results and analysis

The selected points, rebounds, and assists models achieved test ROC-AUC of **0.8836**, **0.8176**, and **0.8416**, respectively. Accuracy reached **88.04%**, **75.85%**, and **77.84%**. The paired date bootstrap estimated accuracy improvements over the historical hit rate of **0.72**, **1.81**, and **1.59 percentage points**. All three selected models achieved lower Brier scores than the hit-rate baseline, which retained an advantage in F1 at 0.5. The detailed results include every metric, model configuration, confidence interval, feature importance result, and breakdown by player history and game context. [Experimental findings](experimental_findings.md) · [Test metrics](../results/tables/test_results.csv)

![Selected models compared with historical baselines by test accuracy](../results/figures/baseline_comparison.png)

![Observed and predicted probabilities for all three targets](../results/figures/calibration_curves.png)

## Conclusions and future work

The selected models improved forecast ranking and probability error over the historical hit-rate baseline for all three targets. Longer windows generally performed well, while the incremental contribution of matchup context varied by target. Higher-minute and more variable scorers had higher error rates in the observed holdout, partly reflecting differences in target prevalence. The study uses one held-out season and the grouped intervals may miss dependencies across dates. Future work should incorporate timestamped availability and projected minutes, repeat the evaluation on multiple held-out seasons, and study thresholds chosen for specific error costs.

## References

- cbratkovics. *NBA Player Game Logs*. Hugging Face dataset, pinned revision downloaded November 29, 2026. [Dataset card](https://huggingface.co/datasets/cbratkovics/nba-game-logs)
- Eoin Moore. *Historical NBA Data and Player Box Scores*. Kaggle source cited by the dataset publisher. [Upstream dataset](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores)
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. [Paper](https://jmlr.org/papers/v12/pedregosa11a.html)
- Bradley Efron and Robert J. Tibshirani (1993). *An Introduction to the Bootstrap*. Chapman & Hall. [Publisher](https://doi.org/10.1201/9780429246593)
