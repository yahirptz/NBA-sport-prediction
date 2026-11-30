# Fifteen-minute presentation plan

1. **Question and targets · 1:00.** Introduce the three thresholds and explain why predicted probabilities are useful when player performance varies game to game.
2. **Dataset and class balance · 1:00.** Present 130,414 appearances, 1,027 players, and the three holdout class frequencies. Mention the source excludes nonparticipants and has seven missing games. Show `target_class_distribution.png`.
3. **Chronological design and leakage · 1:30.** Walk through the training, validation, and test seasons. Explain shifting before rolling and why the defensive aggregate excludes the entire game date.
4. **Models and baselines · 1:00.** Describe logistic regression, the tree, forest, boosting, and MLP. Explain the historical average and empirical hit rate. The shallow tree figure is an optional illustration.
5. **Held-out performance · 2:00.** Present selected model accuracy and ROC-AUC for each target. Discuss the paired accuracy gains and why the hit-rate baseline still has slightly higher F1 at 0.5.
6. **Lookback and feature experiments · 1:30.** Compare 3, 5, and 10 games on the same validation rows. Discuss modest context gains and the slight decrease for rebounds.
7. **Probability reliability · 1:30.** Walk through one 80–90% bin, compare frequencies, and distinguish probability, class confidence, and an interval around an aggregate score.
8. **What drove the predictions · 1:00.** Present the leading features for each target and explain what happens when a column gets shuffled.
9. **Errors and limits · 1:00.** Contrast scoring errors for high- and low-minute groups while showing their hit rates. Discuss the difficulty of predicting role changes and the limits of date-based bootstrap intervals.
10. **Live CourtPredict demo · 2:30.** Open Upcoming Games and choose November 30, 2026 in Central Time. Select Lakers at Rockets before tipoff, choose a roster player, generate the three probabilities, and compare historical hit rates. Switch players or algorithms to show the forecasts respond to the selection. Point out the data cutoff and participation assumption. If internet access is unavailable, keep the local cache and run the same demo. After tipoff, show a saved pregame forecast or use the labeled historical backtest.
11. **Conclusion and questions · 1:00.** Recap the probability and threshold-level trade-off. Name multiple test seasons and pregame injury and minutes data as follow-up work.

## Questions to prepare for

- **Could the model see a player's points on the day it predicts?** The feature builder shifts player outcomes and uses a strictly earlier date for team information. Tests change current and future scores and compare earlier features.
- **Why did you select using ROC-AUC?** The project asks whether probabilities rank players by likelihood across thresholds. The threshold of 0.5 remains fixed for reported labels.
- **Why can F1 fall while accuracy rises?** The baseline predicts more positive cases and can have higher recall, even with more false positives.
- **Why use a paired bootstrap by day?** Both methods see the same resampled dates. That keeps within-day dependence and compares errors on the same appearances.
- **Can you predict a player who has been injured?** The probability assumes participation. Training data contains past appearances and omits injury status and projected minutes.
