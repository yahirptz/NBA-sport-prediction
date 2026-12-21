# CourtPredict V6.1

V6.1 adds a dedicated AI Prediction History view, distinct quarter and half forecasting experiments, and reproducible feature and joint-simulation comparisons. Production model artifacts and promotion settings remain in place.

## Advanced feature evidence

The chronological archival holdout ran from January 16 through April 12, 2026 and covered **13,186 player-games per target over 80 dates**. The inputs included 302,214 located shots and 35,324 on-court player-game rows. Feature groups were added individually on matched rows against each group's baseline. Same-day results were excluded, and date-block intervals reflect dependence among games on the same day.

- Projected minutes reduced minutes MAE from **5.210 to 4.976** and RMSE from **6.864 to 6.484**. Threshold accuracy for points, rebounds, and assists remained inconclusive.
- Exploratory Brier differences for individual groups included **−0.000743** for opponent box allowance on 5+ rebounds, **−0.000446** for opponent box allowance on 3+ assists, **−0.000375** for pace on 5+ rebounds, **−0.000163** for verified on-court exposure on 5+ rebounds, and **−0.000300** for offensive and defensive efficiency on 3+ assists. No tested points family had an interval excluding zero. The comparisons are exploratory across multiple groups.
- The benchmark also tested historical starting and rotation roles, matchup history, home and road splits, rest and consecutive games, venue change, scoring-margin and rotation proxies, recent usage and performance, opportunity proxies, and shot zones. The results file gives each comparison's coverage, reference scores, differences, and interval.
- The locked pregame replay used **44 earlier games across eight dates** and **19 later games across four dates**. It reused archived pregame inputs, including captured injuries and starting context. Position-matched opponent rates fell below the required fit-date floor. Arena-distance effects were inconclusive. Redistributed injury usage and minutes lacked sufficient comparable captured inputs. Straight-line arena distance, net-rating gap, and on-court opportunities are proxies for travel, blowout risk, and tracking exposures, respectively. The feature trials produced zero newly published prospective candidates.

[Feature and joint benchmark data](feature-and-simulation-benchmark.json)

## Quarter and half forecasts

The period engine fits independent empirical distributions for Q1 through Q4 and both halves. It models player points, rebounds and assists, team scoring, and game totals. It reconstructs the labels from verified play-by-play and rejects inconsistent totals. Overtime is used in the full-box reconciliation. The regulation markets use only their specified periods. Player forecasts are conditional on game participation.

- **1,641 of 1,642** eligible archived streams reconciled. Whole-game player checks passed for points in 1,640 games, rebounds in 1,619, and assists in 1,544.
- A chronological fit used **1,229 games across 164 dates**. The holdout used **412 games across 57 dates** from October 1, 2026. The baseline pooled the same period's historical observations. Player models used a player's prior period distribution shrunk toward that pool. Team scoring used team history, and game totals included matchup context.
- All **18 player period-stat tests** passed the historical screen, with paired Brier differences from **−0.04212 to −0.01086**. Game totals passed for Q2, Q4, and the first half. Team-scoring results were mixed, and all six missed the historical gate. In total, **21 of 30** market-period tests passed that screen.
- **30 forecasts were frozen prospectively** for Philadelphia at Charlotte on December 21, 2026. They cover six periods and five market families. At reporting time, **30 were pending and zero had settled**. The prospective gate requires at least 150 rows per period and market, across at least five dates, with paired skill evidence.

[Period benchmark and initial capture receipt](period-models.json)

## Joint simulation

The experimental simulator draws intact historical player or game outcomes. Earlier minutes, role, usage when available, scoring, and pace change the weights. The same-game draws retain opposing-player and team-scoring dependencies. Comparators use unweighted intact outcomes and the product of equally conditioned marginals.

- In **1,039 cases per same-player menu**, the unweighted baseline beat the weighted joint estimate. Brier was **0.0660 versus 0.0673** for points with rebounds, and **0.0745 versus 0.0775** for points with assists.
- In **619 cases per same-game menu**, weighting beat the unweighted estimate for both tested menus. Conditional independence still beat the weighted joint estimate for opposing-player points, **0.2029 versus 0.2061**. For assists with game total, the two methods were nearly tied at **0.2474 versus 0.2473**.
- Moving from 256 to 2,048 draws lowered Monte Carlo error in every test. Brier changes varied. The tests concern two-condition historical menus. Newly captured qualifying joint-model cases remain at zero.

## AI Prediction History and learning

The dedicated view uses the original pregame publication and verified postgame revisions from the existing AI archive. A current grade cannot change the original conditions, probability, or rationale. Main forecasts, published experimental alternatives, and archive-only work have distinct labels. The history retains failed forecasts and displays the relevant player, team, statistic, score, and outcome when verified.

At the measured cutoff, the live archive held **15 published experimental combinations, 0 main forecasts, 4 wins, and 11 losses**. Observed success was **26.7%**, with **35.7%** mean original estimate, a **+9.0 percentage-point calibration gap**, **0.2074 Brier**, and **0.6050 log loss**. Unique graded conditions went **10 for 22**. A non-overlapping sensitivity check retained eight combinations. Only **one unique matched slate** had scored results for the AI versus statistical-engine comparison, and the methods tied on that slate. These results establish no model advantage.

The existing background job evaluates published conditions against verified boxes, compares measurable expectations with actual workload and statistics, and adds supported findings to individual and shared analyst memory. Future manually requested research can retrieve those lessons. Ollama inference remains manual. The personal tracker uses its separate database.

## Regression and reproduction

- The tracker detects **Markets**, **Legs**, **Picks**, and **Selections** as count headers. A partial screenshot labeled **12 Markets** requires review.
- The archive and dashboard regression fixtures check original-versus-revised values, publication timing, outcome and market filters, and reading history without inference or network. Screenshot fixtures are fictional.
- The full regression suite finished with **586 passed and 4 skipped**. The live archive rendered after the dashboard reload. The tracker bankroll reconciled and the existing background worker reported a fresh heartbeat.
- Both benchmark modules used local cached data and made zero provider requests. The AI archive and tracker were backed up separately before rollout.

```bash
.venv/bin/python -m src.phase61.benchmark --output docs/phase61/feature-and-simulation-benchmark.json
.venv/bin/python -m src.phase61.periods benchmark --output docs/phase61/period-models.json
.venv/bin/python -m src.phase61.periods prospective
.venv/bin/python -m pytest -q
```

## Interface

Chrome verified the Won and Lost filters, complete headings, headshots, logos, and zero horizontal overflow at both widths. The desktop capture opens the original reasoning and postgame review on the losing example.

[Desktop AI Prediction History, 1440 px wide](desktop.png) · [Mobile AI Prediction History, 390 px wide](mobile.png)
