# CourtPredict Phase 4.2 implementation report

December 5, 2026

## Changes and retained data

CourtPredict now builds a research feed for the cached NBA slate. It forecasts team winner, spread, game total and team total from paired score draws. It can evaluate player, team and mixed conditions across a single game or several games. The dashboard adds automatic combinations, a manual builder, shot maps, advanced team pages and a matchup center. The existing worker continues collection, pregame capture, postgame settlement and nightly learning. The dashboard uses the local store.

The audit found that the earlier interface restricted combinations to one player, the statistical settlement registry omitted free throws made, and several player photos were missing from the local catalog. The new slate engine supports multiple players, teams and games. The settlement registry now handles free throws made separately from attempts. Stable player IDs, verified local WebP files and initials fallbacks cover the portrait paths. The model worker also regenerates older feature cache entries when its column definitions change.

The original app, archived research views, schedule and data commits, predictions, official results, corrections, model candidates and ledgers remain available. The pre-change suite passed 214 tests. The pre-change backup includes 777 checksummed files and its manifest, at `/private/tmp/phase42-before/nba-20261205T043555-a19f7447`.

## Data sources and coverage

- **Verified box scores and schedule.** The existing NBA data pipeline validates and stores final boxes and their revisions. Team forecast history pairs home and away rows from verified revisions. The training replay used 6,477 complete prior team score pairs, with 1,200 paired score residuals kept for draws.
- **Located shots.** The published archive contains 219,160 validated shots in 1,230 of 1,230 games from the 2025–26 regular season, October 21, 2025 through April 12, 2026. The archive was checked against verified team field-goal attempts. Court charts use actual coordinates and display volume, makes, efficiency or points per shot. Offensive and opponent defensive views share zone definitions, including corner threes and restricted-area attempts. Empty zones and missing coverage indicate unavailable evidence. [Advanced data details](phase42-advanced-data.md)
- **Team profiles.** Available team offense and defense inputs include points, shooting efficiency, rebound counts and share, turnovers, fouls, free-throw rate and recent opponent results. Ratings and pace use estimated possessions. Team profiles also summarize opponents by statistical roles using earlier games. A player's role requires at least 12 verified appearances before the selected window. A role group needs at least three games and 60 verified minutes in the window. Matchup possessions provide separate evidence about individual defenders. [Advanced data details](phase42-advanced-data.md)
- **Play-by-play.** Validated transport contains 588,785 events across 1,229 of 1,230 games in the same window. The play-by-play for game `0022500232` was excluded after a final-score conflict. Historical substitution reconstruction validated 1,159 games and 37,505 five-player stints, including 37,245 with positive duration. Seventy play-by-play games failed lineup verification because of ambiguous or conflicting evidence. The historical lineups describe observed rotations. Pregame starter confirmation depends on timestamped pregame evidence. [Advanced data details](phase42-advanced-data.md)
- **Individual defense.** The archive contains 240,839 observed defender-pair rows from 1,230 games. The matchup center can show past scorer–defender observations, exposure and results when enough history exists. Those observations describe recorded possessions. Future defensive responsibilities remain uncertain and no assignment is inferred from position labels alone. Defender effects are outside the deployed models. [Advanced data details](phase42-advanced-data.md)
- **Injuries and teammate availability.** The local NBA injury-report cache had 50 document records and 1,789 parsed rows spanning seven scheduled game IDs dated December 3–5, 2026, with 60 distinct identified player IDs. Report rows include repeated observations and updates. The app uses observed report time and confirmed participation status when available. Same-team with/without comparisons use verified historical appearances and report sample sizes as associations. No complete historical pregame injury or starting-lineup series was available for the benchmark.
- **Tracking and other gaps.** Verified coverage for drives, touches, passes, potential assists, tracking-derived shot openness and individual movement measures is unavailable. Court maps and team profiles use their available observed inputs. Defender assignment before tipoff, referee effects and tracking-based projected role adjustments have no validated production model. The local NBA CDN play-by-play probe returned HTTP 403. The published archival data uses the Apache-2.0 `jsierrahoopshype/nba-data-archive` release. Current live feed access and historical publication dates for that archive remain unverified. [Advanced data details](phase42-advanced-data.md)

## Forecasts, settlement and learning

The frozen production classifiers remain points ≥20, rebounds ≥5 and assists ≥3. The points and assists pipelines use boosting, and rebounds uses an MLP. The Phase 3 production champion registry showed no promoted adaptive pointers at the audit. The added estimates are labeled empirical, shadow or experimental according to their evidence. [Frozen model metadata](../models/metadata.json)

The player research and outcome schema supports points, total and offensive and defensive rebounds, assists, made and attempted threes, made and attempted free throws, made and attempted field goals, steals, blocks, turnovers, minutes, PRA, points plus rebounds, points plus assists, rebounds plus assists, steals plus blocks, double-doubles and triple-doubles. Free-throw conversion is a dedicated regression research target conditional on recorded attempts. Phase 4.2 offers separate FTM and FTA thresholds. Custom thresholds use validated historical donor support where available. A player with zero official attempts has a valid FTA/FTM outcome and no defined conversion percentage. Simulated makes stay within their attempts. Rows lacking a verified rebound split do not manufacture offensive or defensive counts.

Player projections use earlier boxes and prior rolling histories. Minutes research adds prior workload and matchup context and evaluates player bands. Training builds downstream minutes features out of fold from strictly earlier dates. Recent official availability is eligible when timestamped before the prediction. Feature snapshots and artifacts retain their cutoff and version. Operational observations retain retrieval or publication clocks, with conservative next-morning conventions for the legacy historical seed. Shot feature reconstruction uses earlier game dates and the archive's actual later ingestion timestamp remains visible.

One fitted score distribution supplies team winners, signed spread, game total and team totals, including push outcomes for applicable integer lines. Teams and lines on the same game reuse identical scores. The internal nightly worker fits FTM and FTA regressions and cycles broader statistical families and threshold candidates within its resource budget. It writes a named experimental score candidate as a local artifact. The existing adaptive player promotion checks still require paired historical and prospective evidence, and earlier model versions stay available. The score experiment has no team production champion.

The forecast ledger keeps a record's exact legs, side and line, cutoffs and timestamps, source model versions, versioned inputs and result status. It updates eligible labels from verified box scores, records probability errors, retains result revisions and supports partial cross-game settlement. A postponed or changed tipoff preserves the original recorded conditions. The worker automatically settles statistical shadow combinations. Phase 4.2 has no qualifying champion combinations for paper selections. Imported exact combined quotes remain reported prices with unverified settlement terms. No verified exact combined quote or payout evidence was available during the current-slate audit.

## Chronological player and team benchmark

The local benchmark evaluated 26,133 player appearances from 566 players and 1,230 held-out team games in 2025–26. Player baselines use recent player history. Scoring trials trained earlier and held out later games and used observed prior dates for rolling states. Team trials compare box-score history, team rate and rest features, and Elo. The JSON records sample counts, fit and calibration partitions, accuracy, F1, ROC-AUC, Brier score, log loss, interval coverage, calibration bins, and day-clustered confidence intervals where applicable. [Benchmark implementation](../src/phase42/model_benchmark.py)

- **Free throws made.** Direct contextual MAE was 1.3373 versus 1.3583 for the recent average. Chronological minutes brought MAE to 1.3362. Modeling attempts × conversion returned 1.3370. For 4+ makes, the held-out calibration trial scored Brier 0.10679, log loss 0.34836, accuracy 85.51%, ROC-AUC 0.8362 and F1 0.4491. The recent hit rate scored Brier 0.11348 and F1 0.4990.
- **Free-throw attempts and conversion.** Direct attempts MAE was 1.6254 versus 1.6501 for the recent average, with 1.6245 using projected minutes. For 5+ attempts, the calibrated Brier score was 0.09801 versus 0.10403 for the recent hit rate. ROC-AUC was 0.8452 and log loss 0.32300. The conditional conversion model scored MAE 0.2205 on 14,765 appearances with at least one attempt. The recent-conversion reference had MAE 0.2253 across the 14,619 observations with a usable reference. The artifact retains overlap statistics separately.
- **Projected playing time.** With contextual features, minutes MAE was 4.888 versus the recent-average baseline of 5.176. RMSE was 6.361, mean signed error −0.031 minutes, and the nominal 80% interval covered 80.48% of appearances. Based on prior average minutes, MAE was 5.647 for under 15 minutes (5,842 rows), 5.054 for 15–24 (9,218 rows), and 4.349 for 25+ (11,073 rows).
- **Points and defensive categories.** Points MAE was 4.5757 with chronological projected minutes, 4.5828 for the direct contextual model, 4.5865 for the shot-component model and 4.6940 for the recent average. Blocks favored the recent baseline on MAE, 0.5106 versus 0.5203 for the contextual Ridge model. The original classifiers target specific fixed thresholds and keep their separately recorded validation evidence. [Original external validation](../results/tables/external_validation_2026-27.csv)
- **Court-zone ablation.** The held-out comparison used 12,766 player observations after January 15, 2026, from a verified year of 219,160 shots. Points MAE was 4.6504 with box context, 4.6533 with the addition of offensive zones, and 4.6530 with both offensive and defensive zones. The combined difference was +0.00264 MAE with a day-cluster 95% interval of [−0.00007, +0.00544]. Later archive retrieval makes this an event-date reconstruction. Court-zone features remain experimental. Positional defense, individual defenders, lineup stints, injury history and tracking have no separately validated prediction gains available from this audit.
- **Moneyline.** On all 1,230 held-out games, team rate and rest features scored Brier 0.21163, accuracy 66.42%, F1 0.7065, ROC-AUC 0.7199, log loss 0.61176 and expected calibration error 0.03996. The score-history baseline scored Brier 0.21178 and Elo scored 0.21183. The paired Brier difference against score history was −0.00015 with a 95% interval of [−0.00179, +0.00137].
- **Spread.** At home −4.5, Brier was 0.21810, accuracy 64.15%, ROC-AUC 0.7013, log loss 0.62555 and expected calibration error 0.03786. Margin MAE was 11.635 points and RMSE 14.801. The 80% margin interval covered 80.24%.
- **Game total.** At over 225.5, Brier was 0.22790, accuracy 61.95%, ROC-AUC 0.6332, log loss 0.64682 and expected calibration error 0.01906. Total MAE was 15.069 points and RMSE 19.011. The 80% interval covered 80.41%. The enhanced versus box-history comparison did not establish a reduction in held-out Brier across the illustrated spread or total lines.

A separate worker run in a temporary simulation registry trained both free-throw candidates on verified real boxes. On 13,574 paired observations across 86 dates, FTM improved from 1.3354 to 1.3035 MAE, and FTA improved from 1.6285 to 1.5901. The run stored a named team research model. The player candidates missed the existing 0.10 MAE improvement gate and had no paired shadow outcomes, so neither was promoted.

The prior LeBron James result was audited from verified box `0022601202` on December 4. He made 3 of 3 free throws with 28 points in 35.66 minutes. The final legacy empirical model estimated 3.6085 FTM and 4.8465 FTA, with an 80% FTM interval of 1–6. The older individual probability and recommendation ledgers had no saved FTM or FTA condition for him. His exact earlier selected threshold is unknown, so that appearance supplies an official outcome for the audit but no paired probability error.

## Slate combinations and calibration

The browser builder and automated shadow engine support two, three and four conditions, including mixed player and team cases. The local statistical evaluation API also accepts manually specified combinations up to eight conditions. The browser builder reuses local draws for custom lines. The automatic search is bounded by configured candidates and scoring evaluations. Known contradictions are rejected before evaluation. The engine preserves each player's box identities and approximates same-game player dependence using matched historical score environments. Cross-game conditional independence is a modeling assumption. Cards include comparison with independent marginals, sampling uncertainty, dependence bounds and evidence quality. Shared player and team samples do not force a complete roster box-score balance. Exact sportsbook payout and dependence across separate games remain unverified.

The retrospective benchmark reconstructed 30 dates and 90 games from January through April 12, 2026, with 2,048 draws per game. Of 540 player banks, 537 had matched prior game environments. It scored 837 of 1,080 selections, with 243 lacking resolved or played outcomes. Joint Brier was 0.25022 and log loss 0.70177. Multiplying all leg marginals scored Brier 0.25509 and log loss 0.71767. Keeping the team and same-player structure without linked game environments scored Brier 0.25138 and log loss 0.70552. The paired Brier difference versus the latter baseline was −0.00116 with a day-cluster 95% interval of [−0.00221, −0.00005]. The scored evidence comprised 510 two-leg, 246 three-leg and 81 four-leg selections. [Benchmark implementation](../src/phase42/slate_benchmark.py)

Joint expected calibration error was 0.13448 and ROC-AUC was 0.6209. In the 10–20% bucket, 217 selections averaged 15.18% forecast probability and 29.49% observed success. In the 20–30% bucket, 287 selections averaged 25.14% forecast probability and 39.72% observed success. The scored sample therefore shows underprediction at the most common probabilities. New joint forecasts remain in shadow evaluation.

- **Same game.** The 48 general same-game selections scored joint Brier 0.23931 versus 0.23955 from independent marginals and 0.24356 from the unlinked reference. Separate groups included 50 single-player and 92 opposing-player selections.
- **Cross-game.** 441 selections scored joint Brier 0.24777 versus 0.24841 from independent marginals. The paired 95% interval against the unlinked reference crossed zero [−0.00126, +0.00079].
- **Mixed player and team.** 223 selections scored joint Brier 0.25171 versus 0.25206 from independent marginals and 0.25227 from the unlinked reference. The paired interval against the unlinked reference crossed zero [−0.00229, +0.00135].
- **Same team.** 206 selections scored joint Brier 0.26602 versus 0.26673 from the unlinked reference. The paired interval crossed zero [−0.00258, +0.00118].

At the December 5 local pregame check, two games were available in the cache. Boston at Detroit was scheduled at 6:30 p.m. Central and Memphis at Portland at 9 p.m. Central. The 11:47 a.m. Central preview showed team forecasts for both games and 12 team-only shadow suggestions. Eight crossed games and four combined two conditions on the same team. It used 5,000 draws per game and had no exact quotes. No saved pregame player context for those two tipoffs existed when that preview ran. The Phase 4.2 production ledger had zero settled individual, shadow or paper forecasts. Historical comparisons and the isolated simulation are retrospective and fixture evidence, respectively.

## Dashboard, API usage and verification

The **Overview**, **Today's Games**, **Full-Slate Combinations**, **Player Explorer**, **Team Analysis**, **Matchup Center**, **Prediction History**, **Model Performance**, **Learning Activity** and **Settings** views read local provider evidence and saved sources. Game and player cards display support or availability. Shot chart controls show offensive, defensive or comparative zones and present the date and observed support. Legacy models and interfaces remain reachable through the research archive. Among 527 players on the latest cached rosters, 157 had a bundled portrait, up from 52. For the 71 players on the four cached December 5 teams, coverage grew from two to 13. All 30 team logo or wordmark files are bundled. The verified portraits use persistent local WebP files with credit, license and stable NBA identity. Remaining players have initials fallbacks. Additional Wikimedia discovery encountered HTTP 429. [Media manifest](../src/court/assets/licenses.json)

Economy remains the default and reuses the existing shared schedule, injury and result windows. Dashboard navigation, custom lines, local preview and settlement do not request market feeds. The production ledger read on December 5 showed 15 requests that day, of which 9 succeeded and 6 failed, and 275 requests that month. The Odds API recorded zero requests and zero paid credits. The offline archive staging made one release metadata request and six redirect-inclusive transport requests, delivering 15,944,452 bytes for the three checksummed files at zero paid credits. The archive import uses separate per-provider limits of 12 daily and 72 monthly requests with a 30-day cache. Automatic advanced and optional team market collection are off by default. [Provider configuration](../phase1.toml) · [Intelligence configuration](../phase42.toml)

- **Phase 4.2 full regression suite.** The complete suite passed 245 tests with the existing macOS joblib core-count warning. Coverage includes exact optional market ingestion and portrait identity and rate-limit checks.
- **Browser verification.** Loopback Chrome at desktop width 1440 rendered the overview and team wordmarks, reproduced the probability from a saved combination using the original inputs, rendered LeBron's local portrait and actual shot chart, and showed Boston's reconstructed five-player units and defensive map. At 390 pixels the mobile view fit without horizontal overflow. Browser request capture recorded zero external HTTP requests. A separate Streamlit test showed seven supported opponent style groups for Boston.
- **Isolated end-to-end simulation.** The final run created and settled 328 Phase 4.2 individual records across player props, moneyline, spread, game total and team total, plus 576 upstream Phase 2 outcomes. It saved 40 shadow combinations, including 16 mixed, 23 cross-player and nine cross-game combinations. All nine cross-game selections passed through partial settlement after one game, and all 40 scored after two games. Four injury refreshes exercised confirmed and uncertain states, and the score candidate loaded 19 team features. There were zero live requests, production writes, qualifying paper selections and promotions. Two fixture box scores added 24 eligible training observations. The minutes challenger lost a comparison on 120 paired prior rows.

## Files and operation

New source files are under `src/phase42/` for advanced collection, court zones, rotation reconstruction, model fitting, point-in-time score histories, shared simulation, the slate ledger, odds, orchestration, CLI and benchmarks. Dashboard additions are `src/court/{full_slate,intelligence,portraits}.py` and the attributed WebP portraits. New configuration is `phase42.toml`. Test coverage adds `tests/test_phase42_{advanced,integrations,models,simulation,slate}.py`. Modified integration files include `app.py`, `phase1.toml`, `phase3.toml`, court navigation, layouts, profiles and media, Phase 2 configuration, targets and service lifecycle, Phase 3 features, training, inference and model dashboard, and the Phase 4 historical donor, joint and optional odds paths. No core dependencies were added.

Install from the repository directory with the existing Python 3.14 environment. On macOS or Linux, the complete setup and combined worker/dashboard startup are below. The dashboard uses `http://127.0.0.1:8501`. To keep a background worker around independently of the dashboard, run the two commands on separate terminals. [Platform-specific setup](../README.md)

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.phase42 start
```

```bash
python -m src.phase42 serve
python -m src.phase42 dashboard
python -m src.phase42 status
python -m src.phase42 stop
```

Inspection commands use committed local data. Explicit backfill and portrait discovery can use their documented source budgets. `--root` is a global option and goes before the command.

```bash
python -m src.phase42 slate
python -m src.phase42 slate --refresh
python -m src.phase42 paper --mode individual
python -m src.phase42 paper --mode shadow
python -m src.phase42 paper --mode paper
python -m src.phase42 evaluate
python -m src.phase42 usage
python -m src.phase42 advanced-status
python -m src.phase42 backfill 2025-26
python -m src.phase42 lineups
python -m src.court.media discover --limit 100
python -m src.phase42 backup --destination backups
python -m src.phase42 simulate
python -m src.phase42 test
python -m src.phase42.model_benchmark
python -m src.phase42.slate_benchmark --slates 30 --games 3
```

The benchmark artifacts are generated locally at `data/phase1/phase42/model-benchmark.json` and `data/phase1/phase42/slate_benchmark.json`. `phase42.toml` configures draw count, line choices, candidate limits and optional source use. `phase1.toml` configures provider budgets and Economy timing. `phase3.toml` configures training cadence, candidate families and promotion thresholds. Production forecasts depend on the freshness of the verified box score, schedule and player evidence available to the local worker. More prospective captures are required to measure live calibration for the new probabilities.

On December 7 at 10:56 a.m. Central, the combined launcher brought up the local dashboard and one Economy worker. Its first cycle generated four team forecasts and 12 research candidates, saved nine new or revised final boxes, and started the scheduled weekly learning job. The startup ledger recorded seven free requests, including one HTTP 403 from the NBA schedule endpoint and six successful public archive requests. The dashboard health endpoint returned `ok`.
