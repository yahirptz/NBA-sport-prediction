# CourtPredict Phase 4.3 implementation report

December 11, 2026 · Development branch `v4.3-contextual-value-intelligence`

## Baseline before the changes

The checkpoint was commit `9dc1d5a`. The full suite passed 257 tests with three optional native-library skips before implementation. The Dec. 10 audit used the local SQLite revisions and counted one official occurrence for each game, player, statistic and line. Repeated windows and baseline or shadow models did not inflate production counts.

- **Preliminary captures.** 39 snapshots produced 3,180 prediction rows across 13 games. These represented 1,074 distinct conditions and 358 player-game pairs.
- **Official captures.** All 13 games locked a final snapshot. There were 1,032 distinct production forecasts across 344 player-game pairs. Of those, 858 were scored, 174 voided for nonparticipation and zero remained pending. There were 696 correct and 162 incorrect classifications. Accuracy was 81.12%, Brier score 0.12982, log loss 0.40591 and ten-bin expected calibration error 0.02737. The last preliminary and official probabilities gave identical scores on their 858 matching, scoreable conditions.
- **By statistical category.** Points 20+ scored 249 of 286 correct, 87.06% accuracy, Brier 0.08711 and log loss 0.28288. Rebounds 5+ scored 227 of 286 correct, 79.37% accuracy, Brier 0.15394 and log loss 0.48392. Assists 3+ scored 220 of 286 correct, 76.92% accuracy, Brier 0.14841 and log loss 0.45092. The 31 forecasts above 90% averaged 94.98% and hit 90.32% of the time.
- **Locked shadow combinations.** There were 120 distinct sets of conditions, including 92 cross-game, 27 same-team and one general same-game set. The ledger recorded 18 wins and 102 losses. Excluding five selections whose original joint markets could not be scored after voided legs left 115 scoreable records, Brier 0.13784 and log loss 0.44779. The mean joint probability was 26.42%, compared with a 15.65% observed success rate. The four occupied probability bands from 10% through 50% all overpredicted on this one slate. The selections share games and are statistically dependent. The local ledger held zero genuine combined quotes and zero verified price-based paper selections.
- **Prospective reliability by band and selection length.** Mean forecast and observed rates from the 0–10% band through the 90–100% band were 4.1% and 3.5% (282), 14.6% and 11.0% (127), 24.4% and 22.8% (92), 35.0% and 27.1% (70), 44.6% and 43.2% (81), 54.6% and 46.8% (47), 64.6% and 59.4% (32), 74.4% and 71.7% (46), 84.7% and 82.0% (50), and 95.0% and 90.3% (31). Two-, three- and four-condition shadow selections recorded Brier scores of 0.15415 (82), 0.08360 (29) and 0.19674 (4). Those are descriptive single-slate comparisons.
- **Nightly learning.** Dec. 10 skipped training for insufficient new evidence. The Dec. 11 3 a.m. run completed six challenger fits and one experimental team model. The production adaptive registry held zero promoted champions. The frozen models remain points and assists boosting and rebounds MLP. The Phase 4.2 audit documents the existing empirical and dedicated experimental models. The new replay favors certain contextual predictors in some markets without establishing a deployable winner. [Phase 4.2 model inventory](phase42-report.md) · [Frozen model versions](../models/metadata.json)
- **5:20 p.m. manual run.** Six player fits returned parameters already registered, so the run registered zero new player models. An experimental team model fitted and remains under evaluation. Learning Activity now identifies the all-duplicate result as “No new player model.”

## Context, traceability and mistake analysis

`ContextResearch` builds deterministic claims against a saved pregame cutoff. It records the calculation, named split, original verified game observations, date range, source, availability and validation status. The browser can drill into the source rows. Versioned report files retain each saved set of claims and original forecast inputs separately from later grades. The existing worker sends reports to one local research thread after pregame work. The scheduler defers research dispatch around official final windows and retains its existing job and provider locks.

The split registry covers recent windows of 3, 5, 10, 15 and 20 games, current and previous seasons, career, venue, rest, opponents, comparable team styles, and verified with/without-teammate samples. It reports comparable support, estimates, medians, uncertainty and effects relative to the player baseline. Wilson intervals, shrinkage, Holm adjustment and later dated observations control small samples and repeated tests. Reports carry both favorable evidence and adverse evidence or limits. Opponent ranking and role calculations use basketball evidence available by the relevant checkpoint. Current roster and injury statements require published or retrieved pregame evidence. Recorded shots and defender pairings keep their historical observation dates. Future minutes, results, lineups and defensive assignments cannot enter the observed sample.

In the verified Spurs–Celtics snapshot, Jayson Tatum’s over 19.5 points condition hit 19 of 22 current-season games and 18 of 20 recent games. The historic matchup sample was eight of nine hits and was flagged as below the sample requirement. San Antonio’s prior opponents in Tatum’s shot-volume role recorded 24.66 points per 36 minutes across 11 appearances, six games and 305.17 minutes. Those are observed associations. The saved snapshot carries the forecast probability and conditions, and the UI labels the actual shot-zone dates and any missing availability evidence.

Official model error records include player and game identifiers, model version, source box revision, cutoff, probability, actual condition outcome, participation, Brier and log loss. Where both are recorded, the report compares actual and projected minutes, attempts, pace or the target statistic. At initial generation the error archive had 1,344 rows across 17 games. Its recurring-pattern report requires 30 matched rows across five games. No group had that support at the initial check. Causal findings require separate evidence.

## Individual accuracy and calibration

Historical replay used 13,186 verified appearances per target from Jan. 16 through Apr. 12, 2026. Earlier chronological partitions supplied the fits and calibration. The artifact retains all 27 target-by-variant scores and day-clustered intervals. Variants cover trends and rest, opponent rate features, chronological minutes, roles, event-date shot zones, box-score opportunity proxies and the combined feature set. Contemporary historical injuries, projected lineups and player-tracking opportunities were unavailable in sufficient complete point-in-time history for a labeled ablation.

- **Points.** Combined context Brier 0.08963 versus frozen 0.08871. The paired 95% interval for the increase was +0.00022 to +0.00157.
- **Rebounds.** Combined context Brier 0.16492 versus frozen 0.16639. The paired 95% interval for the reduction was −0.00236 to −0.00044.
- **Assists.** Combined context Brier 0.15840 versus frozen 0.15923. ECE increased from 0.00981 to 0.01887.
- **Minutes.** MAE was 4.98 minutes and the nominal 80% interval covered 77.12% of appearances.

Earlier genuine forecasts available for a Dec. 10 calibration trial represented 85 scored observations per target across two dates. The prospective evidence gate withheld fitting. The benchmarks registered no production changes. Existing nightly and weekly candidates cover minutes, shot attempts, threes, free throws, steals, blocks, turnovers, rebound splits and combined statistics. Team moneyline, margin and total estimates remain experimental. [Full contextual ablation](../results/tables/phase43-context-benchmark.csv) · [Benchmark command and data contracts](../src/phase43/benchmark.py)

## Markets, combinations and paper testing

Player Predictions exposes distinct model reliability, statistical probability and market-relative views. Value requires a fresh exact quote and calibrated probability with known settlement terms. Display odds distinguish an exact verified quote, a user-reported price, a mathematical estimate from separate cross-game prices and a model-implied fair price. A paired over/under can provide a proportional no-vig comparison. A model’s fair odds and break-even odds answer different questions. A push or void changes the expected-return calculation. A modeled expected return is available only when the condition and payout rule can be verified. [Odds and settlement tests](../tests/test_phase43_odds.py)

The existing optional Odds API adapter covers documented player props and alternate lines and team moneylines, spreads and totals. It continues to use the persistent cache and provider budgets. The adapter has zero observed production requests or credits in this audit. The documented single-market response does not establish a genuine same-game combined quote. An authorized source can supply an exact package through the verified provider path. Manual imports retain reported provenance. No live combined-package source was verified in this deployment. [Provider markets](https://the-odds-api.com/sports-odds-data/betting-markets.html) · [Provider request documentation](https://the-odds-api.com/liveapi/guides/v4/)

The scheduler's default search considers two and three conditions. The supported range is two through five including opposing players, teammates, different games, and player/team or team-only selections. Same-game scenarios reuse shared score environments. Cross-game independence remains an assumption and reported bounds describe dependence sensitivity. The verifier rejects duplicate or contradictory conditions. The actual-price view defaults to +100 through +200 with selectable +100–+150, +150–+200, +200–+300 and custom ranges. The filter requires an exact active price for the same game occurrences and conditions. Without valid prices the statistical view remains available. No synthetic price enters the actual-price candidate list.

Prospective selections remain in nonmonetary shadow paper testing. The existing earliest-tipoff cutoff and immutable ledger preserve selected legs and prices. Settlement records partial outcomes before the slate completes. A saved quote can generate a hypothetical unit return only when the documented rule supports the exact result. The local zero-quote audit supplies zero genuine price-based prospective returns. The fixture suite exercised a five-condition exact-quote candidate, partially settled it and then verified complete settlement. These are fixture prices and results.

An isolated two-game run stored and scored 328 individual research conditions and evaluated 576 baseline forecast rows. It locked 40 shadow combinations and recorded all 12 cross-game selections in partial settlement after the first game, then settled them after the second. The run passed the earliest-tipoff and original-probability checks with zero external requests or production writes.

## Joint reliability replay

The matched-budget historical replay selected candidates on 16 dates and 32 games from Jan. 1 through Apr. 12, 2026. The new two- and three-condition policy generated 192 selections and scored 142. Fifty lacked a resolved full condition result. The new policy scored Brier 0.20201, log loss 0.58781 and ECE 0.06502. The earlier two- through four-condition policy selected a different sample of 139 scored cases, Brier 0.19177, log loss 0.56663 and ECE 0.06387. That comparison is descriptive because the policies selected different events. On the new policy's exact 142 cases, multiplying the leg marginals scored Brier 0.20546 and log loss 0.59770.

An experimental bounded logit calibration fit 79 earlier scores and tested 63 on seven later dates. It worsened Brier from 0.25182 to 0.27855, log loss from 0.69844 to 0.77138 and ECE from 0.15167 to 0.22610. The day-cluster confidence interval for the Brier change was +0.00360 to +0.05053. Same-team, cross-game and mixed holdout checks were also worse. General same-game support was insufficient. The recalibration was withheld. [Reproducible joint benchmark](../src/phase42/slate_benchmark.py)

## Data coverage, interface and remaining verification limits

The latest verified advanced records end Apr. 12, 2026. Located-shot storage covers 219,160 rows and 1,230 games. Play-by-play covers 588,785 rows and 1,229 games. Observed defenders cover 240,839 rows and 1,230 games. The NBA CDN refused advanced transport during earlier verified probes. The authorized Apache-2.0 historical mirror ends in 2025–26. The public Bill Mill catalog documents current `game_events` and `game_rotations`, including explicit rotation-to-box validation flags, but its normalized feeds need independent import validation and a clear reusable-data basis. The implemented report continues to show advanced evidence dates and gaps, and uses measured box-score proxies when tracking or verified future assignments are unavailable. [Historical archive](https://github.com/jsierrahoopshype/nba-data-archive) · [NBA tracking categories](https://www.nba.com/stats/quicklinks) · [Bill Mill archive data dictionary](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md#game_eventsseasonseason-parquet)

Two bounded Wikimedia runs improved persistent, license-verified player portraits from 157 to 163 of 525 active roster IDs. The six additions included Sam Hauser and Ernest Udeh Jr. The runs examined 50 missing IDs, used 10 successful free transport requests and encountered no rate-limit errors. A shared cache cooldown now observes `Retry-After` for subsequent work. The remaining 362 use stable initials when a matching licensed photo is unavailable.

The interface uses plain-language Over, Under, At least and At most controls. It explains integer pushes as dependent on the actual settlement, and the lower and raise buttons change the selected line by half a point. Player Predictions continues to show saved pregame forecasts once the game starts. Player Explorer links its selected condition to point-in-time research. Daily Research offers Markdown, plain text, structured JSON and a clipboard button. Full-Slate Research exposes individual condition evidence for the saved scenario inputs, including custom builds. AppTest and the live Streamlit connection exercised Overview, Daily Research, linked individual research, Full-Slate discovery and replay, Player Explorer and Learning Activity. Browser control was unavailable for visual desktop and mobile inspection or a native clipboard gesture.

Dec. 10 recorded 68 provider transport attempts, 61 successful. Dec. 11 through the 6:28 p.m. Central check recorded 59 attempts, 36 successful, with zero reported market credits. The Phase 4.3 restart used two schedule attempts, including the successful archive fallback. Local report generation and replay use no provider requests. Economy and the existing scheduled result, injury, nightly training and startup recovery policies remain in operation. The full suite passed 279 tests with three optional native-library skips.

## Live recovery and Dec. 11 forecast

Startup at 5:33 p.m. Central recovered 66 completed games in two passes, writing 2,690 player-game records and 132 team-game records. The 6:14 p.m. Phase 4.3 restart confirmed zero missing or incomplete finals through Dec. 10. The worker generated a report for the San Antonio at Boston NBA Cup matchup after restart with three individual research candidates and 12 shadow combinations. The main pregame ledger held 90 forecasts across 30 eligible players. It had scheduled the official capture for 6:55 p.m. before the 7 p.m. tipoff. The separate research analysis covered 28 players with usable distributions.

## Operation

From the checkout, install the pinned dependencies with `.venv/bin/python -m pip install -r requirements.txt`. Use one `start` process or one `serve` process plus an independent `dashboard`. A process already active on the project root can be checked with `status` and stopped gracefully with `stop` before an upgrade.

```sh
.venv/bin/python -m src.phase42 start
.venv/bin/python -m src.phase42 status
.venv/bin/python -m src.phase43 report --refresh --format markdown
.venv/bin/python -m src.phase43 report --format json --output research.json
.venv/bin/python -m src.phase43 errors
.venv/bin/python -m src.phase42 import-quotes quotes.json
.venv/bin/python -m src.phase42 paper --mode shadow
.venv/bin/python -m src.phase42 advanced-status
.venv/bin/python -m src.phase43.benchmark --output /tmp/cp43-benchmark.json
.venv/bin/python -m src.phase42.slate_benchmark --phase43 --slates 16 --games 2 --samples 750 --out /tmp/cp43-joint-benchmark.json
.venv/bin/python -m pytest -q
```

Provider budgets and Economy windows are configured in [phase1.toml](../phase1.toml). The live market adapter remains opt-in in [phase4.toml](../phase4.toml). Research odds ranges, search limits and condition lengths are in [phase42.toml](../phase42.toml). The existing lock and outcome ledgers retain their previous records. Versioned contextual reports and verified error records are stored beneath the local `phase43` data directory.
