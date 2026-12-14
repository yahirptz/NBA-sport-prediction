# CourtPredict Phase 5.1 implementation report

December 13–14, 2026 · Central time · `v5-1-collaborative-research` · checkpoint `6a3ddeb`

## Final prediction workflow

Open **AI Research Center**, leave **Deep Research** and **Full upcoming slate** selected or choose a game subset, and select **Run AI Analysis**. The controls support two to five preferred conditions or Automatic, player and team statistics, included and excluded categories, a joint probability range and optional experimental paper alternatives. The shortlist can use fewer conditions when the preferred length fails the existing selection checks.

**AI’s Final Prediction** appears immediately below the controls. When the joint model lacks qualifying production validation, the card explicitly displays **No Validated Combination Available** and puts its best experimental paper combination below that result. The remaining alternatives stay in their own expandable section with the Head assessment, supporting evidence, detailed condition research, discussion, simulations, memory and technical information below.

The card displays exact leg thresholds, start times, local team or player images, original probabilities, expected outcomes and available prediction intervals. It shows model-implied fair odds and labels a verified, exact, timestamped market quote separately when present. Unpriced scenarios remain research records. Each combination includes scenario count, marginal and joint estimates, independence comparison, Monte Carlo sampling uncertainty and cross-game dependence assumptions. Sampling precision and estimate calibration are displayed separately.

### Real Dec. 14 slate example

The local Qwen3 8B Quick run examined **11 games**, screened **417 conditions**, and researched four finalists. It finished in **127.8 seconds** across seven local model calls. The final review kept the production abstention and displayed one differentiated experimental paper alternative.

- **Boston to win against Washington** at **6:30 p.m. CT**. The saved marginal was **82.34%** with a projected Boston scoring margin of **+13.25 points**.
- **Los Angeles Lakers to cover −7.5 against New Orleans** at **9 p.m. CT**. The saved marginal was **53.88%** with a projected Lakers scoring margin of **+8.91 points**.
- The model estimated **44.36%** jointly across **5,000 scenarios per game**, with a sampling interval of **42.66%–46.07%**. The cross-game conditional factorization produced the same figure as the leg independence comparison for this combination. Model-implied fair odds were **+125**, and an exact verified market quote was unavailable.

Run `56e8a082877a45079320f63172a88b60` published at **11:55:24 p.m. CT on Dec. 13**, before the next slate’s first tip. It saved four forecast records and 19 individually measurable expectations for grading. There were zero shared collection transports or direct external basketball requests in this run. [Complete Discord-style export](docs/phase51/real-research-example.md)

Desktop and mobile Chrome views rendered both team images without horizontal overflow or remote requests. [Desktop screenshot](docs/phase51/dashboard-desktop.png) · [Mobile screenshot](docs/phase51/dashboard-mobile.png)

## Statistical screening and safeguards

The worker searches frozen CourtPredict forecasts first. If the saved slate misses the requested research scope or preferred length, the explicit analysis can generate additional candidates from the existing game-scenario simulator using one bank for each retained input pair. Exact thresholds, NBA game occurrence, model snapshot IDs, original cutoffs, dependencies and settlements travel with each candidate. The bounded search accepts combined player statistics, player and team conditions, moneyline, handicap and score totals. A real scope check produced four-condition player alternatives, including a points-plus-rebounds-plus-assists condition, and used three conditions during a team-only five-condition request.

Production selection requires the existing safety review, validated exact marginals, explicit calibration evidence for the joint estimate, fresh input coverage, and a verified Head decision that survives the Skeptic check. The models evaluated for this release retain experimental joint status. Evidence-referenced findings and disagreements can change the order of otherwise eligible candidates. Probabilities, intervals and settlement are fixed by the statistical engine. A condition that reaches tipoff before publication is excluded from the pregame archive, and a subsequently verified early start can void a previously recorded condition.

## Verified analyst collaboration and memory

The local model performs independent investigation first. The run then records verified findings in a shared discussion, opens a bounded number of targeted Skeptic challenges, allows a scoped specialist response, and asks the Skeptic to recheck the relevant new evidence when scope permits. The Head receives the verified findings, responses and unresolved objections. The displayed discussion records actual evidence references, status, author and linked challenge. It consists of findings and responses formulated for the research report.

Compact citation IDs are scoped to the candidate, role and currently offered evidence. Python validates each reference and inserts any numeric value from the immutable packet. The audit separates unverified numerical prose, unsuitable statement wording, duplicate citations, inaccessible evidence and schema or tool failures. Prior source reviews keep their original evaluation times.

In the real Quick run, the Skeptic challenged the lack of production validation for the Boston–Lakers combination. The Statistical Analyst responded with the original joint estimate, using four saved evidence references. The objection remained unresolved. The report kept the alternate paper classification. The run stored 12 discussion messages, 35 verified citation receipts, and six rejected claims or statements, including four containing unverified numerical prose. The live prompt retrieved seven scoped memory entries.

Individual memory stores role and claim, date, original evidence, model version, observed outcome, review status and counterexamples. Shared retrieval is bounded and drawn from applicable subjects, opponents, market families and review times. A single forecast outcome is one observation. A single successful combination cannot validate an explanation. Forecast outcomes, directly measurable projections, historical context, and verified discussion resolutions have distinct record types. Archived reports are indexed in bounded batches when useful. Outcome reviews append by verified result revision and keep their lineage.

## Controlled local benchmark

The controlled Quick runs used the same frozen evidence snapshot from two real Dec. 13 NBA games, with 58 conditions screened and four finalists. All models were quantized Q4_K_M and ran locally on the Apple M4 Pro MacBook Pro with 24 GB memory. The probe battery covered numerical reasoning, tool selection, contradiction selection, scoped memory retrieval and the abstention rule. Elapsed times cover their corresponding inference workflows. Memory is the Ollama loaded-model estimate. [Qwen2.5 7B artifact](https://ollama.com/library/qwen2.5:7b) · [Qwen3 8B artifact](https://ollama.com/library/qwen3:8b)

| Model and workflow | Exact probes | Runtime | Loaded memory | Verified receipts | Finalists covered | Discussion messages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 3B, independent control | 4/5 | 14.0 s | 2.16 GB | 10 | 1/4 | 0 |
| Qwen2.5 3B, collaborative | 4/5 | 23.5 s | 2.16 GB | 20 | 1/4 | 5 |
| Qwen2.5 3B, collaborative with memory | 4/5 | 36.8 s | 2.16 GB | 16 | 1/4 | 4 |
| Qwen2.5 7B, collaborative | 5/5 | 114.9 s | 4.74 GB | 13 | 4/4 | 10 |
| Qwen3 8B, collaborative | 4/5 | 155.9 s | 5.92 GB | 45 | 4/4 | 14 |

Qwen2.5 7B produced a partial collaborative report during the controlled run. Qwen3 8B completed, cited 21 distinct contrary references, and covered all four finalists. It is the default for measured research coverage. Qwen2.5 3B remains a lower-latency local option. The standalone abstention probe missed by Qwen3 8B demonstrates the need for the independent Python eligibility gate. Every controlled final result respected the production abstention and preserved the original statistical probability. The roughly 9.9 GB of benchmark weights were downloaded once. The measured inference and memory workflows made zero external basketball requests and require zero recurring LLM API fees. [Machine-readable benchmark](results/phase51-benchmarks.json)

The 3B treatment added ten scoped records from previously archived genuine research to the identical basketball snapshot. It cited six of the attached memory references. It produced fewer verified receipts than collaboration without memory, covered the same number of finalists, and left one challenge unresolved in both treatments. The independently run 3B control was faster and covered the same finalist count. This sample shows what the discussion and memory contributed and where they added time without improving coverage.

The first full-slate Qwen3 8B Deep session hit the original per-call timeout and was cancelled with its checkpoints intact. The revised Deep path analyzed eight finalists in groups of at most four, with a 620-token response limit per call and a 75-second timeout. It completed all nine roles on the same frozen NBA evidence in **353.5 seconds**, with **25 successful local calls**, 153 verified citation receipts, 67 discussion messages and two unresolved disagreements. Ollama reported **6.32 GB** loaded memory. This replay was isolated and registered no new production research.

## Automatic evaluation and history

Published research is saved in append-only prediction and grade records. The ordinary worker appends exact condition results, overall outcome, pushes, voids and separately observed minutes or opportunity errors when their sources become available. The dashboard reopens archived cards, reports, discussion and memory without inference. History filters include date, categories, mode, model version and evaluation status. Calibration display excludes combinations whose games have already contributed an observation and groups the retained sample by analysis date.

An isolated grading replay used an originally published two-player San Antonio–LA Clippers combination and the committed NBA box revision. The frozen joint estimate was **49.04%**. Under 5.5 rebounds won with zero, and under 0.5 offensive rebounds lost with one, so the full combination lost. The separately graded game-total estimate was **223.33** against **217** actual points. The replay used zero new Ollama calls, external requests or production writes.

## Engine and challenger progress

One background worker is running on the Phase 5.1 code. Startup reported one missing verified box for Sacramento–New Orleans on Dec. 13. It recovered the box at **12:01 a.m. CT on Dec. 14** through the existing fallback after the provider made the data available. The recovered box included **35 player records**, with **22 players who appeared**. The quality check then showed **zero missing and zero incomplete games**, and the worker prepared **387 player feature snapshots for 11 upcoming games**. It subsequently graded all 23 expectations from the previous Phase 5 report and resolved its four statistical forecasts with one win and three losses. The legacy memory index preserved 14 receipts and linked exact confirmed observations to their grade revisions.

The Dec. 1–13 read-only prospective audit, taken before the last box arrived, counted **335** official minutes player-snapshots from **13 games**, with **261** graded and **4.32 minutes MAE**. It found **326** captured opportunity conditions, with **250** matched and scored. Of **308** archived joint combinations, **277** had exact scores. The original joint estimates recorded Brier **0.1777** versus **0.1737** for the matched independence diagnostic in that audit. The adaptive registry held **125 candidates and zero deployments**. [Live benchmark and audit measurements](results/phase51-benchmarks.json)

## Operating commands

```sh
ollama pull qwen3:8b
.venv/bin/python -m src.phase42 start
.venv/bin/python -m src.phase5 run --mode deep
.venv/bin/python -m src.phase5 run --mode quick --scope player --legs 4 --stat pts --stat reb --no-refresh
.venv/bin/python -m src.phase5 history
.venv/bin/python -m src.phase5 show ANALYSIS_ID --format markdown
.venv/bin/python -m src.phase5 show ANALYSIS_ID --format json
.venv/bin/python -m pytest -q
```

Use repeatable `--game` and `--exclude-stat` flags to scope a run. `--validated-only` hides experimental alternatives. `--no-refresh` is appropriate when replaying a measurement or using fresh saved evidence. Live manual research asks the independent collector for essential refreshes when needed, under the existing cooldown, cache, and deadline rules.

The comparison harness takes a previously exported `.report.snapshot` as `--snapshot`. Supply a matching frozen packet with added role-scoped archive references using `--memory-snapshot` for the paired treatment. It verifies the original evidence matches before inference.

```sh
.venv/bin/python -m src.phase5.benchmark --snapshot /tmp/frozen-research.json \
  --models qwen2.5:3b qwen2.5:7b qwen3:8b --baseline qwen2.5:3b \
  --output /tmp/phase51-comparison.json
```

## Verification

The full regression run passed **417 tests**, with three skipped and the existing macOS joblib core-detection warning. The final UI edit also passed all seven dashboard and manual-launch tests. Browser verification used actual Chrome at desktop and mobile sizes with remote requests blocked. The archived report and three download formats reopened without invoking the model. The stored discussion includes the actual evidence-backed Skeptic and Statistical exchange.

## Known limits

Experimental joint forecasts depend on available player participation, playing-time and team environment assumptions. Verifiable market prices and advanced tracking are limited by existing sources. No test in this release establishes that collaboration improves realized forecast calibration. The latency measurement varies with model context, mixed basketball coverage, cache state and the amount of disagreement. Advanced adaptive memory and model promotion remain subject to their independent validation workflow.
