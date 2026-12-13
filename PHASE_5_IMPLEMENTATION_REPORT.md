# CourtPredict Phase 5 implementation report

December 13, 2026 · Central time · `v5-local-basketball-research` · checkpoint `35b8057`

The AI Research Center is available in the existing CourtPredict dashboard. It runs one explicitly requested local research job at a time. The ordinary worker continues to collect data, lock statistical forecasts, evaluate results, and run scheduled learning. Phase 5 adds a separate research archive and grades its eligible publications using verified box revisions.

## Running an analysis

Open **AI Research Center**, choose the full upcoming slate or a game, choose the research mode and then select **Run AI Analysis**. Deep Research is the default. The optional **Check Ollama connection** button lists locally installed models. The worker also checks the selected model when an analysis starts. Page visits, navigation, reloading, and selecting a mode or game issue no inference or provider requests.

The control panel shows remaining games, time until the first tip, shortlist budget and data freshness. It shows the active analyst, successful and failed roles, and offers cancellation. A separate low-priority process handles manual work. The archive prevents duplicate runs across browser sessions and preserves checkpoints. Reopen prior sessions and export Markdown, text, or JSON without running a model. **Copy Research Report** places formatted Markdown in the clipboard.

Quick analyzes up to four shortlisted conditions with Statistical, Skeptic, and Head roles. Deep and Maximum examine the full eligible slate and use nine roles, with up to eight and fourteen shortlisted conditions. Maximum gives each role batches of at most five conditions. The local tool budget is shared across the run rather than resetting per role. Candidate menus include player conditions, team conditions, and existing paper combinations. Each game can be screened even if its statistical input is still pending. The evidence packet records availability and skipped conditions.

Quick keeps the full recent appearance windows and the current season split in a shorter report. The complete evidence, including the additional comparisons, remains in the saved JSON. New human-readable reports display the configured league timezone, currently Central time.

## Analysts and tools

| Analyst | Evidence and responsibilities |
|---|---|
| Statistical | Threshold reliability, exact-line production and challenger probabilities, recent and season hit rates, model projections, intervals and projected minutes |
| Offensive | Usage and workload, attempts and conversion, verified shot zones, pace, teammate makes and reconstructed opportunities |
| Defensive | Opponent allowed statistics, efficiency, zones and comparable roles, with observed assignment coverage distinguished from projections |
| Injury and Rotation | Verified report receipts, roster availability, lineup evidence, conditional minutes and uncertainty, and comparable teammate absences |
| Matchup | Opponent, venue, rest, role and comparable observed context with sample sizes |
| Correlation | Original linked scenario probabilities, individual marginals, dependence assumptions and available sampling bounds |
| Memory | Matched prediction errors, evaluated claims, model versions, observed counterexamples and persistent failure patterns |
| Skeptic | Thin or overlapping samples, uncertain participation, stale or experimental inputs, and evidence against a proposed condition |
| Head | Consolidates already verified claims, preserves dissent and uses the saved research scope and probabilities |

The allowlisted read-only tools are `player_statistics`, `recent_hit_rates`, `season_hit_rate`, `opponent_defense`, `matchup_history`, `teammate_absence`, `projected_minutes`, `model_forecasts`, `joint_simulation`, `research_memory`, `court_zones`, `opportunities`, and `availability`. They serve Python-calculated facts for known candidates under each role's scope. They share the run's memoization and tool budget. Actual team and joint forecasts reuse their original engine evidence. A missing normal player snapshot can be represented by a separately labeled local statistical preview. A preview neither writes to the official ledger nor changes a production probability.

All roles see one committed, time-stamped evidence packet. It freezes the scheduled slate, roster and injury receipts, available box and play-by-play evidence, original statistical inputs, forecast versions and analysis cutoffs. Recent 3, 5, 10, 15 and 20 appearance windows sit alongside the season sample. Their overlap is explicit. Simulations distinguish experimental probabilities from validated production forecasts. Maximum adds nearby-threshold sensitivity from the same pregame distribution where supported. Missing tracker observations, future updates and unverified defensive assignments remain unavailable.

Python calculates the displayed values. The model selects permitted evidence IDs and adds cited qualitative interpretations. Unknown, duplicated, out-of-scope or future evidence fails validation, and prose containing unsupported numbers or endorsement language is withheld. The head only receives evidence cited by earlier roles and cannot override a skeptic's rejection or the engine's existing paper abstention. The render path can still explain the underlying saved evidence if an analyst response fails. Earlier output containing a copied template sentence or promotional wording exposed a presentation weakness during testing. The final prompt and renderer suppress that boilerplate and restrict endorsement language. Previously saved reports and raw audit results are preserved.

## Local model benchmark

Qwen2.5 3B Q4_K_M is the configured default. It was installed once using Ollama on the user's MacBook Pro with Apple M4 Pro and 24 GB of memory. The existing LLaVA 7.24B Q4_0 installation was tested for comparison. Both returned parseable structured objects in three small evidence and tool probes. Both missed all three strict expected-action checks in that first prompt. Qwen used 2.08 GB of loaded model memory and took 4.21 seconds across the probes. LLaVA used 4.43 GB and took 7.67 seconds. The probes cover evidence selection, unsupported probability handling, and tool routing. The full research runs below measure Qwen's end-to-end behavior with real basketball evidence. [Qwen2.5 local model](https://ollama.com/library/qwen2.5:3b) · [LLaVA local model](https://ollama.com/library/llava:latest)

The Ollama client uses a literal loopback HTTP origin, verifies the selected installation and digest, and disables redirects and environment proxies. It uses one loaded local model for all roles. There are no paid LLM keys. The run records actual prompt and response tokens, elapsed time, and Ollama's loaded-model memory estimate, which is distinct from total machine memory consumption. The configured call timeout is 45 seconds. The numbers below are observed runs and are sensitive to slate size, model output and cache state. [Ollama chat response telemetry](https://docs.ollama.com/api/chat) · [Ollama loaded model inventory](https://docs.ollama.com/api/ps)

| Run | Games | Screened / shortlisted | Roles completed | Ollama calls / invalid | Input / output tokens | Verified / rejected citations | Tools requested / run | External requests | Loaded memory | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Quick | 6 | 228 / 4 | 3 / 3 | 3 / 0 | 2,455 / 587 | 8 / 9 | 0 / 0 | 0 | 2.16 GB | 26.1 s |
| Deep | 6 | 228 / 8 | 9 / 9 | 13 / 1 | 18,457 / 4,020 | 60 / 39 | 6 / 6 | 0 | 2.32 GB | 144.4 s |
| Maximum, initial | 6 | 228 / 14 | 7 / 9 | 16 / 6 | 41,716 / 13,794 | 92 / 46 | 10 / 10 | 0 | 2.39 GB | 429.3 s |
| Maximum, batched | 3 | 87 / 14 | 9 / 9 | 29 / 0 | 32,170 / 5,412 | 69 / 69 | 6 / 6 | 0 | 2.39 GB | 212.2 s |
| Quick, production publication | 4 | 107 / 4 | 3 / 3 | 4 / 1 | 3,802 / 1,146 | 10 / 10 | 0 / 0 | 0 | 2.16 GB | 46.4 s |
| Quick, final prompt check | 3 | 87 / 4 | 3 / 3 | 3 / 0 | 2,544 / 414 | 9 / 3 | 0 / 0 | 0 | 2.16 GB | 22.0 s |
| Quick, release check | 3 | 87 / 4 | 3 / 3 | 3 / 0 | 2,470 / 455 | 5 / 11 | 0 / 0 | 0 | 2.16 GB | 13.7 s |

Citation counts are verifier decisions across roles. Rejections include duplicates, unsupported references, and references a role could not use. They do not estimate a population hallucination rate. The final prompt and release checks ran in isolated archives and registered no new production items. The release run exercised the configured 440-token response limit and generated the shorter report in Central time.

The first Maximum attempt processed fourteen finalists in broader calls. It took 429.3 seconds and produced six length-limited responses. The Statistical and Skeptic roles failed. The partial archive retains the other roles. The batched rerun covered fourteen finalists from the three games still upcoming at its later cutoff. It completed all nine roles in 212.2 seconds with zero invalid responses. These were different slate cutoffs. The run validates the smaller batch size without constituting a same-slate speed comparison. The compact result file separates demonstration, original failure and subsequent release checks.

## Real-data report and publication

At 3:59:13 p.m. the production Quick run froze the four remaining games and screened 107 candidate conditions. It surfaced T.J. McConnell's **at least three assists** using an original **72.1%** production estimate. A separate shadow estimate was **76.4%**. The saved distribution projected **4.94 assists** with a range of **2–8**, and the conditional minutes estimate was **16.41** with a range of **13.46–19.68**.

McConnell hit the condition in **3/3**, **3/5**, **8/10**, **12/15** and **17/20** recent appearances and **8/11** current-season appearances. Those windows share games. He hit **9/11** against Detroit and **8/11** in verified teammate boxes without Tyrese Haliburton. Haliburton was listed out in the saved report. The matchups and absence groups overlap other samples and support descriptive context. The on-court estimate of **11.1 teammate makes** is a play-by-play exposure proxy. The reserve-minute error pattern in the memory archive averaged **1.62 fewer actual minutes than projected** over **252** recorded cases and **five dates**, adding a concrete playing-time concern. The team and joint candidates were separately marked experimental paper research.

The report published at **3:59:59.959 p.m.**, before the earliest 4 p.m. scheduled tip in its scope. It registered **four research conditions and 23 measurable expectations**. Four duplicate expectation scopes were retained in the exclusion receipt. All accepted items passed their own saved-cutoff and scheduled tip checks. The worker wrote an initial evaluation receipt with all 27 awaiting verified outcomes. The genuine postgame outcomes were still pending at the operating check. The original condition probabilities and report remain stored under analysis `67aca3499a034dec8fe09f884c0976aa`.

## Persistence and postgame evaluation

Research records live under a dedicated Phase 5 environment and preserve timestamps, model and instruction versions, scope, inputs, tool requests/results, accepted and rejected claims, and original Markdown, text and JSON. Completed reports are immutable. A run interrupted by process loss releases its worker lease, retains its checkpoints and can be reopened as incomplete. Cancellation stops after the next safe model or computation boundary.

The ordinary report worker settles the saved conditions and expectations from committed, verified box revisions. It handles played and nonparticipating players, team scores, pushes, voids, staged joint results and later box corrections. Where verified, it also grades saved minutes and play-by-play opportunity expectations. The original forecast's score is independent of the accuracy of the explanation. A report completed after the relevant scheduled or verified actual start cannot be registered as a pregame forecast. A later verified early start can void a prior receipt. Synthetic tests exercised partial joint settlement, changed box revisions, delayed derived totals and early-tip exclusion. A separate historical replay used verified boxes from two real games and graded 20 exact statistical conditions and 43 measurable expectations in an isolated archive. The replay recorded 10 wins and 10 losses and made no production writes, inference calls, or external requests.

## Collection, learning and operations

When essential inputs are stale, the manually started job can post one bounded request to the existing collector. Requests are coalesced and cooldown-limited. The worker waits for scheduling headroom and routes optional collection through its existing shared budget and cache. Analysts have no provider access. Every documented model benchmark and the genuine Quick publication issued zero external basketball requests. The setup downloaded the 1.9 GB Qwen model once. The estimated recurring LLM API cost is **$0**, with local electricity and existing hardware costs unmetered.

The normal engine stayed active while benchmarking. It was switched once to the Phase 5 code at **4:01:15 p.m.** and finished startup recovery at **4:02:22 p.m.**, finding zero missing finals. It retained Economy mode and the ordinary 4:55 p.m. final forecast window. The dashboard health endpoint passed. App tests reopened the genuine report and all three export controls with outbound HTTP blocked. The original production prediction, slate and evaluation hashes matched across the restart. The engine's separate Dec. 13 usage ledger recorded 55 transports, 48 successful, through the operating check. This includes ordinary collection and the shared startup refresh. Budgeted paid credits were zero.

At the Phase 5 checkpoint, all six Dec. 13 games had a slate snapshot. Phase 4.6 had saved **552** new count-distribution predictions across **two** games with official final-window snapshots, each paired with its recorded baseline. The new count predictions were awaiting verified boxes. Across the audited ledger the minutes challenger had 257 official player-snapshot projections across ten games, with 177 scored and MAE 4.27 minutes. The opportunity challenger had 188 official conditions and 86 matched scored. The joint ledger held 252 saved combinations with 218 exact-condition scores. The adaptive registry reported 125 registered candidates and zero active adaptive deployments.

The complete regression suite passed with 399 tests passed and three skipped, up from 362 passed and three skipped at the Phase 4.6 checkpoint. The 37 added tests cover model transport and unavailable handling, manual execution, duplicate locking, cancellation, interrupted runs, role schemas and tool scope, shared evidence, unsupported claims, candidate screening, persistence, timing, outcome revisions, refresh limits, archive reopening and engine independence. The run reported one existing macOS joblib warning about physical core discovery and fell back to logical cores. Mock responses are used for deterministic tests. The local inference runs above were separate integration checks on real basketball data.

## Current limits

Opponent style and player-role evidence depend on observed sample size and source coverage. Verified current-season individual defensive assignments and starting-lineup receipts can be unavailable. The report preserves these gaps and distinguishes projected rotation and play-by-play exposure from confirmed facts. Experimental team and joint probabilities retain paper-research status. The optional stale-data refresh was exercised in regression tests. The measured on-device runs used already collected data with refresh disabled to avoid duplicate requests. The initial memory implementation retrieves scoped evidence from saved records. Multi-round debate, individual analyst memory, and evidence-based collective learning are outside this phase.

## Setup and exact commands

Use the existing local Ollama process. The dashboard and independent service retain their normal commands.

```sh
ollama list
ollama pull qwen2.5:3b
.venv/bin/python -m src.phase42 start
.venv/bin/python -m src.phase42 status
.venv/bin/python -m src.phase5 run --mode deep --model qwen2.5:3b
.venv/bin/python -m src.phase5 --archive-root /tmp/courtpredict-ai-check run --mode maximum --no-refresh
.venv/bin/python -m src.phase5 history
.venv/bin/python -m src.phase5 show 67aca3499a034dec8fe09f884c0976aa --format markdown
.venv/bin/python -m src.phase5 show 67aca3499a034dec8fe09f884c0976aa --format json
.venv/bin/python -m pytest -q
```

`phase5.toml` controls the loopback endpoint, preferred model, inference timeout, per-mode response token limits, keep-alive and optional refresh wait. Separate `serve` and `dashboard` commands work with the same single worker. `--archive-root` keeps a demonstration separate from production forecast registration. See the [machine-readable measurements](results/phase5-benchmarks.json).
