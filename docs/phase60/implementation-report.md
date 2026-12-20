# CourtPredict V6.0

## Intelligent import

Quick Add has three entry methods for sports slips. Type selections, upload screenshots from the same ticket, or use **Import from Link**. An import prepares an editable draft. Saving a wager requires confirming the selections and entering the original purchase terms.

**Polymarket US.** The importer reads the public data embedded in combo pages, including selections grouped into collapsed sections. It preserves sport, market, participant, and scheduling details when the page supplies them. The preview displays the current shared multiplier and gives the original stake, odds, and potential payout separate fields. Individual combo legs can be graded, and the actual platform return is recorded through **Settle Bet**. [Public example tested](https://polymarket.us/combos/3zbY1UODZL60CXBZwoyl)

**Other platforms.** A DraftKings Social link can import when the anonymous response includes a readable shared slip. Two real DraftKings examples returned private-post pages with empty tickets. A public FanDuel example pointed to an app-only add-to-slip route and returned HTTP 403 during verification. Use screenshots or typed entry for private, expired, app-only, or unsupported links.

**Screenshots.** Select one to eight images, up to 32 MB total. Local OCR extracts visible selections and labeled terms. The preview merges overlapping selections and compares the recognized count with the slip's stated count when present. It asks for confirmation when the count differs or the evidence needs review. A recognizable Yes/No position can open the share-entry form with extracted fields filled in.

## Settlement and persistence

- **Check Results** checks one slip. **Check All Pending** checks unsettled sports slips. The existing background worker continues checking supported completed events. NBA results come from the existing locally verified NBA feed. NFL, college football, soccer, and ATP/WTA tennis use the existing public ESPN feeds and cache.
- Cards show the verified score or actual player statistic alongside the original selection when available. Ambiguous events, missing player statistics, unsupported markets, or unverified payout rules can be reviewed manually. A confirmed manual financial return takes priority over automatic grading.
- The schema migration adds source fingerprints for duplicate detection. The original wager, payment, calendar, and transaction rows remain intact. Link aliases and previously attached screenshots stay linked to the same saved wager after a restart. Date attribution still uses the last scheduled event by default, with an optional settlement-date view.
- The existing statistical models, AI analyst memory, and research archives remain in their current stores.

## Measured verification

- The live Polymarket example returned HTTP 200 in one GET and yielded 268,814 bytes. The adapter recovered all 12 selections. Eight were NFL and four were NBA. The page contained seven moneylines, three spreads, and two game totals scheduled from noon through 5 p.m. Central on December 20, 2026. It showed a **90.909090909×** current multiplier and exposed no purchase terms. [Public example tested](https://polymarket.us/combos/3zbY1UODZL60CXBZwoyl)
- Replaying that public response through the application review recovered all 12 legs. A fictional $20 stake, +350 odds, and $92.50 potential return stayed separate from the displayed multiplier. The first replay used one transport call. Reopening the same canonical link with a query variant used zero calls.
- A separate desktop Chrome run saved a 12-leg fixture, displayed 12 grades after checking the cached results, and rejected the duplicate link. A single fictional $150 manual return on a $20 stake persisted through a full Streamlit restart. The event calendar showed **+$130 on December 19**, while settlement view put it on **December 20**. The bankroll reconciled.
- In Chrome, two synthetic screenshots with three of four stated selections reached review in **3.82 seconds** using Apple Vision. The review merged the overlap and required explicit confirmation. A reupload of one saved image was rejected before OCR in **0.64 seconds**. A synthetic Yes/No receipt with a clearly printed $0.64 entry price yielded the correct share amount, entry price, and fee-inclusive cost in **1.81 seconds**.
- Automated tests cover overlapping screenshots, a missing selection count, duplicate fingerprints across restarts, conflicting receipt prices, automatic and manual returns, per-slip result checks, and the December 19 after-midnight calendar case.
- The full suite finished with **569 passed and 4 skipped**. The native Apple Vision test was skipped inside the tool sandbox and exercised separately outside it. Before rollout, a private SQLite copy passed integrity checks. After migration, all 20 original wagers and all previous SQLite rows matched that copy. The live bankroll reconciled.

## API usage and limits

- A fresh public share check makes at most one network request. Successful results are cached locally for 24 hours. Unsupported or unavailable responses eligible for caching are held for 30 minutes. When provided by the server, ETag or Last-Modified validators support a conditional refresh. App-only FanDuel share links use zero application requests.
- The public sports adapter keeps its limit of four ESPN feed requests per verification pass and shares cached results by event. A production pass may separately retrieve up to three uncached portraits or logos. Explicit checks reuse already verified finals. Background refreshes still allow corrections during the existing correction window. Cached NBA checks and screenshot OCR use local data.
- The tracker supports up to 30 selections per slip. OCR quality depends on image legibility. Apple Vision misread a small cent sign in one test, leaving the price field for manual review. Repeated captures match by exact image hashes or a reliably read platform and ticket ID. A different crop with no readable ticket ID may need manual duplicate review.
- Public page structures and available player statistics vary by provider. A missing or unverified value remains open for review. The implementation uses public data and local OCR.

## Desktop and mobile

The screenshots use a test tracker and fictional purchase amounts.

- [Desktop review, 1440 × 2280](desktop.png)
- [Mobile slip, 390 × 1010](mobile.png)
