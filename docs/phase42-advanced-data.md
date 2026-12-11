# Phase 4.2 advanced basketball data

The local store has validated 2025–26 regular-season data from October 21, 2025 through April 12, 2026. The GitHub archive publishes three relevant datasets under Apache 2.0 and provides checksums for its release assets. CourtPredict verifies those checksums before importing the 2025–26 files. [Archive and license](https://github.com/jsierrahoopshype/nba-data-archive/blob/main/README.md) · [Source field definitions](https://github.com/shufinskiy/nba_data/blob/main/description_fields.md)

- Shot locations cover 219,160 attempts in 1,230 games. Every stored attempt in this import has coordinates in rim-relative feet. The importer checks game dates, shooter and team identities, valid clocks, and team attempts against verified final box scores.
- Play-by-play covers 588,785 events in 1,229 games. The importer rejected game `0022500232` because the source final score differed from the verified box score.
- Observed defender pairings cover 240,839 rows across 1,230 games. These records describe historical source-attributed possessions and attempts. The player profile uses a minimum of 15 matchup possessions.
- Historical rotations cover 37,505 five-player stints from 1,159 games, including 37,245 stints with positive game-clock duration. Reconstruction uses verified starters, identities in substitutions, on-court actions, and a unique match with official player minutes within 35 seconds per player. Both teams' points reconcile to final box scores. Another 70 games with verified play-by-play had conflicting lineup evidence and have recorded reasons.

The mirror download used three free HTTPS assets totaling 15,944,452 compressed bytes. The official NBA CDN play-by-play endpoint returned HTTP 403 in the access probe. Automatic live advanced collection defaults to off. The optional live collector uses existing request controls and records unavailability. The archive budget allows 12 requests per day and 72 per month with zero paid credits. Storage includes retrieval timestamps and source revisions. Published timestamps remain empty when the source did not provide them.

## Local operation

Run these from the project directory with the virtual environment active.

```bash
python -m src.phase42 advanced-status
python -m src.phase42 backfill 2025-26
python -m src.phase42 backfill 2025-26 --kind shots --limit-games 10
python -m src.phase42 backfill 2025-26 --kind shots --asset shots=/path/to/shotdetail_2025.tar.xz
python -m src.phase42 lineups
```

The status command reads existing coverage without updating the store. Backfill adds new validated games through the same writer lock as box-score collection. The dashboard reuses stored data for court views and team lineups. The `lineups` command materializes historical stints after a new event import, skipping event and box revisions already processed.

## Evidence used by profiles and models

Court profiles compare shot frequency and efficiency for a player's offense and for shots allowed by an opponent. Zone efficiency is adjusted toward the league rate for the same zone when sample sizes are small. Team efficiency uses paired team box scores and labels possession estimates. The rotation view reports historical minutes, points, points allowed, and plus/minus. The lineup checks retain the play-by-play and box revisions, actual evidence availability, and computation date. Historical verified rotation data is separate from a future confirmed starting lineup.

The archived event descriptions include foul, assist, steal, and block references. Structured actor and possession fields are available only when the verified source supplies them. The verified sources leave player tracking, referee assignments and trends, contested-shot measurements, confirmed future defenders, and exact lineup-level possession ratings unavailable. Estimates and inferred player roles carry their source and sample where displayed.

The shot and matchup archives were ingested in December 2026. Their retrieval timestamps control access in production point-in-time queries. The historical ablation uses prior game dates to test the retrospective value of the zone features and reports this availability limitation explicitly.
