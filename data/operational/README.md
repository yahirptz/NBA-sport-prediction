# CourtPredict operational cache

- `teams/*.json` contains normalized public NBA.com team-page snapshots. Each file records its source and UTC retrieval timestamp, current roster by NBA player ID, and regular-season schedule.
- `huggingface.parquet` is the original operational 2026–27 season file. `archive.parquet` is the original supplemental NBA Stats archive file. The adjacent JSON documents record source URLs, fetch timestamps, and SHA-256 digests. The archive can include other game types. The app uses only missing regular-season games marked final by the NBA and verifies their team totals.
- `logos/*.svg` contains NBA team marks from the NBA CDN, identified by NBA team ID. Their local copies support offline matchup cards.
- `forecasts.sqlite3` is created locally when a pregame forecast is saved. It contains append-only forecasts, independent of the cache refresh and original research.

The initial cache was retrieved November 29, 2026. At that time there were 1,226 regular-season schedule entries with defined teams and tipoff times, all 30 team rosters, and 6,368 verified 2026–27 player appearances in 286 games through November 28. Of those appearances, 6,301 came from Hugging Face and 67 came from three archive games. Seven November 30 schedule entries matched the official daily NBA schedule.

Refresh from the dashboard or run `python -m src.nba_data` from the project root. Each successful retrieval replaces its own cached source. A network or validation failure retains the previous snapshot. The original five-season research inputs and artifacts are stored outside this cache.
