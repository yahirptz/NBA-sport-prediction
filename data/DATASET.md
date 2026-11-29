# NBA player game logs

Downloaded November 29, 2026, from the [original Hugging Face dataset](https://huggingface.co/datasets/cbratkovics/nba-game-logs). The five original Parquet files are in `data/raw/`. The downloader uses revision `6f4c8e886baf87b0f913bd8fa901e0c31d9188be`. The [manifest](raw/manifest.json) records each source URL, acquisition timestamp, and SHA-256 digest. All five current revision files were verified against the local bytes. No alternate source or simulated records entered the research data.

- 2021–22 had 25,826 appearances in 1,230 games, October 19 to April 10.
- 2022–23 had 25,687 appearances in 1,230 games, October 18 to April 9.
- 2023–24 had 26,095 appearances in 1,230 games, October 24 to April 14.
- 2024–25 had 26,158 appearances in 1,223 games, October 22 to April 13.
- 2025–26 had 26,648 appearances in 1,230 games, October 21 to April 12.

The 130,414 original observations represent 1,027 unique players and 6,143 games. The audit found zero raw missing values, exact duplicates, conflicting player-game keys, same-date records for a single player, or invalid rows. All observations were retained. The source reports seven 2024–25 games missing after postponements. It excludes DNP, preseason, play-in, playoffs, All-Star games, and the NBA Cup final. Regular-season Cup games are included. There is no game-type field because these files contain regular-season games only. Predictions therefore estimate performance conditional on participating.

## Columns and types

- Strings: `game_id` (keeps leading zeros), `season`, `player_name`, `team`, `opponent`, `source`.
- Integer: `player_id`, `pts`, `reb`, `ast`, `fgm`, `fga`, `fg3m`, `fg3a`, `ftm`, `fta`, `oreb`, `dreb`, `stl`, `blk`, `tov`, `pf`, `plus_minus`.
- Datetime: `game_date` is the game calendar date.
- Boolean: `home` records venue. It is converted to 1 for home and 0 for away.
- Floating point: `minutes` is playing time.

The identifying key is `(player_id, game_id)`. Team abbreviations follow the source and are trimmed and uppercased. The code removes only exact duplicates automatically and rejects conflicting keys for review. It normalizes dates, converts box-score fields to numeric, and flags missing required fields, nonpositive minutes, negative counting statistics, and invalid matchups. Optional missing box-score values remain missing and can propagate to derived history. There were no such source gaps in this snapshot. Zero field-goal attempts produce an undefined shooting percentage. Training-only preprocessing handles missing history.

Player history follows the same player identifier through trades. Recent windows carry across seasons, and expanding season statistics reset when the season key changes. Rest measures calendar days between recorded appearances minus one. It can include time away from the team and the offseason. Results are limited by historical roster and box-score coverage.

See [dataset audit](../results/tables/dataset_summary.json) and [season class counts](../results/tables/class_distribution.csv). Upstream provenance and usage terms are described in the [source card](https://huggingface.co/datasets/cbratkovics/nba-game-logs).
