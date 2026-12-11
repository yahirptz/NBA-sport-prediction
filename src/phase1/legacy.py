"""Give the frozen upcoming-game models updated inputs in their existing schema."""
import pandas as pd

from src.nba_data import CENTRAL
from src.phase1.pipeline import current_rosters, regular_history, rows
from src.phase1.storage import latest, latest_box, timestamp
from src.preprocess import IDENTITY, STATS, TARGETS


def merge_phase1(view, schedule, rosters, history):
    """Overlay usable Phase 1 snapshots while retaining the legacy cache fallback."""
    phase_games = latest(view.read("games"), ["game_id"])
    if phase_games.empty:
        return schedule, rosters, history
    operational_seasons = set(phase_games.loc[phase_games.tipoff_at.notna(), "season"])
    if not operational_seasons:
        return schedule, rosters, history
    season = max(operational_seasons)
    game_map = {game["game_id"]: game for game in schedule}
    schedule_check = latest(view.read("schedule_checks"), ["season"])
    current_check = (schedule_check.loc[schedule_check.season.eq(season), "retrieved_at"].max()
                     if not schedule_check.empty else None)
    for row in rows(phase_games.loc[phase_games.season.eq(season)]):
        if not row.get("tipoff_at"):
            continue
        game_id, status = row["game_id"], row["status"]
        existing = game_map.get(game_id)
        fetched = current_check if isinstance(current_check, str) else row["retrieved_at"]
        if existing and ((status != "final" and existing["status"] == 3) or
                         (status != "final" and timestamp(existing["fetched_at"]) > timestamp(fetched))):
            continue
        game = dict(game_id=game_id, season=season, tipoff=row["tipoff_at"], date=timestamp(row["tipoff_at"]).tz_convert(CENTRAL).date().isoformat(),
                    status={"scheduled": 1, "in_progress": 2, "final": 3}.get(status, 1),
                    status_text=row.get("status_text") or status, inactive=status in {"postponed", "canceled", "unknown"},
                    arena=row.get("venue_name") or (existing or {}).get("arena", ""), fetched_at=fetched)
        game.update({field: row[field] for field in ("game_type", "regular_season", "neutral_site")
                     if row.get(field) is not None})
        for side in ("home", "away"):
            name = ((existing or {}).get(side, {}).get("name")
                    if (existing or {}).get(side, {}).get("id") == row[f"{side}_team_id"] else None)
            game[side] = dict(id=row[f"{side}_team_id"], code=row[f"{side}_team"], name=name or row[f"{side}_team"],
                              score=row.get(f"{side}_score"))
        game_map[game_id] = game
    extended_rosters = dict(rosters)
    roster_rows = current_rosters(view.read("rosters"))
    if not roster_rows.empty:
        for team, group in roster_rows.groupby("team_id"):
            group = group.sort_values("player_name")
            last = group.retrieved_at.max()
            existing = rosters.get(team)
            # Archived rosters are day-granular. Do not displace a newer official cache with an older roster day.
            if existing and (timestamp(last) < timestamp(existing["fetched_at"]) or
                             ("as_of_date" in group and group.as_of_date.notna().any() and
                              timestamp(existing["fetched_at"]).tz_convert(CENTRAL).date().isoformat() > group.as_of_date.max())):
                continue
            extended_rosters[team] = dict(
                fetched_at=last, source=group.source.iloc[0], provider_label="Phase 1 roster snapshot",
                roster=[dict(player_id=row.player_id, player=row.player_name) for row in group.itertuples()],
            )
    history = regular_history(history)
    records = regular_history(latest_box(view, "players"))
    if records.empty:
        return sorted(game_map.values(), key=lambda game: game["tipoff"]), extended_rosters, history
    # Limit the bridge to the current operational season plus verified historic
    # replacements. Existing historical backtest data are read separately.
    records = records.loc[records.revision.ne("seed") & records.played.eq(True) & records.minutes.gt(0)].copy()
    if records.empty:
        return sorted(game_map.values(), key=lambda game: game["tipoff"]), extended_rosters, history
    dates = {key: game["date"] for key, game in game_map.items()}
    records["game_date"] = pd.to_datetime(records.game_id.map(dates).fillna(records.game_date))
    records = records[IDENTITY + STATS + ["source"]]
    records["home"] = records.home.astype(int)
    for stat, threshold in TARGETS.items():
        records[f"target_{stat}"] = records[stat].ge(threshold).astype("int8")
    latest_history = pd.concat([history.loc[~history.game_id.isin(records.game_id)], records], ignore_index=True)
    latest_history = latest_history.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    return sorted(game_map.values(), key=lambda game: game["tipoff"]), extended_rosters, latest_history
