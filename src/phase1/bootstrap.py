"""Read the frozen academic data and the existing operational cache as seed history."""
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from src.nba_data import CACHE, abbreviation, operational_history, snapshots
from src.phase1.storage import timestamp
from src.phase1.validation import TEAM_IDS
from src.preprocess import PROCESSED, STATS

EASTERN = "America/New_York"


def _metadata(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _read_verified(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Seed digest does not match its manifest for {path}")
    return pd.read_parquet(path)


def seed(now, base_path=PROCESSED, cache=CACHE):
    raw = base_path.parent.parent / "raw"
    manifest = _metadata(raw / "manifest.json")
    raw_files = [raw / f"game_logs_{season}.parquet" for season in manifest]
    if manifest and all(path.is_file() for path in raw_files):
        base = pd.concat([_read_verified(path, meta["sha256"])
                          for path, meta in zip(raw_files, manifest.values())], ignore_index=True)
    else:
        base = pd.read_parquet(base_path)
    legacy_schedule, legacy_rosters = snapshots(cache)
    archive = _metadata(cache / "archive.json")
    huggingface = _metadata(cache / "huggingface.json")
    for name, meta in (("archive", archive), ("huggingface", huggingface)):
        path = cache / f"{name}.parquet"
        if path.exists() and meta.get("sha256") != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Seed digest does not match its manifest for {path}")
    data = operational_history(base, legacy_schedule, legacy_rosters, now, cache)
    data = data.drop(columns=[col for col in data.columns if col.startswith("target_")])
    data["team"] = data.team.map(abbreviation)
    data["opponent"] = data.opponent.map(abbreviation)
    data["team_id"] = data.team.map(TEAM_IDS).astype(int)
    data["opponent_id"] = data.opponent.map(TEAM_IDS).astype(int)
    data["home"] = data.home.astype(bool)
    data["game_date"] = pd.to_datetime(data.game_date).dt.strftime("%Y-%m-%d")
    data["played"] = True
    data["started"] = None
    data["revision"] = "seed"
    legacy_games = {}
    for game in legacy_schedule:
        tip = timestamp(game["tipoff"])
        legacy_games[game["game_id"]] = dict(
            game_id=game["game_id"], season=f"20{game['game_id'][3:5]}-{(int(game['game_id'][3:5]) + 1) % 100:02d}",
            game_date=tip.tz_convert(EASTERN).date().isoformat(), tipoff_at=tip.isoformat(),
            event_time=tip.isoformat(), completed_at=None, published_at=None, retrieved_at=game["fetched_at"],
            source="https://www.nba.com/teams", venue_name=game["arena"],
            status="final" if game["status"] == 3 and not game["inactive"] else
                   "postponed" if game["inactive"] else "in_progress" if game["status"] == 2 else "scheduled",
            home_team_id=game["home"]["id"], away_team_id=game["away"]["id"],
            home_team=game["home"]["code"], away_team=game["away"]["code"],
            home_score=game["home"]["score"] if game["status"] == 3 else None,
            away_score=game["away"]["score"] if game["status"] == 3 else None,
        )
    source = data.season.map({season: row["url"] for season, row in manifest.items()})
    retrieved = data.season.map({season: timestamp(row["downloaded_at"]).isoformat()
                                 for season, row in manifest.items()})
    archive_rows = data.source.eq("nba_stats_public_archive")
    data.loc[archive_rows, "source"] = archive.get("source", str(cache / "archive.parquet"))
    operational = data.season.isin({row["season"] for row in legacy_games.values()})
    data["source"] = source.fillna(huggingface.get("source", str(base_path))).where(~archive_rows, data.source)
    data["retrieved_at"] = retrieved.fillna(now.isoformat())
    if huggingface.get("fetched_at"):
        data.loc[operational & ~archive_rows, "retrieved_at"] = huggingface["fetched_at"]
    if archive.get("fetched_at"):
        data.loc[archive_rows, "retrieved_at"] = archive["fetched_at"]
    # Historic publication time is unknown. Event is date-granular for most seed games.
    data["event_time"] = data.game_id.map({key: row["event_time"] for key, row in legacy_games.items()})
    data["observed_at"] = None
    home = data.loc[data.home].drop_duplicates("game_id")
    for row in home.itertuples(index=False):
        legacy_games.setdefault(row.game_id, dict(
            game_id=row.game_id, season=row.season, game_date=row.game_date, status="final",
            home_team_id=row.team_id, away_team_id=row.opponent_id, home_team=row.team, away_team=row.opponent,
            source=row.source, retrieved_at=row.retrieved_at, schedule_inferred=True,
        ))
    orientations = ["game_id", "game_date", "season", "team_id", "opponent_id", "team", "opponent", "home"]
    team_data = data.groupby(orientations, as_index=False).agg(
        {**{stat: "sum" for stat in STATS}, "source": "first", "retrieved_at": "max"})
    team_data["team_stats_source"] = "player_sum_estimate"
    team_data["revision"] = "seed"
    versions = data.drop_duplicates("game_id")[["game_id", "revision", "retrieved_at"]].copy()
    versions["reason"] = "seed"
    roster_rows = [
        dict(player_id=row["player_id"], player_name=row["player"], team_id=snapshot["team_id"],
             snapshot_id=f"{snapshot['team_id']}:{snapshot['fetched_at']}",
             retrieved_at=snapshot["fetched_at"], source=snapshot["source"])
        for snapshot in legacy_rosters.values() for row in snapshot["roster"]
    ]
    for pct, made, attempted in (("fg_pct", "fgm", "fga"), ("fg3_pct", "fg3m", "fg3a"), ("ft_pct", "ftm", "fta")):
        for frame in (data, team_data):
            frame[pct] = frame[made] / frame[attempted].where(frame[attempted].gt(0))
    for frame in (data, team_data):
        frame["efg_pct"] = (frame.fgm + .5 * frame.fg3m) / frame.fga.where(frame.fga.gt(0))
        attempts = 2 * (frame.fga + .44 * frame.fta)
        frame["ts_pct"] = frame.pts / attempts.where(attempts.gt(0))
        frame["derived_shooting_fields"] = "fg_pct,fg3_pct,ft_pct,efg_pct,ts_pct"
    for field, fields in (("pts_reb", ["pts", "reb"]), ("pts_ast", ["pts", "ast"]),
                          ("reb_ast", ["reb", "ast"]), ("pts_reb_ast", ["pts", "reb", "ast"])):
        data[field] = data[fields].sum(axis=1, min_count=len(fields))
    categories = data[["pts", "reb", "ast", "stl", "blk"]].ge(10).sum(axis=1)
    data["double_double"], data["triple_double"] = categories.ge(2), categories.ge(3)
    return dict(players=data, teams=team_data, games=pd.DataFrame(legacy_games.values()),
                box_versions=versions, rosters=pd.DataFrame(roster_rows))
