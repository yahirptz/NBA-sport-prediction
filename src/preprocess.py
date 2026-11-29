"""Validate and clean the source player-game records."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.download_data import RAW, SEASONS

PROCESSED = Path("data/processed/games.parquet")
TARGETS = {"pts": 20, "reb": 5, "ast": 3}
STATS = ("minutes pts reb ast fgm fga fg3m fg3a ftm fta oreb dreb stl blk tov pf plus_minus").split()
KEY = ["player_id", "game_id"]
IDENTITY = ["game_id", "game_date", "season", "player_id", "player_name", "team", "opponent", "home"]


def clean(raw):
    missing = set(IDENTITY + STATS) - set(raw)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    summary = {"raw_rows": len(raw), "raw_types": raw.dtypes.astype(str).to_dict(),
               "missing_by_column": raw.isna().sum().to_dict()}
    # Only identical records can be removed automatically.
    data = raw.drop_duplicates().copy()
    summary["duplicates_removed"] = len(raw) - len(data)
    data["game_date"] = pd.to_datetime(data.game_date, errors="coerce").dt.normalize()
    data[STATS] = data[STATS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    for col in ["team", "opponent"]:
        data[col] = data[col].astype("string").str.strip().str.upper()
    data["home"] = data.home.astype("string").str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
    reasons = pd.DataFrame({
        "missing_identity_or_outcome": data[IDENTITY + list(TARGETS) + ["minutes"]].isna().any(axis=1),
        "nonparticipation_or_invalid_minutes": data.minutes.le(0),
        "negative_counts": data[[col for col in STATS if col != "plus_minus"]].lt(0).any(axis=1),
        "invalid_matchup": data.team.eq(data.opponent) | data.team.eq("") | data.opponent.eq(""),
    }).fillna(False)
    summary["invalid_flags"] = reasons.sum().to_dict()
    data = data.loc[~reasons.any(axis=1)].sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    if data.duplicated(KEY).any() or data.duplicated(["player_id", "game_date"]).any():
        raise ValueError("Conflicting player-game or same-day player records require review")
    for stat, threshold in TARGETS.items():
        data[f"target_{stat}"] = data[stat].ge(threshold).astype("int8")
    summary.update(rows=len(data), rows_removed=len(raw)-len(data), players=data.player_id.nunique(),
                   games=data.game_id.nunique(), seasons=sorted(data.season.unique()),
                   target_positives={stat: int(data[f"target_{stat}"].sum()) for stat in TARGETS})
    return data, summary


def splits(data):
    parts = [data.loc[data.season.isin(seasons)] for seasons in [SEASONS[:3], SEASONS[3:4], SEASONS[4:]]]
    if set(data.season) != set(SEASONS) or any(part.empty for part in parts):
        raise ValueError("Expected all five research seasons")
    for earlier, later in zip(parts, parts[1:]):
        if earlier.game_date.max() >= later.game_date.min():
            raise ValueError("Season dates overlap")
    return parts


def preprocess():
    frames = []
    for season in SEASONS:
        frame = pd.read_parquet(RAW / f"game_logs_{season}.parquet")
        if set(frame.season) != {season} or not frame.game_date.dt.year.isin(
            [int(season[:4]), int(season[:4])+1]
        ).all():
            raise ValueError(f"Unexpected season labels or dates in {season}")
        frames.append(frame)
    data, summary = clean(pd.concat(frames, ignore_index=True))
    parts = splits(data)
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(PROCESSED, index=False)
    tables = Path("results/tables")
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    rows = []
    for name, part in zip(["train", "validation", "test"], parts):
        for season, group in part.groupby("season"):
            for stat in TARGETS:
                positives = group[f"target_{stat}"].sum()
                rows.append(dict(split=name, season=season, target=stat, rows=len(group),
                                 games=group.game_id.nunique(), first=group.game_date.min(),
                                 last=group.game_date.max(), positives=positives,
                                 negatives=len(group)-positives, proportion=positives/len(group)))
    pd.DataFrame(rows).to_csv(tables / "class_distribution.csv", index=False)
    pd.DataFrame([{"split": name, "target": stat, "rows": len(part),
                   "positives": int(part[f"target_{stat}"].sum()),
                   "negatives": int((1-part[f"target_{stat}"]).sum()),
                   "proportion": part[f"target_{stat}"].mean()}
                  for name, part in zip(["train", "validation", "test"], parts)
                  for stat in TARGETS]).to_csv(tables / "split_distribution.csv", index=False)
    print(f"Preprocessed {len(data):,} rows. Split sizes: {[len(part) for part in parts]}", flush=True)
