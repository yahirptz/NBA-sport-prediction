"""Validate cached published player stints against complete local final boxes."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd

from src.phase1.http import Collector
from src.phase1.sources import ARCHIVE_URL, source_metadata
from src.phase1.storage import job_lock, latest, latest_box
from src.phase1.validation import game_type_for_id
from src.phase42.advanced import MAX_ARCHIVE_BYTES
from src.phase42.court import _known_before

PLAYER_ROTATIONS = "advanced_player_rotations"
ROTATION_CHECKS = "advanced_player_rotation_checks"
COLUMNS = ("season", "game_id", "team_id", "player_id", "period", "in_time", "out_time", "pts",
           "plus_minus", "matches_box_score")


def validate_player_rotations(stints, game, box, tolerance_seconds=6):
    """Require supported participants, reconciled box stats and five players per side."""
    if not stints["matches_box_score"].eq(True).all():
        raise ValueError("Publisher did not verify the rotation against its box score")
    rows = stints.drop(columns=["matches_box_score", "season", "game_id"]).copy()
    identifiers = ("team_id", "player_id", "period", "pts", "plus_minus")
    rows[list(identifiers)] = rows[list(identifiers)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(rows.to_numpy(dtype=float)).all() or not rows[list(identifiers)].mod(1).eq(0).all().all():
        raise ValueError("Published rotation contains incomplete or invalid numeric fields")
    rows = rows.astype(dict.fromkeys(identifiers, int))
    active = box.loc[box["played"].eq(True)].set_index("player_id")
    both_teams = {int(game["home_team_id"]), int(game["away_team_id"])}
    if (not active.index.is_unique or set(rows["team_id"]) != both_teams
            or not rows["team_id"].eq(rows["player_id"].map(active["team_id"])).all()):
        raise ValueError("Published rotations disagree with verified player and team identities")
    durations = active["game_minutes"].dropna().unique()
    if len(durations) != 1 or not np.isfinite(durations[0]) or durations[0] < 48:
        raise ValueError("Verified game duration is unavailable")
    duration = float(durations[0]) * 60
    period_start = 720 * (rows["period"] - 1).clip(upper=4) + 300 * (rows["period"] - 5).clip(lower=0)
    period_finish = period_start + np.where(rows["period"].le(4), 720, 300)
    if (not rows["period"].ge(1).all() or not rows["in_time"].ge(period_start).all()
            or not rows["in_time"].le(period_finish).all() or not rows["out_time"].between(0, duration).all()
            or not rows["out_time"].ge(rows["in_time"]).all() or not rows["pts"].ge(0).all()
            or rows.duplicated(["player_id", "in_time", "out_time"]).any()):
        raise ValueError("Published rotations contain an invalid stint clock or score")
    rows["duration_seconds"] = rows["out_time"] - rows["in_time"]
    sums = rows.groupby("player_id")[["duration_seconds", "pts", "plus_minus"]].sum().reindex(active.index, fill_value=0)
    if (active[["minutes", "pts"]].isna().any().any() or not sums["pts"].eq(active["pts"]).all()
            or (sums["duration_seconds"] - 60 * active["minutes"]).abs().gt(tolerance_seconds + 1e-8).any()):
        raise ValueError("Published playing time or points disagree with the verified final player box")
    verified_plus_minus = active["plus_minus"].dropna()
    if not sums.loc[verified_plus_minus.index, "plus_minus"].eq(verified_plus_minus).all():
        raise ValueError("Published plus-minus disagrees with the verified final player box")
    edges = np.unique(rows[["in_time", "out_time"]].to_numpy())
    if edges[0] != 0 or edges[-1] != duration:
        raise ValueError("Published rotations do not cover the complete game clock")
    for team_id in both_teams:
        team = rows.loc[rows["team_id"].eq(team_id)]
        on_court = (team["in_time"].to_numpy()[:, None] <= edges[:-1]) & (team["out_time"].to_numpy()[:, None] >= edges[1:])
        player = team["player_id"].to_numpy()
        unique = {pid: on_court[player == pid].any(axis=0) for pid in np.unique(player)}
        if not (np.sum(on_court, axis=0) == 5).all() or not (np.sum(list(unique.values()), axis=0) == 5).all():
            raise ValueError("Published rotations do not maintain five distinct players per side")
    return rows


def import_published_rotations(store, season, cache_root):
    """Append verified observed stints from a cached publisher response without any network work."""
    if not game_type_for_id(f"002{str(season)[2:4]}00001", season):
        raise ValueError("Season must be formatted YYYY-YY")
    end_year = int(season[:4]) + 1
    url = ARCHIVE_URL.format(dataset="game_rotations", end_year=end_year)
    response = Collector.read_cached(cache_root, url)
    if response is None:
        raise ValueError("No intact published rotation response exists in the requested cache")
    if len(response.content) > MAX_ARCHIVE_BYTES:
        raise ValueError("Published player rotations exceed the season file size limit")
    data = pd.read_parquet(BytesIO(response.content), columns=list(COLUMNS))
    meta = source_metadata(response, response.collected_at) | {"source": url}
    with job_lock(store.root):
        view = store.view()
        games = latest(view.read("games"), ["game_id"])
        players = latest_box(view, "players")
        if games.empty or players.empty:
            return {"games_checked": 0, "games_verified": 0, "player_stints": 0, "rejected": {}}
        selected = games.loc[games["status"].eq("final") & games["season"].eq(season)]
        known = selected.set_index("game_id").to_dict("index")
        boxes = {gid: block for gid, block in players.loc[players["game_id"].isin(known)].groupby("game_id")}
        previous = view.read(ROTATION_CHECKS)
        prior = set(zip(previous["game_id"], previous["revision"], strict=True)) if not previous.empty else set()
        accepted, checks, rejected = [], [], {}
        for gid, stints in data.loc[data["game_id"].isin(boxes)].groupby("game_id"):
            box, game = boxes[gid], known[gid]
            box_revision = box["revision"].iloc[0]
            rows = stints.sort_values(["team_id", "player_id", "in_time", "out_time"])
            digest = sha256((str(box_revision) + rows.to_json(orient="records", double_precision=15)).encode()).hexdigest()
            if (gid, digest) in prior:
                continue
            context = meta | {"game_id": gid, "game_date": game["game_date"], "season": season,
                              "completed_at": game.get("completed_at"), "revision": digest, "box_revision": box_revision}
            box_seen = pd.to_datetime(box["retrieved_at"], utc=True, format="mixed", errors="coerce").max()
            if pd.notna(box_seen):
                context["box_retrieved_at"] = box_seen.isoformat()
            try:
                if game_type_for_id(gid, season) is None or not stints["season"].eq(end_year).all():
                    raise ValueError("Published rotation season or game ID is invalid")
                validated = validate_player_rotations(rows, game, box)
                accepted.append(validated.assign(**context))
                checks.append(context | {"state": "available", "rows": len(validated), "reason": None})
            except (ValueError, TypeError) as error:
                rejected[gid] = str(error)
                checks.append(context | {"state": "unavailable", "rows": 0, "reason": str(error)})
        stints = pd.concat(accepted, ignore_index=True) if accepted else pd.DataFrame()
        store.append({PLAYER_ROTATIONS: stints, ROTATION_CHECKS: pd.DataFrame(checks)})
        return {"games_checked": len(checks), "games_verified": len(accepted), "player_stints": len(stints),
                "rejected": rejected}


def published_rotation_coverage(view, cutoff=None):
    checks = view.read(ROTATION_CHECKS)
    if checks.empty:
        return None
    known = _known_before(checks, cutoff)
    if cutoff is not None and "box_retrieved_at" in known:
        available = pd.to_datetime(known["box_retrieved_at"], utc=True, format="mixed", errors="coerce")
        known = known.loc[available.le(pd.Timestamp(cutoff))]
    known = latest(known, ["game_id"])
    verified = known.loc[known["state"].eq("available")]
    return {"games": len(verified), "rows": int(verified["rows"].sum()), "seasons": sorted(verified["season"].unique()),
            "first_game": str(verified["game_date"].min()) if len(verified) else None,
            "last_game": str(verified["game_date"].max()) if len(verified) else None}
