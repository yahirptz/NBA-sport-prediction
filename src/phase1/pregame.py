"""Build timestamped pregame lineup evidence from the local NBA archive."""

from collections import Counter
import json
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from src.phase1.storage import latest, timestamp


PROJECTED_SOURCE = "local:verified-final-lineup-form-v1"
RECENT_GAMES = 8
MIN_COMPLETE_GAMES = 3
LINEUP_COLUMNS = ("published_at", "retrieved_at", "observed_at", "available_at")


def _utc(frame, name):
    raw = frame.get(name, pd.Series(index=frame.index, dtype="string")).astype("string")
    zoned = raw.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    return pd.to_datetime(raw.where(zoned), utc=True, format="mixed", errors="coerce")


def visible(frame, cutoff, *, clocks=LINEUP_COLUMNS, required=("retrieved_at",)):
    """Honor both the provider publication and the local receipt when present."""
    if frame.empty:
        return frame.copy()
    times = pd.DataFrame({name: _utc(frame, name) for name in clocks})
    accepted = pd.Series(True, index=frame.index)
    for name in clocks:
        if name in frame:
            accepted &= frame[name].isna() | times[name].notna()
        if name in required:
            accepted &= times[name].notna()
    known = times.max(axis=1)
    accepted &= known.le(cutoff)
    # Assigning a full-length Series to an empty frame can re-create rejected rows.
    return frame.loc[accepted].assign(_known=known.loc[accepted])


def _recent_verified_starters(lineups, revisions, cutoff, teams):
    if lineups.empty or revisions.empty:
        return {}
    marks = visible(revisions, cutoff, clocks=("retrieved_at",))
    if marks.empty:
        return {}
    marks = latest(marks.sort_values("_known", kind="stable"), ["game_id"])
    known = visible(lineups.loc[lineups.status.eq("actual") & lineups.team_id.isin(teams)], cutoff)
    if known.empty:
        return {}
    known = known.merge(marks[["game_id", "revision"]], on=["game_id", "revision"], how="inner")
    event = _utc(known, "event_time")
    # A starter observed in a final box remains a historical fact. Keep it out
    # of any projection for the same game or before its own final was known.
    known = known.loc[event.lt(cutoff) & event.lt(known["_known"])].assign(_tip=event)
    complete = {}
    for team, entries in known.groupby("team_id", sort=False):
        games = []
        for gid, group in entries.sort_values("_tip", kind="stable").groupby("game_id", sort=False):
            players = group.player_id.dropna()
            if len(players) == players.nunique() == 5:
                games.append((str(gid), group["_tip"].iat[0], set(players.astype(int))))
        complete[int(team)] = games[-RECENT_GAMES:]
    return complete


def _current_team_roster(rosters, cutoff):
    known = visible(rosters, cutoff)
    if known.empty:
        return {}
    current = {}
    for team, records in known.sort_values("_known", kind="stable").groupby("team_id", sort=False):
        newest = records.iloc[-1]
        snapshot = newest.get("snapshot_id")
        selected = records.loc[records.snapshot_id.eq(snapshot)] if pd.notna(snapshot) else records.loc[
            records["_known"].eq(newest["_known"])]
        upstream_day = newest.get("as_of_date")
        stale = cutoff - newest["_known"] > pd.Timedelta(hours=72)
        if pd.notna(upstream_day):
            age_days = (cutoff.tz_convert("America/New_York").date() - pd.Timestamp(upstream_day).date()).days
            stale = stale or not 0 <= age_days <= 3
        if stale:
            continue
        current[int(team)] = {int(row.player_id): row.player_name for row in selected.itertuples(index=False)
                              if pd.notna(row.player_id) and pd.notna(row.player_name)
                              and getattr(row, "active", True) is not False}
    return current


def _availability(injuries, game, team, cutoff):
    if injuries.empty:
        return {}
    subset = injuries.loc[injuries.game_id.eq(game["game_id"]) & injuries.team_id.eq(team)]
    report_clocks = ("published_at", "retrieved_at", "last_updated_at")
    known = visible(subset, cutoff, clocks=report_clocks, required=("published_at", "retrieved_at"))
    if known.empty:
        return {}
    tip = timestamp(game["tipoff_at"])
    match_day = _utc(known, "event_time").dt.tz_convert("America/New_York").dt.date
    known = known.loc[match_day.eq(tip.tz_convert("America/New_York").date())]
    if known.empty:
        return {}
    known = known.assign(_published=_utc(known, "published_at")).sort_values(["_published", "_known"], kind="stable")
    last = known.iloc[-1]
    if cutoff - last["_published"] > pd.Timedelta(hours=8):
        return {}
    report = known.loc[known.report_id.eq(last.report_id)]
    if "submission_status" in report and report.submission_status.isin(["not_yet_submitted", "no_players_to_report"]).any():
        return {}
    return {int(row.player_id): str(row.availability) for row in report.dropna(subset=["player_id"]).itertuples(index=False)
            if pd.notna(row.availability)}


def project_lineups(view, games, rosters, cutoff, *, stored_lineups=None):
    """Project five starters only where cached complete rotations support them."""
    cutoff = timestamp(cutoff)
    if not games or rosters.empty:
        return []
    teams = {game[f"{side}_team_id"] for game in games for side in ("home", "away")}
    roster = _current_team_roster(rosters.loc[rosters.team_id.isin(teams)], cutoff)
    history = _recent_verified_starters(view.read("lineups") if stored_lineups is None else stored_lineups,
                                        view.read("box_versions"), cutoff, teams)
    injuries = view.read("injuries")
    projected = []
    for game in games:
        tip = timestamp(game["tipoff_at"])
        if game["status"] != "scheduled" or tip <= cutoff:
            continue
        for team in (game["home_team_id"], game["away_team_id"]):
            lineup_history = [(gid, players) for gid, event, players in history.get(team, ())
                              if gid != game["game_id"] and cutoff - event <= pd.Timedelta(days=28)]
            if len(lineup_history) < MIN_COMPLETE_GAMES:
                continue
            available = _availability(injuries, game, team, cutoff)
            membership = roster.get(team, {})
            starts, weight = Counter(), Counter()
            for offset, (_, players) in enumerate(reversed(lineup_history)):
                for player in players:
                    starts[player] += 1
                    weight[player] += 0.78 ** offset
            pool = [player for player in membership if player in starts and available.get(player) != "confirmed_unavailable"]
            five = sorted(pool, key=lambda player: (-weight[player], -starts[player], player))[:5]
            if len(five) != 5:
                continue
            gids = ",".join(gid for gid, _ in lineup_history)
            for player in five:
                projected.append({"game_id": game["game_id"], "team_id": team, "player_id": player,
                                  "player_name": membership[player], "status": "projected", "source": PROJECTED_SOURCE,
                                  "retrieved_at": cutoff.isoformat(), "published_at": None,
                                  "projection_team_games": len(lineup_history), "projection_player_starts": starts[player],
                                  "projection_input_games": gids, "projection_availability": available.get(player, "missing")})
    return projected


def read_bulletin(path, games, cutoff):
    """Read an optional operator-authorized published lineup and workload bulletin."""
    cutoff = timestamp(cutoff)
    if path is None:
        return [], []
    path = Path(path)
    if not path.is_file():
        return [], []
    if path.stat().st_size > 2_000_000:
        raise ValueError("The local pregame bulletin exceeds 2 MB")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or any(not isinstance(data.get(key, []), list) for key in ("lineups", "workload")):
        raise ValueError("The local pregame bulletin must contain lineups and workload arrays")
    game_map = {game["game_id"]: game for game in games if game["status"] == "scheduled"}
    lineups, workloads = [], []
    for section, output in (("lineups", lineups), ("workload", workloads)):
        for row in data.get(section, []):
            if not isinstance(row, dict) or (game := game_map.get(str(row.get("game_id")))) is None:
                continue
            if type(row.get("player_id")) is not int or row["player_id"] <= 0 or row.get("team_id") not in {
                    game["home_team_id"], game["away_team_id"]}:
                continue
            if not isinstance(row.get("source"), str):
                continue
            url = urlsplit(row["source"])
            if url.scheme != "https" or not url.hostname or url.username or url.password:
                continue
            try:
                published = pd.Timestamp(row["published_at"])
            except (KeyError, ValueError, TypeError):
                continue
            if published.tzinfo is None or published > cutoff or published >= timestamp(game["tipoff_at"]):
                continue
            base = {key: row[key] for key in ("team_id", "player_id", "source")}
            base |= {"game_id": game["game_id"], "published_at": published.tz_convert("UTC").isoformat(),
                     "retrieved_at": cutoff.isoformat(), "available_at": cutoff.isoformat(), "event_time": game["tipoff_at"]}
            if section == "lineups" and row.get("status") in {"projected", "confirmed"}:
                output.append(base | {"status": row["status"], "player_name": row.get("player_name")})
            if section == "workload" and row.get("status") in {"confirmed", "projected"}:
                cap = row.get("minutes_cap")
                cap = float(cap) if isinstance(cap, (int, float)) and not isinstance(cap, bool) and isfinite(cap) and 0 < cap <= 48 else None
                returning = row.get("returning_from_injury")
                if cap is not None or type(returning) is bool:
                    output.append(base | {"status": row["status"], "minutes_cap": cap,
                                          "returning_from_injury": returning if type(returning) is bool else None})
    return lineups, workloads
