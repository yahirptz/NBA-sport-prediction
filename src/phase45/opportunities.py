"""Conservative on-court exposures from verified NBA events and rotations."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.phase1.storage import ParquetStore, atomic_bytes, latest, timestamp
from src.phase42.advanced import read_advanced
from src.phase42.rotation import read_lineups
from src.phase44.rotations import PLAYER_ROTATIONS, ROTATION_CHECKS


RECIPE = "on_court_event_exposures_v2"
COUNT_FIELDS = (
    "player_fga", "player_fg3a", "player_fta", "player_points", "player_rebounds",
    "player_explicit_assists", "player_explicit_fouls_drawn",
    "team_fga", "opponent_fga", "team_missed_fga", "opponent_missed_fga", "teammate_fgm",
    "team_fta", "opponent_fta", "team_points", "opponent_points", "team_turnovers", "opponent_turnovers",
    "team_shooting_fouls", "opponent_shooting_fouls",
    "team_defensive_rebounds_after_missed_fg", "opponent_defensive_rebounds_after_missed_fg",
)
PROFILE_FIELDS = (
    "player_fga", "player_fg3a", "player_fta", "player_points", "player_rebounds",
    "team_fga", "opponent_fga", "team_missed_fga", "opponent_missed_fga", "teammate_fgm",
    "team_fta", "opponent_fta", "team_points", "opponent_points",
    "team_defensive_rebounds_after_missed_fg", "opponent_defensive_rebounds_after_missed_fg",
)
BOX_TOTALS = {"player_fga": "fga", "player_fg3a": "fg3a", "player_fta": "fta", "player_points": "pts",
              "player_rebounds": "reb"}


def _clock(series):
    raw = series.astype("string")
    explicit = raw.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", na=False)
    return pd.to_datetime(raw.where(explicit), format="mixed", utc=True, errors="coerce")


def _received(frame, required, optional=()):
    clocks = {}
    valid = pd.Series(True, index=frame.index)
    for field in (*required, *optional):
        raw = frame.get(field, pd.Series(None, index=frame.index, dtype="object"))
        clocks[field] = _clock(raw)
        valid &= clocks[field].notna() | (field in optional and raw.isna())
    return pd.DataFrame(clocks, index=frame.index).max(axis=1).where(valid)


def _identity(value):
    try:
        identity = float(value)
    except (TypeError, ValueError):
        return None
    return int(identity) if identity.is_integer() and identity > 0 and not isinstance(value, (bool, np.bool_)) else None


def _final_duration(periods):
    return 720 * min(periods, 4) + 300 * max(periods - 4, 0)


def _published_units(rotations):
    """Intersect the verified player stints on an exact game-clock partition."""
    stints = rotations[["team_id", "player_id", "in_time", "out_time"]].round({"in_time": 6, "out_time": 6})
    values = stints.to_numpy(dtype=float)
    teams = sorted(rotations.team_id.unique())
    if len(teams) != 2 or not np.isfinite(values).all() or (stints.in_time > stints.out_time).any():
        raise ValueError("Published stints do not identify both teams on a valid clock")
    edges = np.unique(values[:, 2:])
    lineups = []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        active = stints.loc[stints.in_time.le(left) & stints.out_time.ge(right)]
        if len(active) != 10 or active.player_id.duplicated().any():
            raise ValueError("Overlapping or incomplete published player stints")
        lineups.append((left, right, {team: frozenset(active.loc[active.team_id.eq(team), "player_id"].astype(int))
                                     for team in teams}))
    # A temporary zero-duration stint makes that team’s entire clock boundary
    # ambiguous. There is no event-to-substitution ordering in this source.
    uncertain = set(stints.loc[stints.in_time.eq(stints.out_time), "in_time"])
    return lineups, uncertain


def _reconstructed_units(lineups, revision):
    if not lineups.event_revision.eq(revision).all():
        raise ValueError("The lineup audit refers to a different event revision")
    teams = lineups[["home_team_id", "away_team_id"]].drop_duplicates()
    if len(teams) != 1 or teams.iloc[0, 0] == teams.iloc[0, 1]:
        raise ValueError("Reconstructed lineup team identities are inconsistent")
    result = [(round(float(left), 6), round(float(right), 6),
               {int(home): frozenset(home_players), int(away): frozenset(away_players)})
              for left, right, home, away, home_players, away_players in
              lineups[["start_seconds", "end_seconds", "home_team_id", "away_team_id", "home_players",
                       "away_players"]].itertuples(index=False, name=None)]
    return result, set()


def _timeline(units, duration, uncertain):
    """Validate coverage, retaining zero-duration units as boundary constraints."""
    if any(not np.isfinite(left + right) or left < 0 or left > right or right > duration
           or len(team_units) != 2 or any(len(players) != 5 for players in team_units.values())
           or len(set.union(*(set(p) for p in team_units.values()))) != 10
           for left, right, team_units in units):
        raise ValueError("Lineup timeline contains invalid clocks or team sizes")
    positive = sorted(((left, right, players) for left, right, players in units if left < right),
                      key=lambda item: (item[0], item[1]))
    if (not positive or positive[0][0] != 0 or positive[-1][1] != duration
            or any(before[1] != after[0] for before, after in zip(positive[:-1], positive[1:]))):
        raise ValueError("Lineup timeline has missing or overlapping game minutes")
    team_ids = set(positive[0][2])
    memberships = {}
    exposure = Counter()
    boundary = {}
    for left, right, team_units in units:
        if set(team_units) != team_ids:
            raise ValueError("The teams changed within the lineup timeline")
        for team, players in team_units.items():
            for player in players:
                if memberships.setdefault(player, team) != team:
                    raise ValueError("A player appears on opposing teams")
                exposure[player] += right - left
        for clock in {left, right}:
            if clock not in boundary:
                boundary[clock] = team_units.copy()
            else:
                boundary[clock] = {tid: boundary[clock][tid] & players for tid, players in team_units.items()}
    for clock in uncertain:
        boundary[clock] = {team: frozenset() for team in team_ids}
    return positive, boundary, {pid: (memberships[pid], seconds / 60) for pid, seconds in exposure.items() if seconds > 0}


def _event_counts(events, positive, boundary):
    counts = defaultdict(Counter)
    audit = Counter()
    starts = np.asarray([left for left, _, _ in positive])
    cols = ("elapsed_seconds", "period", "team_id", "player_id", "action_type", "sub_type", "is_field_goal",
            "free_throw", "shot_value", "made", "assisted_by", "foul_drawn_by")
    clocks = events.elapsed_seconds.to_numpy(float)
    positions = np.searchsorted(starts, clocks, side="right") - 1
    previous_miss = None
    last_period = None
    for i, event in enumerate(events.reindex(columns=cols).itertuples(index=False, name=None)):
        clock, period, team_raw, person_raw, action, sub, is_fg, is_ft, shot_value, made, assist, drawn = event
        if period != last_period:
            previous_miss = None
            last_period = period
        action = str(action).casefold()
        is_fg, is_ft = (isinstance(value, (bool, np.bool_)) and bool(value) for value in (is_fg, is_ft))
        rebound, turnover = action == "rebound", action == "turnover"
        shooting_foul = action == "foul" and str(sub).casefold() == "shooting"
        team, person = _identity(team_raw), _identity(person_raw)
        defense_board = (
            rebound and person is not None and team is not None and previous_miss is not None
            and previous_miss != team
        )
        made_known = isinstance(made, (bool, np.bool_))
        if is_fg:
            previous_miss = team if made_known and not made else None
        elif is_ft or turnover or rebound or action in {"jump ball", "violation", "period", "foul"}:
            previous_miss = None
        if not (is_fg or is_ft or rebound or turnover or shooting_foul):
            continue
        audit["relevant_actions"] += 1
        kind = "fga" if is_fg else "fta" if is_ft else "rebound" if rebound else "turnover" if turnover else "shooting_foul"
        on_court = boundary[clock] if clock in boundary else positive[positions[i]][2]
        if team not in on_court or (is_fg or is_ft) and not made_known:
            audit["unresolved_actions"] += 1
            audit[f"unresolved_{kind}"] += 1
            continue
        if is_fg and shot_value not in (2, 3) or is_ft and shot_value != 1:
            audit["unresolved_actions"] += 1
            audit[f"unresolved_{kind}"] += 1
            continue
        opponent = next(tid for tid in on_court if tid != team)
        if any(len(players) < 5 for players in on_court.values()):
            audit["ambiguous_boundary_actions"] += 1
        # Shot and rebound actors provide an independent interior sanity
        # check. Free throw shooters can follow special substitution rules.
        if clock not in boundary and (is_fg or rebound) and person is not None and person not in on_court[team]:
            audit["interior_actor_conflicts"] += 1
            continue
        if is_fg:
            audit["field_goals"] += 1
        assisted_by, foul_drawn_by = _identity(assist), _identity(drawn)
        for tid, players in on_court.items():
            own = tid == team
            side = "team" if own else "opponent"
            for player in players:
                row = counts[player]
                if is_fg:
                    row[f"{side}_fga"] += 1
                    if not made:
                        row[f"{side}_missed_fga"] += 1
                    if own and made and person is not None and player != person:
                        row["teammate_fgm"] += 1
                    if own and player == person:
                        row["player_fga"] += 1
                        row["player_fg3a"] += shot_value == 3
                    if own and made and player == assisted_by:
                        row["player_explicit_assists"] += 1
                if is_ft:
                    row[f"{side}_fta"] += 1
                    if own and player == person:
                        row["player_fta"] += 1
                if (is_fg or is_ft) and made:
                    row[f"{side}_points"] += int(shot_value)
                    if own and player == person:
                        row["player_points"] += int(shot_value)
                if rebound and own and player == person:
                    row["player_rebounds"] += 1
                if defense_board:
                    row[f"{side}_defensive_rebounds_after_missed_fg"] += 1
                if turnover:
                    row[f"{side}_turnovers"] += 1
                if shooting_foul:
                    row[f"{side}_shooting_fouls"] += 1
                    if tid == opponent and player == foul_drawn_by:
                        row["player_explicit_fouls_drawn"] += 1
    return counts, audit


def _verify_box(output, box, method):
    active = box.loc[box.played.eq(True)]
    if active.player_id.duplicated().any():
        raise ValueError("Verified final player box contains ambiguous identities")
    known = active.set_index("player_id")
    result = pd.DataFrame(output).set_index("player_id")
    if set(result.index) - set(known.index) or not result.team_id.eq(known.team_id.reindex(result.index)).all():
        raise ValueError("Measured exposures disagree with verified player team assignments")
    minutes_error = (result.on_court_minutes - known.minutes.reindex(result.index)).abs()
    tolerance = 6 if method == "published" else 35
    if minutes_error.isna().any() or minutes_error.gt(tolerance / 60 + 1e-9).any():
        raise ValueError("Measured floor minutes disagree with the verified player box")
    for measured, official in BOX_TOTALS.items():
        if official in known and result[measured].gt(known[official].reindex(result.index)).any():
            raise ValueError(f"Measured player {official} exceeds the verified final box")


def reconstruct_game(events, rotations, *, method, box_revision, box_received_at, player_box=None):
    """Return supported exposure rows and the exclusions made for one game."""
    if events.empty or rotations.empty or events.game_id.nunique() != 1:
        raise ValueError("An event and rotation revision for the same verified game is required")
    events = events.sort_values("event_id", kind="stable")
    events = events.assign(elapsed_seconds=events.elapsed_seconds.round(6))
    first = events.iloc[0]
    periods = events.period.to_numpy(float)
    elapsed = events.elapsed_seconds.to_numpy(float)
    if (
        not np.isfinite(periods).all() or not np.all(periods % 1 == 0) or periods.max() < 4
        or set(periods) != set(range(1, int(periods.max()) + 1)) or not np.isfinite(elapsed).all()
        or elapsed[0] < 0 or np.any(np.diff(elapsed) < 0) or np.any(np.diff(periods) < 0)
        or events.event_id.duplicated().any() or events.revision.nunique() != 1
        or not events.game_date.astype(str).str[:10].eq(str(first.game_date)[:10]).all()
        or not events.season.eq(first.season).all() or not rotations.game_id.eq(first.game_id).all()
        or not rotations.game_date.astype(str).str[:10].eq(str(first.game_date)[:10]).all()
        or not rotations.season.eq(first.season).all() or not rotations.box_revision.eq(box_revision).all()
    ):
        raise ValueError("Event identities, periods, clocks or verified box revisions do not match")
    period_start = 720 * np.minimum(periods - 1, 4) + 300 * np.maximum(periods - 5, 0)
    period_end = period_start + np.where(periods <= 4, 720, 300)
    if np.any(elapsed < period_start) or np.any(elapsed > period_end):
        raise ValueError("An event lies outside its verified period")
    if method == "published":
        units, uncertain = _published_units(rotations)
        rotations_seen = _received(rotations, ("retrieved_at", "box_retrieved_at"), ("published_at", "completed_at"))
    elif method == "reconstructed":
        units, uncertain = _reconstructed_units(rotations, first.revision)
        rotations_seen = _received(rotations, ("derived_at", "evidence_available_at"), ("box_retrieved_at",))
    else:
        raise ValueError("Unknown verified rotation method")
    events_seen = _received(events, ("retrieved_at",), ("published_at", "completed_at", "box_retrieved_at"))
    if events_seen.isna().any() or rotations_seen.isna().any():
        raise ValueError("Both event and rotation revisions need verified receipt times")
    available = max(events_seen.max(), rotations_seen.max(), timestamp(box_received_at))
    positive, boundary, exposure = _timeline(units, _final_duration(int(periods.max())), uncertain)
    counts, audit = _event_counts(events, positive, boundary)
    if audit["interior_actor_conflicts"]:
        raise ValueError("One or more interior shot or rebound actors disagree with the verified floor lineup")
    if not audit["field_goals"]:
        raise ValueError("No verified field-goal actions are available")
    output = []
    all_teams = set(positive[0][2])
    explicit_fields = {"player_explicit_assists": "assisted_by", "player_explicit_fouls_drawn": "foul_drawn_by"}
    fields_available = {target: field in events and events[field].notna().any() for target, field in explicit_fields.items()}
    rotation_revision = rotations.iloc[0].get("revision") if method == "published" else rotations.iloc[0]["method"]
    for pid, (team, minutes) in sorted(exposure.items()):
        row = {
            "game_id": first.game_id, "game_date": pd.Timestamp(first.game_date).date().isoformat(), "season": first.season,
            "player_id": pid, "team_id": team, "opponent_id": next(tid for tid in all_teams if tid != team),
            "on_court_minutes": minutes, "available_at": available, "method": RECIPE,
            "event_revision": first.revision, "event_source": first.source, "box_revision": box_revision,
            "rotation_method": method, "rotation_revision": rotation_revision, "rotation_source": rotations.iloc[0].source,
        }
        row.update({key: int(counts[pid][key]) if fields_available.get(key, True) else None for key in COUNT_FIELDS})
        row["on_court_scoring_margin"] = row["team_points"] - row["opponent_points"]
        row.update({f"{key}_per_minute": row[key] / minutes for key in PROFILE_FIELDS})
        output.append(row)
    if player_box is not None:
        _verify_box(output, player_box, method)
    return output, dict(audit)


def _latest_box_versions(view, cutoff):
    versions = view.read("box_versions")
    if versions.empty:
        return {}
    versions = versions.assign(box_seen_at=_clock(versions.retrieved_at)).dropna(subset=["box_seen_at"])
    if cutoff is not None:
        versions = versions.loc[versions.box_seen_at.le(timestamp(cutoff))]
    return latest(versions, ["game_id"]).set_index("game_id").to_dict("index")


def _published_rotations(view, cutoff):
    checks = view.read(ROTATION_CHECKS)
    rotations = view.read(PLAYER_ROTATIONS)
    if checks.empty or rotations.empty:
        return pd.DataFrame()
    received = _received(checks, ("retrieved_at", "box_retrieved_at"), ("published_at", "completed_at"))
    known = received.notna() if cutoff is None else received.le(timestamp(cutoff))
    available = latest(checks.loc[known], ["game_id"])
    keys = available.loc[available.state.eq("available"), ["game_id", "revision"]]
    return rotations.merge(keys, on=["game_id", "revision"], validate="m:1")


def read_opportunities(view, *, cutoff=None, game_ids=None):
    """Reconstruct only matched validated revisions, with real receipt clocks."""
    events = read_advanced(view, "events", cutoff)
    if game_ids is not None and not events.empty:
        events = events.loc[events.game_id.isin(game_ids)]
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()
    versions = _latest_box_versions(view, cutoff)
    boxes = view.read("players")
    clock_and_player_fields = ["game_id", "revision", "player_id", "team_id", "played", "minutes", *BOX_TOTALS.values()]
    verified_ids = events.game_id.unique()
    if not boxes.empty:
        boxes = boxes.loc[boxes.game_id.isin(verified_ids), clock_and_player_fields]
    player_boxes = boxes.groupby(["game_id", "revision"], sort=False) if not boxes.empty else None
    reconstructed = read_lineups(view, cutoff=cutoff)
    published = _published_rotations(view, cutoff)
    sources = {name: frame.groupby("game_id", sort=False) for name, frame in
               (("published", published), ("reconstructed", reconstructed)) if not frame.empty}
    data, audit = [], []
    for gid, game in events.groupby("game_id", sort=False):
        tag = {"game_id": gid, "season": game.season.iloc[0], "game_date": str(game.game_date.iloc[0])[:10]}
        verified = versions.get(gid)
        reason = "No known matching final box and validated rotation"
        box_key = (gid, verified["revision"]) if verified else None
        if box_key and player_boxes is not None and box_key in player_boxes.groups:
            for method, groups in sources.items():
                if gid not in groups.groups:
                    continue
                try:
                    records, evidence = reconstruct_game(game, groups.get_group(gid), method=method,
                                                         box_revision=verified["revision"], box_received_at=verified["box_seen_at"],
                                                         player_box=player_boxes.get_group(box_key))
                    if cutoff is not None and records[0]["available_at"] > timestamp(cutoff):
                        raise ValueError("The full event and rotation evidence arrived after cutoff")
                except ValueError as error:
                    reason = str(error)
                    continue
                data.extend(records)
                audit.append(tag | evidence | {"state": "available", "rotation_method": method, "players": len(records),
                                                "available_at": records[0]["available_at"]})
                break
            else:
                audit.append(tag | {"state": "unavailable", "reason": reason})
        else:
            audit.append(tag | {"state": "unavailable", "reason": reason})
    return pd.DataFrame(data), pd.DataFrame(audit)


def opportunity_profiles(frame, queries, *, strict=True, window=10, min_games=3):
    """Aggregate prior matched appearances with optional local-receipt enforcement."""
    if not 1 <= min_games <= window:
        raise ValueError("Use a positive pregame sample no larger than its window")
    if not {"player_id", "game_date"}.issubset(queries) or (strict and "cutoff_at" not in queries):
        raise ValueError("Queries require a player, game date and, in strict mode, the pregame cutoff")
    columns = [f"opportunity_{field}_per_minute" for field in PROFILE_FIELDS]
    output = np.full((len(queries), len(columns) + 2), np.nan)
    output[:, :2] = 0
    if not frame.empty:
        known = frame.assign(_game_day=pd.to_datetime(frame.game_date).dt.normalize(),
                             _available_at=_clock(frame.available_at)).dropna(subset=["_available_at"])
        known = known.sort_values(["_game_day", "game_id", "_available_at"], kind="stable")
        if not strict:
            known = known.drop_duplicates(["game_id", "player_id"], keep="first")
        indexed = known.groupby("player_id", sort=False)
        query = queries.reset_index(drop=True).assign(_game_day=pd.to_datetime(queries.game_date.to_numpy()).normalize())
        if strict:
            query["_cutoff"] = _clock(query.cutoff_at)
            if query["_cutoff"].isna().any():
                raise ValueError("Every strict opportunity query needs a timezone-aware pregame cutoff")
        for player, requests in query.groupby("player_id", sort=False):
            if player not in indexed.groups:
                continue
            appearances = indexed.get_group(player)
            day = appearances["_game_day"].to_numpy()
            available = appearances["_available_at"].to_numpy(dtype="datetime64[ns]")
            minutes = appearances.on_court_minutes.to_numpy(dtype=float)
            values = appearances[list(PROFILE_FIELDS)].to_numpy(dtype=float)
            team = appearances.team_id.to_numpy()
            ids = appearances.game_id.to_numpy()
            revisions = appearances.game_id.duplicated().any()
            for i, request in zip(requests.index, requests.to_dict("records"), strict=True):
                eligible = day < request["_game_day"].to_datetime64()
                if strict:
                    eligible &= ~np.isnat(available) & (available <= request["_cutoff"].to_datetime64())
                if pd.notna(team_id := request.get("team_id")):
                    eligible &= team == team_id
                matched = np.flatnonzero(eligible)
                if revisions:
                    _, positions = np.unique(ids[matched[::-1]], return_index=True)
                    matched = matched[::-1][np.sort(positions)]
                    matched = matched[:window]
                else:
                    matched = matched[-window:]
                exposure = minutes[matched].sum()
                output[i, :2] = len(matched), exposure
                if len(matched) >= min_games and exposure > 0:
                    output[i, 2:] = values[matched].sum(axis=0) / exposure
    return pd.DataFrame(output, columns=["opportunity_games", "opportunity_minutes", *columns], index=queries.index)


def coverage(opportunities, audit):
    per_season = {}
    for season, games in audit.groupby("season", sort=True) if not audit.empty else ():
        accepted = games.loc[games.state.eq("available")]
        appearances = opportunities.loc[opportunities.season.eq(season)] if not opportunities.empty else opportunities
        fields = ("relevant_actions", "unresolved_actions", "ambiguous_boundary_actions",
                  "unresolved_fga", "unresolved_fta", "unresolved_rebound", "unresolved_turnover", "unresolved_shooting_foul")
        per_season[season] = {
            "games_with_events": len(games), "games_with_exposures": len(accepted),
            "missing_pct_of_event_games": 100 * (len(games) - len(accepted)) / len(games),
            "player_game_rows": len(appearances), "unique_players": int(appearances.player_id.nunique()) if len(appearances) else 0,
            "first_game": None if accepted.empty else accepted.game_date.min(),
            "last_game": None if accepted.empty else accepted.game_date.max(),
            **{field: int(accepted[field].sum()) if field in accepted else 0 for field in fields},
        }
    return {"method": RECIPE, "evidence_kind": "play-by-play-derived on-court exposures", "seasons": per_season,
            "unavailable_direct_tracking": ["rebound chances", "potential assists", "drives", "touches", "defender assignments",
                                            "shot openness"],
            "unavailable_exact_derived_inputs": ["complete offensive/defensive possessions", "transition opportunities"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--cutoff", help="Optional timezone-aware evidence cutoff")
    parser.add_argument("--output", type=Path, required=True, help="Output exposure Parquet file")
    parser.add_argument("--audit", type=Path, help="Optional per-game coverage audit Parquet file")
    args = parser.parse_args(argv)
    started = perf_counter()
    opportunities, audit = read_opportunities(ParquetStore(args.root).view(), cutoff=args.cutoff)
    for file, data in ((args.output, opportunities), (args.audit, audit)):
        if file:
            buffer = BytesIO()
            data.to_parquet(buffer, index=False)
            atomic_bytes(file, buffer.getvalue())
    print(json.dumps(coverage(opportunities, audit) | {"elapsed_seconds": round(perf_counter() - started, 3)}, indent=2))


if __name__ == "__main__":
    main()
