"""Reconstruct historical playing units from verified starters and substitution events."""
from collections import Counter
from contextlib import nullcontext
from itertools import combinations, product
from math import prod
import re
import unicodedata

import pandas as pd

from src.phase1.storage import job_lock, latest, latest_box, timestamp, utc_now
from src.phase42.advanced import read_advanced

SUBSTITUTION = re.compile(r"^SUB:\s+(.+?)\s+FOR\s+(.+?)\s*$", flags=re.I)
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
FLOOR_ACTIONS = {"made shot", "missed shot", "rebound", "jump ball", "turnover"}
MAX_PERIOD_COMBINATIONS = 50_000
LINEUP_STINTS = "advanced_lineup_stints"
LINEUP_CHECKS = "advanced_lineup_checks"
METHOD = "verified_period_reconstruction_v1"


def _words(value):
    value = unicodedata.normalize("NFD", value.casefold().replace("’", "'"))
    return re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", "".join(char for char in value if not unicodedata.combining(char)))


def _aliases(name):
    parts = _words(name)
    if not parts:
        return set()
    suffix = parts.pop() if len(parts) > 1 and parts[-1] in SUFFIXES else None
    return {" ".join(values) for values in [parts, parts[1:], parts[-1:], [parts[0][0], *parts[1:]],
            [*parts[-1:], suffix] if suffix else [], [parts[0][0], *parts[1:], suffix] if suffix else []] if values}


def _explicit_changes(events, current, roster, aliases):
    if not events:
        return current
    updated = set(current)
    queued = []
    for raw in events:
        actor = raw["player_id"]
        if pd.isna(actor) or int(actor) not in roster:
            raise ValueError("Substitution actor is absent from the verified appearance roster")
        actor = int(actor)
        direction = str(raw.get("sub_type") or "").casefold()
        if direction in ("in", "out"):
            queued.append((actor, direction))
            continue
        match = SUBSTITUTION.fullmatch(str(raw.get("description") or ""))
        if match is None:
            raise ValueError("Substitution text is not structured")
        incoming, outgoing = (" ".join(_words(value)) for value in match.groups())
        # Historical NBA Stats v3 identifies the exiting player. Accept either
        # orientation only when the recorded identity and playing unit agree.
        if actor in updated and outgoing in aliases[actor]:
            candidates = [player for player in roster - updated if incoming in aliases[player]]
            if len(candidates) != 1:
                raise ValueError("Incoming player does not resolve uniquely within the verified roster")
            updated.remove(actor)
            updated.add(candidates[0])
        elif actor not in updated and incoming in aliases[actor]:
            candidates = [player for player in updated if outgoing in aliases[player]]
            if len(candidates) != 1:
                raise ValueError("Outgoing player does not resolve uniquely to the observed playing unit")
            updated.remove(candidates[0])
            updated.add(actor)
        else:
            raise ValueError("Substitution actor and text disagree with the current lineup")
    if queued:
        incoming = {actor for actor, direction in queued if direction == "in"}
        outgoing = {actor for actor, direction in queued if direction == "out"}
        if incoming & updated or outgoing - updated or len(queued) != len(incoming) + len(outgoing):
            raise ValueError("Explicit substitutions disagree with the previous playing unit")
        updated = updated - outgoing | incoming
    if len(updated) != 5:
        raise ValueError("Substitution does not leave five active players")
    return updated


def _spent_minutes(stints, expected, *, tolerance_seconds):
    observed = Counter()
    for stint in stints:
        duration = stint["end_seconds"] - stint["start_seconds"]
        for player in (*stint["home_players"], *stint["away_players"]):
            observed[player] += duration
    return all(abs(observed[player] - minutes * 60) <= tolerance_seconds for player, minutes in expected.items())


def _elapsed_bounds(period):
    if period <= 4:
        return (period - 1) * 720, period * 720
    return 4 * 720 + (period - 5) * 300, 4 * 720 + (period - 4) * 300


def _substitutions(events):
    pending = []
    for event in events:
        action = str(event["action_type"]).casefold()
        direction = str(event.get("sub_type") or "").casefold()
        explicit = action == "substitution" and direction in {"in", "out"}
        if pending and (not explicit or pending[0]["elapsed_seconds"] != event["elapsed_seconds"]):
            yield pending[0]["elapsed_seconds"], pending
            pending = []
        if explicit:
            pending.append(event)
        elif action == "substitution":
            yield event["elapsed_seconds"], [event]
        else:
            yield event["elapsed_seconds"], event
    if pending:
        yield pending[0]["elapsed_seconds"], pending


def _floor_evidence(event, roster):
    person = event["player_id"]
    if person in roster and str(event["action_type"]).casefold() in FLOOR_ACTIONS:
        return int(person)
    return None


def _initial_requirements(events, roster, aliases):
    required, absent, touched = set(), set(), set()
    for event in events:
        actor = event["player_id"]
        if str(event["action_type"]).casefold() != "substitution":
            observed = _floor_evidence(event, roster)
            if observed is not None and observed not in touched:
                required.add(observed)
            continue
        if actor not in roster:
            raise ValueError("Substitution actor is absent from the verified appearance roster")
        direction = str(event.get("sub_type") or "").casefold()
        incoming, outgoing = set(), set()
        if direction in {"in", "out"}:
            (incoming if direction == "in" else outgoing).add(actor)
        else:
            match = SUBSTITUTION.fullmatch(str(event.get("description") or ""))
            if match is None:
                raise ValueError("Substitution text is not structured")
            entering, exiting = (" ".join(_words(value)) for value in match.groups())
            incoming = {player for player in roster if entering in aliases[player]}
            outgoing = {player for player in roster if exiting in aliases[player]}
            if actor in outgoing and actor not in incoming:
                outgoing = {actor}
            elif actor in incoming and actor not in outgoing:
                incoming = {actor}
        if len(incoming) == 1:
            absent.update(incoming - touched)
        if len(outgoing) == 1:
            required.update(outgoing - touched)
        touched.update(incoming | outgoing)
    return required, absent


def _period_options(period, events, roster, aliases, starters=None):
    required, absent = _initial_requirements(events, roster, aliases)
    if required & absent or len(required) > 5:
        return []
    starts = (required | set(extra) for extra in combinations(sorted(roster - required - absent), 5 - len(required)))
    if starters is not None:
        starts = (starters,) if required <= starters and not absent & starters else ()
    steps = list(_substitutions(events))
    start, end = _elapsed_bounds(period)
    options = []
    for initial in starts:
        active = initial
        elapsed, observed = start, Counter()
        try:
            for at, event in steps:
                for player in active:
                    observed[player] += at - elapsed
                elapsed = at
                if isinstance(event, list):
                    active = _explicit_changes(event, active, roster, aliases)
                elif (person := _floor_evidence(event, roster)) is not None and person not in active:
                    raise ValueError("A recorded player action falls outside the candidate playing unit")
        except ValueError:
            continue
        for player in active:
            observed[player] += end - elapsed
        options.append((initial, observed))
    return options


def _period_starts(game, roster, aliases, starters, minutes, tolerance_seconds):
    options = [_period_options(period, events, roster, aliases, starters if period == 1 else None)
               for period, events in game.items()]
    if any(not group for group in options):
        raise ValueError("Quarter-start lineups conflict with recorded player actions or substitutions")
    if prod(map(len, options)) > MAX_PERIOD_COMBINATIONS:
        raise ValueError("Quarter-start lineups are ambiguous with the observed source actions")
    match = None
    for assignment in product(*options):
        observed = Counter()
        for _, duration in assignment:
            observed.update(duration)
        if all(abs(observed[player] - target * 60) <= tolerance_seconds for player, target in minutes.items()):
            if match is not None:
                raise ValueError("Quarter-start lineups are ambiguous after reconciliation with final playing time")
            match = dict(zip(game, (lineup for lineup, _ in assignment)))
    if match is None:
        raise ValueError("Reconstructed minutes disagree with verified final playing time")
    return match


def lineup_stints(events, player_boxes, *, minute_tolerance_seconds=35):
    """Return validated final-game five-player timelines and unavailable-game reasons."""
    columns = {"game_id", "player_id", "team_id", "player_name", "started", "played", "minutes", "home", "pts"}
    if events.empty or player_boxes.empty or not columns <= set(player_boxes):
        return pd.DataFrame(), {}
    boxes = {gid: group for gid, group in player_boxes.groupby("game_id", sort=False)}
    computed, rejected = [], {}
    for gid, game in events.groupby("game_id", sort=False):
        if gid not in boxes:
            rejected[gid] = "Verified appearance boxes are unavailable"
            continue
        try:
            computed.extend(_game_lineups(game, boxes[gid], minute_tolerance_seconds))
        except ValueError as error:
            rejected[gid] = str(error)
    return pd.DataFrame.from_records(computed), rejected


def save_lineups(store, *, already_locked=False, now=utc_now, game_ids=None):
    """Publish audited reconstructions for new or revised final-game evidence."""
    with (nullcontext() if already_locked else job_lock(store.root)):
        view = store.view()
        events = read_advanced(view, "events")
        if game_ids is not None and not events.empty:
            events = events.loc[events.game_id.isin(game_ids)]
        if events.empty:
            return {"commit": None, "games_checked": 0, "games_verified": 0, "stints": 0}
        boxes = latest_box(view, "players")
        candidates = events[["game_id", "game_date", "season", "revision", "retrieved_at", "source"]].drop_duplicates("game_id")
        candidates = candidates.rename(columns={"revision": "event_revision", "retrieved_at": "event_retrieved_at"})
        if not boxes.empty:
            versions = boxes.groupby("game_id", sort=False).agg(box_revision=("revision", "first"),
                                                                box_retrieved_at=("retrieved_at", "max"))
            candidates = candidates.merge(versions, on="game_id", how="left", validate="1:1")
        else:
            candidates = candidates.assign(box_revision=None, box_retrieved_at=None)
        candidates["box_revision"] = candidates["box_revision"].fillna("")
        candidates["method"] = METHOD
        keys = ["game_id", "event_revision", "box_revision", "method"]
        previous = view.read(LINEUP_CHECKS)
        if not previous.empty:
            done = previous[keys].drop_duplicates().assign(checked=True)
            candidates = candidates.merge(done, on=keys, how="left", validate="1:1")
            candidates = candidates.loc[candidates["checked"].isna()].drop(columns="checked")
        ids = set(candidates["game_id"])
        if not ids:
            return {"commit": None, "games_checked": 0, "games_verified": 0, "stints": 0}
        stints, rejected = lineup_stints(events.loc[events["game_id"].isin(ids)], boxes)
        n_stints = stints.groupby("game_id").size() if not stints.empty else pd.Series(dtype=int)
        candidates["stints"] = candidates["game_id"].map(n_stints).fillna(0).astype(int)
        candidates["state"] = candidates["stints"].gt(0).map({True: "available", False: "unavailable"})
        candidates["reason"] = candidates["game_id"].map(rejected)
        candidates["reason"] = candidates["reason"].where(candidates["reason"].notna() | candidates["stints"].gt(0),
                                                          "Verified appearance boxes are unavailable")
        candidates["derived_at"] = timestamp(now()).isoformat()
        candidates["evidence_available_at"] = candidates[["event_retrieved_at", "box_retrieved_at"]].apply(
            lambda column: pd.to_datetime(column, utc=True, format="mixed", errors="coerce")).max(axis=1)
        if not stints.empty:
            lineage = keys + ["box_retrieved_at", "derived_at", "evidence_available_at"]
            stints = stints.rename(columns={"revision": "event_revision"}).merge(
                candidates[lineage], on=["game_id", "event_revision"], validate="m:1")
        batch = store.append({LINEUP_STINTS: stints, LINEUP_CHECKS: candidates})
        return {"commit": batch, "games_checked": len(candidates), "games_verified": int(candidates["stints"].gt(0).sum()),
                "stints": len(stints)}


def lineup_coverage(view, *, cutoff=None):
    """Select each game's latest observed reconstruction audit at the selected time."""
    checks = view.read(LINEUP_CHECKS)
    if checks.empty:
        return checks
    if cutoff is not None:
        stop = timestamp(cutoff)
        checks = checks.loc[pd.to_datetime(checks["derived_at"], utc=True, format="mixed").le(stop)
                            & pd.to_datetime(checks["evidence_available_at"], utc=True).le(stop)]
    return latest(checks, ["game_id"])


def read_lineups(view, *, team_id=None, cutoff=None):
    """Read only validated stored reconstructions with consistent evidence revisions."""
    checks = lineup_coverage(view, cutoff=cutoff)
    if checks.empty:
        return checks
    stints = view.read(LINEUP_STINTS)
    if stints.empty:
        return stints
    if team_id is not None:
        stints = stints.loc[stints["home_team_id"].eq(team_id) | stints["away_team_id"].eq(team_id)]
    keys = ["game_id", "event_revision", "box_revision", "method"]
    valid = checks.loc[checks["state"].eq("available"), keys]
    verified = stints.merge(valid, on=keys, validate="m:1")
    for name in ("home_players", "away_players"):
        verified[name] = verified[name].map(lambda unit: tuple(map(int, unit)))
    return verified


def _game_lineups(game, box, tolerance_seconds):
    active = box.loc[box["played"].eq(True)]
    sides = {bool(home): group for home, group in active.groupby("home", sort=False)}
    if set(sides) != {True, False} or active["player_id"].duplicated().any():
        raise ValueError("Team memberships are incomplete")
    team_ids, units, aliases, roster = {}, {}, {}, {}
    for home, team in sides.items():
        identifiers = team["team_id"].unique()
        starters = set(team.loc[team["started"].eq(True), "player_id"].astype(int))
        if len(identifiers) != 1 or len(starters) != 5 or team["minutes"].isna().any() or team["pts"].isna().any():
            raise ValueError("Verified starters, minutes or scoring are unavailable")
        team_ids[home], units[home] = identifiers[0], starters
        roster[home] = set(team["player_id"].astype(int))
        aliases.update({int(person): _aliases(name) for person, name in zip(team["player_id"], team["player_name"])})
    ordered = game.sort_values("event_id", kind="stable")
    times = ordered["elapsed_seconds"].to_numpy()
    if len(times) == 0 or any(b < a for a, b in zip(times, times[1:])):
        raise ValueError("The source action clock is not monotonic")
    periods = int(ordered["period"].max())
    if periods < 4:
        raise ValueError("The final action does not cover regulation")
    end = _elapsed_bounds(periods)[1]
    if times[0] < 0 or times[-1] > end:
        raise ValueError("The source action clock exceeds the game duration")
    period_events = {int(period): block.to_dict("records") for period, block in ordered.groupby("period", sort=True)}
    if set(period_events) != set(range(1, periods + 1)):
        raise ValueError("The source does not cover each completed period")
    starts = {}
    for home, team_id in team_ids.items():
        actions = {period: [event for event in events if event["team_id"] == team_id]
                   for period, events in period_events.items()}
        expected = sides[home].set_index("player_id")["minutes"].to_dict()
        starts[home] = _period_starts(actions, roster[home], aliases, units[home], expected, tolerance_seconds)
    # Use copied tuples so closing a stint never changes an earlier observation.
    result, start, points = [], 0.0, Counter()
    context = {key: ordered.iloc[0].get(key) for key in ("game_id", "game_date", "season", "retrieved_at", "published_at",
                                                        "completed_at", "source", "revision")}

    def close(at):
        if at > start or points:
            result.append(context | {"start_seconds": start, "end_seconds": at,
                                     "home_team_id": team_ids[True], "away_team_id": team_ids[False],
                                     "home_players": tuple(sorted(units[True])), "away_players": tuple(sorted(units[False])),
                                     "home_points": points[team_ids[True]], "away_points": points[team_ids[False]],
                                     "lineup_type": "validated_substitution_reconstruction"})

    for period, events in period_events.items():
        start, finish = _elapsed_bounds(period)
        units = {home: team[period] for home, team in starts.items()}
        for at, event in _substitutions(events):
            if not start <= at <= finish:
                raise ValueError("The source action clock exceeds the period bounds")
            if isinstance(event, list):
                if any(row["team_id"] not in team_ids.values() for row in event):
                    raise ValueError("Substitution team is unavailable")
                close(at)
                for home, team_id in team_ids.items():
                    units[home] = _explicit_changes([row for row in event if row["team_id"] == team_id],
                                                    units[home], roster[home], aliases)
                start, points = at, Counter()
            elif event["made"] is True and event["shot_value"] in (1, 2, 3) and event["team_id"] in team_ids.values():
                points[event["team_id"]] += int(event["shot_value"])
        close(finish)
        points = Counter()
    for home, field in ((True, "home_points"), (False, "away_points")):
        if sum(row[field] for row in result) != sides[home]["pts"].sum():
            raise ValueError("Reconstructed lineup scoring disagrees with verified final player scores")
    expected = active.set_index("player_id")["minutes"].to_dict()
    if not _spent_minutes(result, expected, tolerance_seconds=tolerance_seconds):
        raise ValueError("Reconstructed minutes disagree with verified final playing time")
    return result


def common_units(stints, team_id, *, games=None, minimum_minutes=4):
    """Aggregate shared historical playing time and scoring for a matching team's units."""
    if stints.empty:
        return stints
    if {"home_team_id", "away_team_id"} - set(stints):
        raise ValueError("Missing historical lineup identities")
    home = stints.loc[stints.home_team_id.eq(team_id)]
    away = stints.loc[stints.away_team_id.eq(team_id)]
    fields = {"home_players": "players", "home_points": "points", "away_points": "points_allowed"}
    reverse = {"away_players": "players", "away_points": "points", "home_points": "points_allowed"}
    collect = []
    for side, names in ((home, fields), (away, reverse)):
        core = side.rename(columns=names)
        if not core.empty:
            collect.append(core[["game_id", "game_date", "players", "points", "points_allowed", "start_seconds", "end_seconds"]])
    if not collect:
        return pd.DataFrame()
    data = pd.concat(collect, ignore_index=True)
    if games:
        recent = data.sort_values(["game_date", "game_id"]).drop_duplicates("game_id").tail(games)
        data = data.loc[data["game_id"].isin(recent["game_id"])]
    data["players"] = data["players"].map(lambda unit: tuple(map(int, unit)))
    data["minutes"] = (data["end_seconds"] - data["start_seconds"]) / 60
    totals = data.groupby("players").agg(games=("game_id", "nunique"), minutes=("minutes", "sum"),
                                          points=("points", "sum"), points_allowed=("points_allowed", "sum"))
    totals["plus_minus"] = totals["points"] - totals["points_allowed"]
    return totals.loc[totals["minutes"].ge(minimum_minutes)].reset_index().sort_values("minutes", ascending=False)
