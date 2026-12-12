"""Bounded collection of verified NBA play-by-play and historical shot/defender data."""
from collections import Counter
from collections.abc import Mapping
from contextlib import nullcontext
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
from math import isfinite
import re
import tarfile

import pandas as pd
from requests import RequestException

from src.phase1.http import CollectionDeadline, CollectionStopped, Collector, ProviderCooldown
from src.phase1.pipeline import rows
from src.phase1.sources import ARCHIVE_URL as STATS_ARCHIVE_URL, source_metadata
from src.phase1.storage import job_lock, latest, latest_box, timestamp, utc_now
from src.phase1.validation import game_type_for_id
from src.phase2.usage import BudgetExceeded
from src.phase42.court import court_zone, normalize_coordinates

PBP_URL = "https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{game_id}.json"
ARCHIVE_REPO = "https://github.com/jsierrahoopshype/nba-data-archive"
ARCHIVE_URL = ARCHIVE_REPO + "/releases/download/{kind}/{kind}_{start}.tar.xz"
ARCHIVE_LICENSE = ARCHIVE_REPO + "/blob/main/LICENSE"
PUBLISHED_EVENTS_SOURCE = "billmill_game_events"
PUBLISHED_EVENT_COLUMNS = (
    "season", "game_id", "action_id", "period", "time", "team_id", "person_id", "action_type", "sub_type",
    "description", "shot_result", "is_field_goal", "shot_value", "shot_distance", "x", "y", "home_team_id",
    "away_team_id", "home_score", "away_score", "matches_box_score",
)
SOURCE_TYPES = {"shots": "shotdetail", "events": "nbastatsv3", "matchups": "matchups"}
TABLES = {name: f"advanced_{name}" for name in SOURCE_TYPES}
CHECKS = "advanced_checks"
MAX_ARCHIVE_BYTES = 32 * 1024 * 1024
MAX_MEMBER_BYTES = 180 * 1024 * 1024
VERIFIED_ASSETS = {
    ("2025", "shots"): "dcb6c29edda8463132ab62f63118b5cee80d751bcbee9ad98fa38ebe12e6d33c",
    ("2025", "events"): "790a01ea3f0b2f8335d96bd687e21501551fc8cdea3ada83457ee3208a940671",
    ("2025", "matchups"): "4c3ab0fb760f00238f6e9639761152a791b2f5a8eda3d14779f0bac41b7c92ef",
}
SOURCE_ERRORS = (RequestException, OSError, ValueError, KeyError, TypeError, tarfile.TarError)
RETRY_AFTER = timedelta(days=1)


def _int(value, minimum=0):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return int(number) if isfinite(number) and number.is_integer() and number >= minimum else None


def _positive(value):
    return _int(value, minimum=1)


def _float(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if isfinite(number) and number >= 0 else None


def _text(value):
    return value.strip() or None if isinstance(value, str) else None


def game_id(value):
    """Preserve the NBA's zero-padded game IDs in CSV and JSON formats."""
    raw = str(value).strip()
    if re.fullmatch(r"[0-9]{1,10}", raw):
        normalized = raw.zfill(10)
        if re.fullmatch(r"002[0-9]{7}", normalized):
            return normalized
    return None


def game_clock(value, period):
    if period is None or not isinstance(value, str):
        return None
    match = re.fullmatch(r"PT(?:(\d+)M)?(\d+(?:\.\d+)?)S", value)
    if match is None:
        return None
    seconds = int(match[1] or 0) * 60 + float(match[2])
    return seconds if float(match[2]) < 60 and 0 <= seconds <= (720 if period <= 4 else 300) else None


def _context(game, metadata, source_kind):
    return {key: game.get(key) for key in ("game_id", "game_date", "season", "tipoff_at", "completed_at")} | {
        "source": metadata["source"], "retrieved_at": metadata["retrieved_at"],
        "published_at": metadata.get("published_at"), "source_updated_at": metadata.get("source_updated_at"),
        "source_kind": source_kind, "license_url": ARCHIVE_LICENSE if source_kind == "historical_archive" else None,
    }


def _opponent(game, team):
    home, away = game["home_team_id"], game["away_team_id"]
    return away if team == home else home if team == away else None


def _shot(*, identity, period, seconds, person, team, game, value, made, x, y, distance, action,
          provider_zone=None, assisted_by=None):
    if None in (identity, period, seconds, person, team, value, made):
        return None
    x, y = normalize_coordinates(x, y)
    return {"event_id": identity, "period": period, "clock_seconds": seconds, "player_id": person,
            "team_id": team, "opponent_id": _opponent(game, team), "shot_value": value, "made": bool(made),
            "points": value if made else 0, "x": x, "y": y, "distance_ft": _float(distance),
            "zone": court_zone(x, y, value, provider_zone=provider_zone), "provider_zone": provider_zone,
            "action_type": action, "assisted_by": assisted_by}


def _stats_shot(row, game, player_teams):
    identity, person = _positive(row["GAME_EVENT_ID"]), _positive(row["PLAYER_ID"])
    team = _positive(row["TEAM_ID"])
    period = _positive(row["PERIOD"])
    minute, second = _int(row["MINUTES_REMAINING"]), _int(row["SECONDS_REMAINING"])
    seconds = game_clock(f"PT{minute}M{second}S", period) if minute is not None and second is not None else None
    value = {"2PT Field Goal": 2, "3PT Field Goal": 3}.get(row["SHOT_TYPE"])
    made = _int(row["SHOT_MADE_FLAG"])
    raw_date = str(row["GAME_DATE"])
    if (person is None or player_teams.get(person) != team or _opponent(game, team) is None
            or raw_date != str(game["game_date"]).replace("-", "") or made not in (0, 1)
            or _int(row["SHOT_ATTEMPTED_FLAG"]) != 1):
        return None
    return _shot(identity=identity, period=period, seconds=seconds, person=person, team=team, game=game, value=value,
                 made=made, x=row.get("LOC_X"), y=row.get("LOC_Y"), distance=row.get("SHOT_DISTANCE"),
                 action=_text(row.get("ACTION_TYPE")), provider_zone=_text(row.get("SHOT_ZONE_BASIC")))


def _optional_person(row, field, team, player_teams):
    value = _positive(row.get(field))
    return value if value in player_teams and (team is None or player_teams[value] == team) else None


def _event(row, game, player_teams):
    identity = _positive(row.get("actionId")) or _positive(row.get("orderNumber")) or _positive(row.get("actionNumber"))
    period, team = _positive(row.get("period")), _positive(row.get("teamId"))
    action = _text(row.get("actionType"))
    seconds = game_clock(row.get("clock"), period)
    if identity is None or action is None or seconds is None or (team is not None and _opponent(game, team) is None):
        return None
    player = _optional_person(row, "personId", team, player_teams)
    actual_team = player_teams.get(player)
    if actual_team is not None:
        team = actual_team
    result = _text(row.get("shotResult"))
    raw_value = _int(row.get("shotValue"))
    is_field_goal = _int(row.get("isFieldGoal")) == 1
    if is_field_goal and raw_value not in (2, 3):
        raw_value = {"2pt": 2, "3pt": 3}.get(action.casefold())
    subtype = _text(row.get("subType"))
    description = _text(row.get("description"))
    free_throw = action.casefold().replace(" ", "") == "freethrow"
    if free_throw and result is None and description is not None:
        result = "Missed" if description.upper().startswith("MISS ") else "Made"
    if free_throw:
        raw_value = 1
    shot_value = raw_value if raw_value in (1, 2, 3) and (is_field_goal or free_throw) else None
    made = result.casefold() == "made" if result is not None and result.casefold() in {"made", "missed"} else None
    score_home, score_away = _int(row.get("scoreHome")), _int(row.get("scoreAway"))
    possession = _positive(row.get("possession"))
    if _opponent(game, possession) is None:
        possession = None
    elapsed = 720 * min(period - 1, 4) + 300 * max(0, period - 5) + (720 if period <= 4 else 300) - seconds
    at = _text(row.get("timeActual"))
    if at:
        try:
            at = timestamp(at).isoformat()
        except ValueError:
            at = None
    opponent = _opponent(game, team)
    assist = _optional_person(row, "assistPersonId", team, player_teams) if team is not None else None
    event = {"event_id": identity, "period": period, "clock_seconds": seconds, "elapsed_seconds": elapsed,
             "event_time": at, "action_type": action, "sub_type": subtype, "description": description,
             "player_id": player, "team_id": team, "opponent_id": opponent, "possession_team_id": possession,
             "score_home": score_home, "score_away": score_away,
             "home_margin": score_home - score_away if None not in (score_home, score_away) else None,
             "shot_value": shot_value, "made": made, "free_throw": free_throw, "is_field_goal": is_field_goal,
             "assisted_by": assist, "referee_id": _positive(row.get("officialId")),
             "foul_drawn_by": _optional_person(row, "foulDrawnPersonId", opponent, player_teams) if opponent else None,
             "blocked_by": _optional_person(row, "blockPersonId", opponent, player_teams) if opponent else None,
             "steal_by": _optional_person(row, "stealPersonId", opponent, player_teams) if opponent else None}
    shot = (_shot(identity=identity, period=period, seconds=seconds, person=player, team=team, game=game,
                  value=shot_value, made=made, x=row.get("xLegacy"), y=row.get("yLegacy"),
                  distance=row.get("shotDistance"), action=subtype or action, assisted_by=assist)
            if is_field_goal else None)
    return event, shot


MATCHUP_COUNTS = {
    "attempts": "matchup_field_goals_attempted", "makes": "matchup_field_goals_made",
    "three_attempts": "matchup_three_pointers_attempted", "three_makes": "matchup_three_pointers_made",
    "ft_attempts": "matchup_free_throws_attempted", "ft_makes": "matchup_free_throws_made",
    "points": "player_points", "assists": "matchup_assists", "potential_assists": "matchup_potential_assists",
    "blocks": "matchup_blocks", "turnovers": "matchup_turnovers", "shooting_fouls": "shooting_fouls",
    "switches_on": "switches_on",
}


def _matchup(row, game, player_teams):
    defender, shooter = _positive(row["person_id"]), _positive(row["matchups_person_id"])
    defensive_team = _positive(row["team_id"])
    offensive_team = _opponent(game, defensive_team)
    if (offensive_team is None or player_teams.get(defender) != defensive_team or player_teams.get(shooter) != offensive_team
            or _int(row["home_team_id"]) != game["home_team_id"] or _int(row["away_team_id"]) != game["away_team_id"]):
        return None
    seconds = _float(row["matchup_minutes_sort"])
    possessions = _float(row["partial_possessions"])
    stats = {key: _int(row.get(field)) for key, field in MATCHUP_COUNTS.items()}
    for makes, tries in (("makes", "attempts"), ("three_makes", "three_attempts"), ("ft_makes", "ft_attempts")):
        if None not in (stats[makes], stats[tries]) and stats[makes] > stats[tries]:
            return None
    return stats | {"player_id": shooter, "defender_id": defender, "team_id": offensive_team,
                    "opponent_id": defensive_team, "minutes": seconds / 60 if seconds is not None else None,
                    "possessions": possessions, "player_name": _text(row.get("matchups_name_i")),
                    "defender_name": _text(row.get("name_i")), "pairing_type": "provider_observed"}


def _records(raw, parse, game, player_teams):
    known = {}
    for row in raw:
        record = parse(row, game, player_teams)
        if record is None:
            continue
        key = record["event_id"] if "event_id" in record else (record["player_id"], record["defender_id"])
        if key in known and known[key] != record:
            raise ValueError("Conflicting records share the same game key")
        known[key] = record
    return list(known.values())


def _play_by_play(raw, game, player_teams):
    events, shots = {}, []
    for row in raw:
        parsed = _event(row, game, player_teams)
        if parsed is None:
            continue
        event, shot = parsed
        key = event["event_id"]
        if key in events:
            if events[key] != event:
                raise ValueError("Two different plays have the same event ID")
            continue
        events[key] = event
        if shot:
            shots.append(shot)
    return [events[key] for key in sorted(events)], shots


def parse_play_by_play(payload, game, player_teams):
    """Validate a provider game and return normalized events and field-goal attempts."""
    bundle = payload["game"]
    if game_id(bundle.get("gameId")) != game["game_id"] or not isinstance(bundle.get("actions"), list):
        raise ValueError("Play-by-play does not match the selected NBA game")
    return _play_by_play(bundle["actions"], game, player_teams)


def _published_event_table(content):
    if len(content) > MAX_ARCHIVE_BYTES:
        raise ValueError("Published play-by-play exceeds the season file size limit")
    return pd.read_parquet(BytesIO(content), columns=list(PUBLISHED_EVENT_COLUMNS))


def _published_game_rows(group, game, player_teams):
    """Convert the publisher's elapsed seconds and coordinates without inventing tracking fields."""
    game_key, season = game["game_id"], game["season"]
    if game_type_for_id(game_key, season) is None:
        raise ValueError("Published game does not have a valid NBA season ID")
    end_year = int(season[:4]) + 1
    if (not group["game_id"].eq(game_key).all() or not group["season"].eq(end_year).all()
            or not group["home_team_id"].map(_positive).eq(game["home_team_id"]).all()
            or not group["away_team_id"].map(_positive).eq(game["away_team_id"]).all()):
        raise ValueError("Published game identifiers or teams disagree with the verified schedule")
    actions = []
    last_elapsed = -1.
    ordered = group.sort_values("action_id")
    if ordered["action_id"].duplicated().any():
        raise ValueError("Published game contains duplicate action IDs")
    for row in ordered.to_dict("records"):
        identity, period, elapsed = _positive(row["action_id"]), _positive(row["period"]), _float(row["time"])
        if identity is None or period is None or elapsed is None or elapsed < last_elapsed:
            raise ValueError("Published game has an invalid or out-of-order action clock")
        start = 720 * min(period - 1, 4) + 300 * max(0, period - 5)
        width = 720 if period <= 4 else 300
        left = round(start + width - elapsed, 6)
        if not 0 <= left <= width:
            raise ValueError("Published action clock is outside its period")
        minutes, seconds = divmod(left, 60)
        last_elapsed = elapsed
        actions.append({
            "actionId": identity, "period": period, "clock": f"PT{int(minutes)}M{seconds:.6f}S",
            "teamId": row["team_id"], "personId": row["person_id"], "actionType": _text(row["action_type"]) or "Unclassified",
            "subType": row["sub_type"], "description": row["description"], "shotResult": row["shot_result"],
            "shotValue": row["shot_value"], "isFieldGoal": int(row["is_field_goal"] is True),
            "xLegacy": row["x"], "yLegacy": row["y"], "shotDistance": row["shot_distance"],
            "scoreHome": row["home_score"], "scoreAway": row["away_score"],
        })
    events, shots = _play_by_play(actions, game, player_teams)
    if len(events) != len(actions):
        raise ValueError("Published game contains actions that could not be verified")
    valid_rotation = bool(group["matches_box_score"].eq(True).all())
    for event in events:
        event["publisher_rotation_verified"] = valid_rotation
    return events, shots


def _archive_table(content, kind, start):
    if len(content) > MAX_ARCHIVE_BYTES:
        raise ValueError("Archive exceeds the configured format size limit")
    with tarfile.open(fileobj=BytesIO(content), mode="r:xz") as archive:
        member = archive.next()
        expected = f"{SOURCE_TYPES[kind]}_{start}.csv"
        if member is None or member.name != expected or not member.isfile() or not 0 < member.size <= MAX_MEMBER_BYTES:
            raise ValueError("Archive does not contain the expected single-season CSV")
        with archive.extractfile(member) as file:
            data = pd.read_csv(file, dtype={"GAME_ID": str, "gameId": str, "game_id": str}, low_memory=False)
        if archive.next() is not None:
            raise ValueError("Archive contains unexpected files")
    key = {"shots": "GAME_ID", "events": "gameId", "matchups": "game_id"}[kind]
    return data.assign(_game_id=data[key].map(game_id))


def read_advanced(view, table, cutoff=None):
    """Read matching complete observations and select the best known revision per game."""
    name = TABLES.get(table, table)
    if name not in TABLES.values():
        raise ValueError(f"Unknown advanced table {table!r}")
    data = view.read(name)
    if data.empty:
        return data
    if cutoff is not None:
        from src.phase42.court import _known_before

        data = _known_before(data, cutoff)
        if "box_retrieved_at" in data:
            verified_at = pd.to_datetime(data["box_retrieved_at"], utc=True, format="mixed", errors="coerce")
            data = data.loc[data["box_retrieved_at"].isna() | verified_at.le(timestamp(cutoff))]
    if data.empty:
        return data
    # Prefer the direct feed for events and the richer historical shot-chart feed for shots.
    source_kind = "historical_archive" if name == TABLES["shots"] else "official_cdn"
    known = data[["game_id", "revision", "retrieved_at", "source_kind"]].drop_duplicates()
    known = known.assign(preferred=known["source_kind"].eq(source_kind)).sort_values(
        ["preferred", "retrieved_at"], kind="stable").drop_duplicates("game_id", keep="last")
    return data.merge(known[["game_id", "revision"]], on=["game_id", "revision"], validate="m:1")


def advanced_coverage(view):
    result = {}
    for kind in TABLES:
        records = read_advanced(view, kind)
        if records.empty:
            result[kind] = {"games": 0, "rows": 0, "seasons": []}
            continue
        result[kind] = {"games": int(records["game_id"].nunique()), "rows": len(records),
                        "seasons": sorted(records["season"].dropna().unique().tolist()),
                        "first_game": str(records["game_date"].min()), "last_game": str(records["game_date"].max())}
        if kind == "shots":
            result[kind]["located"] = int(records["zone"].notna().sum())
    from src.phase44.rotations import published_rotation_coverage

    if rotations := published_rotation_coverage(view):
        result["player rotations"] = rotations
    return result


def _response_meta(response, url, now, source_kind):
    retrieved = getattr(response, "collected_at", None) or now
    # Persist the stable archive URL rather than a signed GitHub storage redirect.
    meta = source_metadata(response, retrieved) | {"source": url}
    if source_kind == "historical_archive":
        meta["source_updated_at"] = None  # Object upload time is not event publication.
    return meta


def _audit(game, table, source_kind, state, now, count=0, revision=None, reason=None, skipped=0):
    return {"game_id": game["game_id"], "game_date": game["game_date"], "season": game["season"],
            "kind": table, "source_kind": source_kind, "state": state, "checked_at": timestamp(now).isoformat(),
            "row_count": count, "revision": revision, "reason": reason, "skipped_rows": skipped}


def _reason(error):
    if isinstance(error, RequestException) and error.response is not None:
        return f"Provider returned HTTP {error.response.status_code}"
    if isinstance(error, RequestException) and not isinstance(error, (CollectionDeadline, BudgetExceeded)):
        return type(error).__name__
    return str(error)


class AdvancedCollector:
    """Reuse the coordinator's managed HTTP connection and append-only game stores."""

    def __init__(self, http, store, *, now=utc_now):
        self.http, self.store, self.now = http, store, now

    def _locked(self, already_locked):
        return nullcontext() if already_locked else job_lock(self.store.root)

    def _final_inputs(self, games=None, season=None):
        view = self.store.view()
        schedule = latest(view.read("games"), ["game_id"])
        players, teams = latest_box(view, "players"), latest_box(view, "teams")
        if schedule.empty or players.empty or teams.empty:
            return {}, {}, {}, view.read(CHECKS)
        allowed = set(team for team, n in teams.groupby("game_id")["team_id"].nunique().items() if n == 2)
        schedule = schedule.loc[schedule["status"].eq("final") & schedule["game_id"].isin(allowed)]
        if games is not None:
            desired = set(item["game_id"] if isinstance(item, Mapping) else item for item in games)
            schedule = schedule.loc[schedule["game_id"].isin(desired)]
        if season is not None:
            schedule = schedule.loc[schedule["season"].eq(season)]
        indexed = {row["game_id"]: row for row in rows(schedule.sort_values(["game_date", "game_id"]))}
        players = players.loc[players["game_id"].isin(indexed), ["game_id", "player_id", "team_id"]]
        validated = {gid: dict(zip(fields["player_id"], fields["team_id"])) for gid, fields in players.groupby("game_id")}
        stats = ["pts", "fga", "retrieved_at"]
        scorecols = ["game_id", "team_id", *stats]
        team_stats = {gid: fields.set_index("team_id")[stats].to_dict("index") for gid, fields in
                      teams.loc[teams["game_id"].isin(indexed)].reindex(columns=scorecols).groupby("game_id")}
        return indexed, validated, team_stats, view.read(CHECKS)

    @staticmethod
    def _expected(kind, records, game, team_stats):
        if not records:
            return "No verified rows for this final game"
        if kind == "shots":
            attempts = Counter(row["team_id"] for row in records)
            if set(attempts) != set(team_stats):
                return "Shot records do not cover both final teams"
            if any(pd.notna(values["fga"]) and abs(attempts[team] - values["fga"]) > 2
                   for team, values in team_stats.items()):
                return "Shot attempts disagree with final team box scores"
        if kind == "events":
            scores = next((row for row in reversed(records) if None not in (row["score_home"], row["score_away"])), None)
            if scores is None:
                return "Play-by-play is missing a final score"
            for side in ("home", "away"):
                actual = team_stats[game[f"{side}_team_id"]]["pts"]
                if pd.notna(actual) and scores[f"score_{side}"] != actual:
                    return "Play-by-play score disagrees with final team box scores"
        return None

    def _persist(self, output, audits, kind, game, records, team_stats, meta, source_kind, digest, skipped):
        reason = self._expected(kind, records, game, team_stats)
        revision = sha256(f"{source_kind}/{game['game_id']}/{kind}/{digest}".encode()).hexdigest()
        audits.append(_audit(game, kind, source_kind, "unavailable" if reason else "available", self.now(),
                             len(records) if not reason else 0, revision if not reason else None, reason, skipped))
        if not reason:
            context = _context(game, meta, source_kind) | {"revision": revision}
            if source_kind == PUBLISHED_EVENTS_SOURCE:
                observed = [timestamp(team["retrieved_at"]) for team in team_stats.values() if pd.notna(team["retrieved_at"])]
                context["box_retrieved_at"] = max(observed).isoformat() if observed else None
            output[kind].extend(record | context for record in records)

    def _append(self, output, audits):
        tables = {TABLES[kind]: pd.DataFrame.from_records(data) for kind, data in output.items()}
        if audits:
            tables[CHECKS] = pd.DataFrame.from_records(audits)
        self.store.append(tables)
        return {kind: len(data) for kind, data in output.items()} | {
            "game_checks": len(audits), "available": sum(row["state"] == "available" for row in audits),
            "issues": [row for row in audits if row["state"] != "available"],
        }

    @staticmethod
    def _check_index(checks, source_kind):
        if checks.empty:
            return {}
        active = latest(checks.loc[checks["source_kind"].eq(source_kind)], ["game_id", "kind"])
        return {(row["game_id"], row["kind"]): row for row in rows(active)}

    def collect(self, games=None, *, limit=2, deadline=None, already_locked=False):
        """Collect missing current final events, subject to the shared NBA quota and cutoff."""
        if not 1 <= limit <= 10:
            raise ValueError("Set an incremental game limit from 1 to 10")
        source_kind = "official_cdn"
        with self._locked(already_locked):
            known, players, teams, checks = self._final_inputs(games)
            previous = self._check_index(checks, source_kind)
            pending = []
            for gid in reversed(known):
                record = previous.get((gid, "events"))
                if (gid in players and (record is None or
                        (record["state"] != "available" and timestamp(self.now()) - timestamp(record["checked_at"]) >= RETRY_AFTER))):
                    pending.append(gid)
                    if len(pending) == limit:
                        break
            output, audits = {"shots": [], "events": []}, []
            with self.http.batch(game_count=max(1, len(pending)), priority="optional"):
                for gid in pending:
                    game = known[gid]
                    url = PBP_URL.format(game_id=gid)
                    try:
                        response = self.http.get(url, deadline=deadline)
                        events, shots = parse_play_by_play(response.json(), game, players[gid])
                        meta = _response_meta(response, url, self.now(), source_kind)
                        digest = sha256(response.content).hexdigest()
                        for kind, data in (("events", events), ("shots", shots)):
                            self._persist(output, audits, kind, game, data, teams[gid], meta, source_kind, digest, 0)
                    except CollectionStopped:
                        break
                    except (CollectionDeadline, ProviderCooldown, BudgetExceeded) as error:
                        audits.append(_audit(game, "events", source_kind, "deferred", self.now(), reason=_reason(error)))
                        break
                    except SOURCE_ERRORS as error:
                        audits.append(_audit(game, "events", source_kind, "unavailable", self.now(), reason=_reason(error)))
                        if isinstance(error, RequestException) and error.response is not None and error.response.status_code in (401, 403):
                            break
            return self._append(output, audits)

    def collect_published(self, season, games=None, *, limit=10, deadline=None, already_locked=False, cache_root=None):
        """Recover verified events and located shots with one budgeted season-file request."""
        if not re.fullmatch(r"20[0-9]{2}-[0-9]{2}", str(season)) or int(season[-2:]) != (int(season[:4]) + 1) % 100:
            raise ValueError("Season must be formatted YYYY-YY")
        if type(limit) is not int or not 1 <= limit <= 1500:
            raise ValueError("Set a season import limit from 1 to 1500 games")
        source_kind = PUBLISHED_EVENTS_SOURCE
        outputs, audits = {"events": [], "shots": []}, []
        with self._locked(already_locked):
            known, players, teams, checks = self._final_inputs(games, season)
            previous = self._check_index(checks, source_kind)
            now = timestamp(self.now())
            wanted = {}
            for gid in reversed(known):
                pending = []
                for kind in outputs:
                    record = previous.get((gid, kind))
                    if record is None or (record["state"] != "available" and
                                          now - timestamp(record["checked_at"]) >= RETRY_AFTER):
                        pending.append(kind)
                if pending and gid in players:
                    wanted[gid] = pending
                    if len(wanted) == limit:
                        break
            if not wanted:
                return self._append(outputs, audits)
            url = STATS_ARCHIVE_URL.format(dataset="game_events", end_year=int(season[:4]) + 1)
            if cache_root is not None and (response := Collector.read_cached(cache_root, url)) is None:
                raise ValueError("No intact published season response exists in the requested cache")
            try:
                if cache_root is None:
                    with self.http.batch(game_count=len(wanted), priority="optional"):
                        response = self.http.get(url, shared=True, deadline=deadline)
                meta = _response_meta(response, url, self.now(), source_kind)
                raw = _published_event_table(response.content)
            except CollectionStopped:
                return self._append(outputs, audits)
            except (CollectionDeadline, ProviderCooldown, BudgetExceeded):
                return self._append(outputs, audits)
            except SOURCE_ERRORS as error:
                audits.extend(_audit(known[gid], kind, source_kind, "unavailable", now, reason=_reason(error))
                              for gid, kinds in wanted.items() for kind in kinds)
                return self._append(outputs, audits)
            groups = {gid: group for gid, group in raw.loc[raw["game_id"].isin(wanted)].groupby("game_id", sort=False)}
            digest = sha256(response.content).hexdigest()
            for gid, kinds in wanted.items():
                if deadline is not None and timestamp(self.now()) >= timestamp(deadline):
                    break
                game = known[gid]
                try:
                    group = groups.get(gid)
                    if group is None:
                        raise ValueError("Game is absent from the published season file")
                    events, shots = _published_game_rows(group, game, players[gid])
                    if reason := self._expected("events", events, game, teams[gid]):
                        raise ValueError(reason)
                    prepared = {"events": events, "shots": shots}
                    for kind in kinds:
                        self._persist(outputs, audits, kind, game, prepared[kind], teams[gid], meta, source_kind, digest, 0)
                except (ValueError, TypeError, KeyError) as error:
                    audits.extend(_audit(game, kind, source_kind, "unavailable", now, reason=str(error)) for kind in kinds)
            return self._append(outputs, audits)

    def backfill(self, season, *, kinds=("shots", "events", "matchups"), limit_games=None, already_locked=False,
                 files=None, retry_missing=False):
        """Read each historical season asset at most once, then append missing validated games."""
        match = re.fullmatch(r"(20[0-9]{2})-([0-9]{2})", str(season))
        if match is None or int(match[2]) != (int(match[1]) + 1) % 100:
            raise ValueError("Season must be formatted YYYY-YY")
        if (not kinds or len(set(kinds)) != len(kinds) or set(kinds) - SOURCE_TYPES.keys()
                or (limit_games is not None and not 1 <= limit_games <= 1500)):
            raise ValueError("Choose supported archives and a positive game limit up to 1500")
        source_kind = "historical_archive"
        with self._locked(already_locked):
            known, players, teams, checks = self._final_inputs(season=season)
            output, audits = {kind: [] for kind in kinds}, []
            previous = self._check_index(checks, source_kind)
            for kind in kinds:
                wanted = [gid for gid in reversed(known) if gid in players and ((gid, kind) not in previous
                          or previous[gid, kind]["state"] == "failed" or retry_missing
                          and previous[gid, kind]["state"] != "available")][:limit_games]
                if not wanted:
                    continue
                url = ARCHIVE_URL.format(kind=SOURCE_TYPES[kind], start=match[1])
                try:
                    if files is None:
                        with self.http.batch(game_count=len(wanted), priority="optional"):
                            response = self.http.get(url, shared=True)
                        content = response.content
                        meta = _response_meta(response, url, self.now(), source_kind)
                    else:
                        content = files[kind].read_bytes()
                        meta = {"source": url, "retrieved_at": timestamp(self.now()).isoformat()}
                    digest = sha256(content).hexdigest()
                    if files is not None and VERIFIED_ASSETS.get((match[1], kind)) != digest:
                        raise ValueError("Local file does not match a verified publisher checksum")
                    raw = _archive_table(content, kind, match[1])
                except CollectionStopped:
                    break
                except SOURCE_ERRORS as error:
                    audits.append(_audit(known[wanted[0]], kind, source_kind, "failed", self.now(), reason=_reason(error)))
                    continue
                found = set()
                for gid, group in raw.loc[raw["_game_id"].isin(wanted)].groupby("_game_id", sort=False):
                    found.add(gid)
                    game = known[gid]
                    records = group.to_dict("records")
                    try:
                        if kind == "events":
                            prepared, _ = _play_by_play(records, game, players[gid])
                        else:
                            prepared = _records(records, _stats_shot if kind == "shots" else _matchup, game, players[gid])
                        self._persist(output, audits, kind, game, prepared, teams[gid], meta, source_kind, digest,
                                      len(records) - len(prepared))
                    except (ValueError, TypeError, KeyError) as error:
                        audits.append(_audit(game, kind, source_kind, "unavailable", self.now(), reason=str(error)))
                audits.extend(_audit(known[gid], kind, source_kind, "unavailable", self.now(),
                                     reason="Game is absent from this season asset") for gid in wanted if gid not in found)
            return self._append(output, audits)
