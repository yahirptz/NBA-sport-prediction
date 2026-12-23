"""Date-locked NBA matchup profiles derived from local verified records."""

from collections import defaultdict
from math import isfinite

import numpy as np
import pandas as pd

from src.phase1.features import EASTERN
from src.phase1.storage import timestamp
from src.phase3.dataset import published_history
from src.phase42.advanced import read_advanced
from src.phase42.models import team_history

SCHEMA = "phase63-defense-v1"
COURT_ZONES = {
    "restricted_area": "Restricted area", "paint": "Paint outside restricted area",
    "midrange": "Midrange", "corner_three": "Corner threes",
    "above_break_three": "Above-the-break threes",
}
ZONE_GROUPS = {
    "restricted_area": "restricted_area", "paint": "paint", "short_midrange": "midrange",
    "long_midrange": "midrange", "left_corner_three": "corner_three", "right_corner_three": "corner_three",
    "left_wing_three": "above_break_three", "right_wing_three": "above_break_three",
    "above_break_three": "above_break_three",
}
THREE_ZONES = {"corner_three", "above_break_three"}
STAT_FIELDS = ("pts", "reb", "ast", "fg3m", "fta")
MIN_TEAM_GAMES, TEAM_PRIOR_GAMES = 5, 12
MIN_ROLE_GAMES, MIN_ROLE_MINUTES, ROLE_PRIOR_MINUTES = 5, 120, 240
MIN_SHOTS, PLAYER_ZONE_PRIOR, DEFENSE_ZONE_PRIOR = 30, 30, 45


def _number(value):
    return float(value) if pd.notna(value) and isfinite(value) else None


def _date(values):
    return pd.to_datetime(values.astype("string").str[:10], format="%Y-%m-%d", errors="coerce")


def _ratio(numerator, denominator):
    return numerator / denominator.where(denominator.gt(0))


def _prior(rows, keys, features, *, window, minimum, operation="mean", queries=None):
    """Build one cumulative observation per group/date, then look up strictly older dates."""
    totals = rows.groupby([*keys, "game_date"], observed=True, as_index=False)[list(features)].sum(min_count=1)
    totals = totals.sort_values([*keys, "game_date"], kind="stable").reset_index(drop=True)
    windowed = totals.groupby(list(keys), observed=True)[list(features)].rolling(window, min_periods=minimum)
    totals[list(features)] = getattr(windowed, operation)().reset_index(level=list(range(len(keys))), drop=True)
    search = (rows if queries is None else queries).loc[:, [*keys, "game_date"]].copy()
    search["_order"] = np.arange(len(search))
    joined = pd.merge_asof(search.sort_values("game_date"), totals.sort_values("game_date"),
                           on="game_date", by=list(keys), allow_exact_matches=False)
    return joined.sort_values("_order").set_axis(search.index)[list(features)]


def _team_observations(pairs, box_teams=None):
    if pairs.empty:
        return pd.DataFrame()
    tables = []
    for side, other in (("home", "away"), ("away", "home")):
        table = pd.DataFrame({"game_id": pairs.game_id, "game_date": pairs.game_date,
                              "team_id": pairs[f"{side}_team_id"].astype("int64"),
                              "opponent_id": pairs[f"{other}_team_id"].astype("int64"),
                              "home": side == "home", "neutral": pairs.neutral_site})
        ours = lambda field: pairs[f"{side}_{field}"]
        opponents = lambda field: pairs[f"{other}_{field}"]
        own_poss = ours("fga") + .44 * ours("fta") - ours("oreb") + ours("tov")
        opp_poss = opponents("fga") + .44 * opponents("fta") - opponents("oreb") + opponents("tov")
        table["box_possessions"] = (own_poss + opp_poss) / 2
        table["defensive_rebound_pct"] = _ratio(ours("dreb"), ours("dreb") + opponents("oreb"))
        table["personal_fouls_per100"] = 100 * _ratio(ours("pf"), opp_poss)
        for count, name in (("pts", "points_per100"), ("reb", "rebounds_per100"), ("ast", "assists_per100"),
                            ("fg3m", "three_makes_per100"), ("fta", "free_throw_attempts_per100"),
                            ("tov", "turnovers_per100")):
            table[f"ours_{name}"] = 100 * _ratio(ours(count), own_poss)
            table[f"allowed_{name}"] = 100 * _ratio(opponents(count), opp_poss)
        table["ours_efg"] = _ratio(ours("fgm") + .5 * ours("fg3m"), ours("fga"))
        table["allowed_efg"] = _ratio(opponents("fgm") + .5 * opponents("fg3m"), opponents("fga"))
        tables.append(table)
    games = pd.concat(tables, ignore_index=True)
    if box_teams is not None and {"game_id", "revision", "game_minutes"} <= set(box_teams):
        clocks = pairs[["game_id", "revision"]].merge(box_teams[["game_id", "revision", "game_minutes"]],
                                                       on=["game_id", "revision"], how="inner", validate="1:m")
        clocks = clocks.loc[clocks.game_minutes.ge(48)]
        durations = clocks.drop_duplicates().loc[lambda rows: ~rows.duplicated("game_id", keep=False)]
        games = games.merge(durations[["game_id", "game_minutes"]], on="game_id", how="left", validate="m:1")
        games["pace_per48"] = 48 * _ratio(games.box_possessions, games.game_minutes)
    offense = tuple(column for column in games if column.startswith("ours_"))
    histories = _prior(games, ["team_id"], offense, window=20, minimum=MIN_TEAM_GAMES,
                       queries=games[["opponent_id", "game_date"]].rename(columns={"opponent_id": "team_id"}))
    for field in offense:
        name = field.removeprefix("ours_")
        games[f"adjusted_{name}"] = games[f"allowed_{name}"] - histories[field]
    return games.sort_values(["game_date", "game_id"])


def _team_summary(team, league):
    result = {"sample_games": int(team.game_id.nunique()), "metrics": {}}
    if result["sample_games"] < MIN_TEAM_GAMES:
        return result
    for source in (column for column in team if column.startswith("allowed_") or column in
                   ("box_possessions", "pace_per48", "defensive_rebound_pct", "personal_fouls_per100")):
        name = source.removeprefix("allowed_")
        values = team[source].dropna()
        if len(values) < MIN_TEAM_GAMES:
            continue
        residual = team.get(f"adjusted_{name}", pd.Series(dtype=float)).dropna()
        baseline = league[source].mean()
        delta = residual.sum() / (len(residual) + TEAM_PRIOR_GAMES) if len(residual) >= MIN_TEAM_GAMES else None
        result["metrics"][name] = {"observed": _number(values.mean()), "league": _number(baseline),
                                   "adjusted": _number(baseline + delta) if delta is not None else None,
                                   "adjusted_delta": _number(delta), "games": len(values),
                                   "adjusted_games": len(residual)}
    return result


def _past_player_rates(boxes):
    fields = ("minutes", "fga", *STAT_FIELDS)
    if boxes.empty:
        return pd.DataFrame()
    fields = ("minutes", *dict.fromkeys(fields[1:]))
    rows = boxes.reindex(columns=["game_id", "game_date", "player_id", "opponent_id", "team_id", *fields]).copy()
    rows["game_date"] = _date(rows.game_date)
    rows = (rows.loc[rows.game_date.notna() & rows.player_id.notna() & rows.minutes.gt(0)]
            .sort_values(["game_date", "game_id"]).reset_index(drop=True))
    if rows.empty:
        return rows
    rows["player_id"] = rows.player_id.astype("int64")
    recent = _prior(rows, ["player_id"], fields, window=10, minimum=5, operation="sum")
    for field in fields[1:]:
        rows[f"prior_{field}_per_minute"] = _ratio(recent[field], recent.minutes)
    rows["role"] = _roles(rows.prior_ast_per_minute, rows.prior_reb_per_minute, rows.prior_fga_per_minute)
    for field in STAT_FIELDS:
        rows[f"adjusted_{field}"] = rows[field] - rows.minutes * rows[f"prior_{field}_per_minute"]
    return rows


def _roles(assists, rebounds, attempts):
    return np.select([assists.gt(.16), rebounds.gt(.25), attempts.gt(.45), assists.notna()],
                     ["creator", "rebounder", "scorer", "mixed"], default=None)


def _listed_positions(rosters, at):
    fields = ["player_id", "team_id", "position", "position_source", "retrieved_at"]
    if rosters.empty or not set(fields) <= set(rosters):
        return pd.DataFrame()
    result = rosters.loc[rosters.position.notna()].copy()
    retrieved = pd.to_datetime(result.retrieved_at, format="mixed", errors="coerce", utc=True)
    result["known_at"] = retrieved
    for column in ("available_at", "published_at"):
        if column in result:
            published = pd.to_datetime(result[column], format="mixed", errors="coerce", utc=True)
            raised = published.where(published.gt(result.known_at), result.known_at)
            result["known_at"] = raised.where(result[column].isna() | published.notna())
    result = result.loc[result.known_at.le(at) & result.player_id.notna() & result.team_id.notna()].copy()
    result["position"] = result.position.astype("string").str.upper().str.strip().map({
        "G": "guard", "GUARD": "guard", "PG": "guard", "SG": "guard",
        "F": "forward", "FORWARD": "forward", "SF": "forward", "PF": "forward",
        "C": "center", "CENTER": "center", "G-F": "guard-forward", "F-G": "guard-forward", "G/F": "guard-forward",
        "F-C": "forward-center", "C-F": "forward-center", "F/C": "forward-center",
    })
    result = result.loc[result.position.notna()].copy()
    result["game_date"] = result.known_at.dt.tz_convert(EASTERN).dt.normalize().dt.tz_localize(None)
    return result.sort_values("known_at").drop_duplicates(["game_date", "player_id", "team_id"], keep="last")


def _annotate_position(boxes, positions):
    if boxes.empty or positions.empty:
        return boxes.assign(position=None)
    keys = ["player_id", "team_id"]
    valid = boxes.loc[boxes.team_id.notna()].copy()
    valid["team_id"] = valid.team_id.astype("int64")
    positions = positions.astype({key: "int64" for key in keys})
    joined = pd.merge_asof(valid.sort_values("game_date"),
                           positions[[*keys, "game_date", "position"]].sort_values("game_date"),
                           by=keys, on="game_date", allow_exact_matches=False)
    return boxes.merge(joined[["game_id", "player_id", "position"]], on=["game_id", "player_id"],
                       how="left", validate="1:1")


def _role_sample(rows):
    games = int(rows.game_id.nunique())
    minutes = float(rows.minutes.sum())
    result = {"games": games, "minutes": minutes, "appearances": len(rows), "metrics": {}}
    if games < MIN_ROLE_GAMES or minutes < MIN_ROLE_MINUTES:
        return result
    for field in STAT_FIELDS:
        observed = rows.loc[rows[field].notna()]
        matched = observed.loc[observed[f"adjusted_{field}"].notna()]
        exposure = matched.minutes.sum()
        enough = matched.game_id.nunique() >= MIN_ROLE_GAMES and exposure >= MIN_ROLE_MINUTES
        result["metrics"][field] = {
            "observed_per36": _number(36 * observed[field].sum() / observed.minutes.sum()) if not observed.empty else None,
            "opponent_adjusted_delta_per36": _number(36 * matched[f"adjusted_{field}"].sum() /
                                                      (exposure + ROLE_PRIOR_MINUTES)) if enough else None,
            "adjusted_minutes": float(exposure), "adjusted_games": int(matched.game_id.nunique()),
        }
    return result


def _shot_observations(shots, *, receipt_day=False):
    if shots.empty:
        return pd.DataFrame()
    frame = shots.loc[shots.zone.isin(ZONE_GROUPS) & shots.player_id.notna() & shots.opponent_id.notna()].copy()
    frame["source_game_date"] = _date(frame.game_date)
    frame["game_date"] = frame.source_game_date
    if receipt_day:
        clocks = [frame.game_date]
        for field in ("retrieved_at", "published_at", "box_retrieved_at"):
            if field in frame:
                clock = pd.to_datetime(frame[field], format="mixed", errors="coerce", utc=True)
                clocks.append(clock.dt.tz_convert(EASTERN).dt.normalize().dt.tz_localize(None))
        frame["game_date"] = pd.concat(clocks, axis=1).max(axis=1)
    frame["zone"] = frame.zone.map(ZONE_GROUPS)
    return (frame.dropna(subset=["game_date"]).groupby(
        ["game_date", "source_game_date", "game_id", "player_id", "opponent_id", "zone"], observed=True, as_index=False)
        .agg(attempts=("made", "size"), makes=("made", "sum"), points=("points", "sum")))


def _adjusted_shot_observations(boxes):
    if boxes.empty:
        return boxes
    frame = boxes.copy()
    frame[["player_id", "opponent_id"]] = frame[["player_id", "opponent_id"]].astype("int64")
    fields = ("attempts", "points")
    league = _prior(frame, ["zone"], fields, window=120, minimum=5, operation="sum")
    players = _prior(frame, ["player_id", "zone"], fields, window=30, minimum=1, operation="sum")
    league_rate = league.points / league.attempts.where(league.attempts.ge(75))
    adjusted_shooter = (players.points.fillna(0) + PLAYER_ZONE_PRIOR * league_rate) / (
        players.attempts.fillna(0) + PLAYER_ZONE_PRIOR)
    frame["expected_points"] = adjusted_shooter * frame.attempts
    frame["delta_points"] = frame.points - frame.expected_points
    frame["matched_attempts"] = frame.attempts.where(frame.expected_points.notna(), 0)
    return frame


def _recent_zone_index(shots, field, windows):
    if shots.empty:
        return {}
    games = shots[[field, "game_id", "source_game_date"]].drop_duplicates().sort_values(["source_game_date", "game_id"])
    recent = games.groupby(field, sort=False, observed=True).tail(windows)
    frame = shots.merge(recent[[field, "game_id"]], on=[field, "game_id"], how="inner", validate="m:1")
    counts = (frame.groupby([field, "zone"], observed=True, as_index=False)
              .agg(attempts=("attempts", "sum"), makes=("makes", "sum"), points=("points", "sum"),
                   games=("game_id", "nunique"), delta_points=("delta_points", "sum"),
                   matched_attempts=("matched_attempts", "sum"), first_game=("source_game_date", "min"),
                   last_game=("source_game_date", "max")))
    return {(int(row[field]), row["zone"]): row for row in counts.to_dict("records")}


def _zone_rows(player, opponent, offense, allowed):
    player_support = sum(offense.get((player, zone), {}).get("attempts", 0) for zone in COURT_ZONES)
    for zone, label in COURT_ZONES.items():
        own = offense.get((player, zone), {})
        opposing = allowed.get((opponent, zone), {})
        row = {"zone": zone, "label": label}
        for data, prefix in ((own, "player"), (opposing, "opponent")):
            for key in ("attempts", "makes", "points", "games"):
                row[f"{prefix}_{key}"] = int(data.get(key, 0))
            row[f"{prefix}_fg_pct"] = data["makes"] / data["attempts"] if data else None
            for key in ("first_game", "last_game"):
                day = data.get(key)
                row[f"{prefix}_{key}_date"] = day.date().isoformat() if pd.notna(day) else None
        row["player_frequency"] = row["player_attempts"] / player_support if player_support else None
        matched = opposing.get("matched_attempts", 0)
        row["opponent_adjusted_attempts"] = int(matched)
        row["opponent_adjusted_delta_pps"] = (opposing["delta_points"] / (matched + DEFENSE_ZONE_PRIOR)
                                               if matched >= MIN_SHOTS else None)
        yield row


def _zone_summary(zones):
    player = sum(row["player_attempts"] for row in zones)
    opponent = sum(row["opponent_attempts"] for row in zones)
    result = {"player_attempts": player, "opponent_attempts": opponent,
              "compatibility_pps": None, "three_point_compatibility_pps": None}
    for group in ("player", "opponent"):
        result[f"{group}_last_game_date"] = max((row[f"{group}_last_game_date"] for row in zones
                                                if row.get(f"{group}_last_game_date")), default=None)
    covered = [row for row in zones if row["opponent_adjusted_delta_pps"] is not None]
    for key, entries, full in (("compatibility_pps", covered, zones),
                                ("three_point_compatibility_pps", [row for row in covered if row["zone"] in THREE_ZONES],
                                 [row for row in zones if row["zone"] in THREE_ZONES])):
        attempts = sum(row["player_attempts"] for row in entries)
        total = sum(row["player_attempts"] for row in full)
        if attempts >= MIN_SHOTS and attempts >= .65 * total:
            result[key] = sum(row["opponent_adjusted_delta_pps"] * row["player_attempts"] for row in entries) / attempts
    return result


def _defender_pairs(frame, opponent_player_ids, opponent_id):
    result = {"status": "unavailable", "confirmed_defender_id": None, "historical_pairs": [],
              "future_assignment": "unverified", "height_comparison": "unavailable",
              "inferred_primary_candidate_id": None, "rim_zone_for_pair": "unavailable"}
    if frame.empty or "pairing_type" not in frame:
        return result
    ids = set(opponent_player_ids)
    observed = frame.loc[frame.pairing_type.eq("provider_observed") &
                         (frame.defender_id.isin(ids) if ids else frame.opponent_id.eq(opponent_id))]
    pairs = []
    for defender_id, games in observed.groupby("defender_id", sort=False):
        possessions = games.possessions.sum(min_count=1)
        if not pd.notna(possessions) or possessions < 15:
            continue
        attempts = games.attempts.sum(min_count=1)
        makes = games.makes.sum(min_count=1)
        latest = games.sort_values("game_date").iloc[-1]
        value = lambda field: _number(games[field].sum(min_count=1)) if field in games else None
        name = latest.get("defender_name")
        threes, three_makes = value("three_attempts"), value("three_makes")
        blocks, switches = value("blocks"), value("switches_on")
        pairs.append({"defender_id": int(defender_id), "name": str(name) if pd.notna(name) else str(defender_id),
                      "sample_games": int(games.game_id.nunique()), "historical_partial_possessions": float(possessions),
                      "historical_minutes": value("minutes"), "attempts": _number(attempts), "makes": _number(makes),
                      "fg_pct": _number(makes / attempts) if attempts > 0 else None, "points": value("points"),
                      "three_attempts": threes, "three_makes": three_makes,
                      "three_fg_pct": three_makes / threes if threes and three_makes is not None else None,
                      "blocks": blocks, "switches_on": switches, "shooting_fouls": value("shooting_fouls"),
                      "blocks_per100_partial_possessions": 100 * blocks / possessions if blocks is not None else None,
                      "switches_per100_partial_possessions": 100 * switches / possessions if switches is not None else None,
                      "evidence_kind": "provider_observed_historical",
                      "future_matchup_candidate": "inferred_from_supplied_roster_and_history" if ids else None})
    result["historical_pairs"] = sorted(pairs, key=lambda row: -row["historical_partial_possessions"])[:6]
    if pairs:
        result["status"] = "verified_historical_pairings"
        foremost = result["historical_pairs"][0]
        if ids and foremost["sample_games"] >= 2 and foremost["historical_partial_possessions"] >= 25:
            result["inferred_primary_candidate_id"] = foremost["defender_id"]
    return result


class DefenseEvidence:
    """Reusable point-in-time local evidence for explicit player and analyst requests."""

    def __init__(self, cutoff, teams, players, positions, shots, matches):
        self.cutoff = timestamp(cutoff)
        self.teams, self.players, self.positions, self.matches = teams, players, positions, matches
        self.offense = _recent_zone_index(shots, "player_id", 25)
        self.allowed = _recent_zone_index(shots, "opponent_id", 25)
        self._team_cache = {}

    @classmethod
    def from_view(cls, view, *, cutoff, include_matchups=True):
        at = timestamp(cutoff)
        today = pd.Timestamp(at.tz_convert(EASTERN).date())
        teams = _team_observations(team_history(view, at), view.read("teams"))
        if not teams.empty:
            teams = teams.loc[teams.game_date.lt(today)]
        boxes = published_history(view, at)
        if not boxes.empty:
            boxes = boxes.loc[_date(boxes.game_date).ge(today - pd.Timedelta(days=400))]
        players = _past_player_rates(boxes)
        positions = _listed_positions(view.read("rosters"), at)
        players = _annotate_position(players, positions)
        shots = _adjusted_shot_observations(_shot_observations(read_advanced(view, "shots", at)))
        matches = read_advanced(view, "matchups", at) if include_matchups else pd.DataFrame()
        return cls(at, teams, players, positions, shots, matches)

    def zone_summary(self, player_id, opponent_id):
        return _zone_summary(list(_zone_rows(int(player_id), int(opponent_id), self.offense, self.allowed)))

    def _team(self, opponent):
        if opponent not in self._team_cache:
            parts = {"sample_games": 0, "metrics": {}, "box_source": "verified_final_boxes_possessions_estimated"}
            if not self.teams.empty:
                data = self.teams.loc[self.teams.team_id.eq(opponent)]
                league = self.teams.loc[self.teams.game_date.ge(self.teams.game_date.max() - pd.Timedelta(days=365))]
                overall = _team_summary(data.tail(25), league)
                home = _team_summary(data.loc[data.home & ~data.neutral].tail(25), league.loc[league.home & ~league.neutral])
                away = _team_summary(data.loc[~data.home & ~data.neutral].tail(25), league.loc[~league.home & ~league.neutral])
                parts |= overall | {"recent": _team_summary(data.tail(10), league), "home": home, "away": away}
            self._team_cache[opponent] = parts
        return self._team_cache[opponent]

    def for_player(self, *, player_id, team_id, opponent_id, home=None, opponent_player_ids=(), role=None):
        player, opponent, team = int(player_id), int(opponent_id), int(team_id)
        profile = self.players.loc[self.players.player_id.eq(player)].tail(10) if not self.players.empty else self.players
        if role is None and len(profile) >= 5:
            count = profile.minutes.sum()
            role = _roles(*(pd.Series([profile[field].sum() / count]) for field in ("ast", "reb", "fga")))[0]
        known = (self.positions.loc[self.positions.player_id.eq(player) & self.positions.team_id.eq(team)].tail(1)
                 if not self.positions.empty else self.positions)
        position = str(known.position.iat[0]) if not known.empty else None
        cohorts = {"role": role, "position": position, "role_source": "inferred_from_pregame_box_history" if role else None,
                   "position_source": str(known.position_source.iat[0]) if position else None,
                   "source": "verified_final_boxes_adjusted_for_player_prior_rates"}
        if not self.players.empty:
            allowed = self.players.loc[self.players.opponent_id.eq(opponent)]
            recent = allowed.game_id.drop_duplicates().tail(25)
            allowed = allowed.loc[allowed.game_id.isin(recent)]
            if role:
                cohorts["by_role"] = _role_sample(allowed.loc[allowed.role.eq(role)])
            if position:
                cohorts["by_position"] = _role_sample(allowed.loc[allowed.position.eq(position)])
        zones = list(_zone_rows(player, opponent, self.offense, self.allowed))
        historical = self.matches.loc[self.matches.player_id.eq(player)] if not self.matches.empty else self.matches
        defenders = _defender_pairs(historical, opponent_player_ids, opponent)
        if not self.positions.empty:
            opponent_positions = self.positions.loc[self.positions.team_id.eq(opponent)].drop_duplicates("player_id", keep="last")
            listed = opponent_positions.set_index("player_id").position.to_dict()
            for pair in defenders["historical_pairs"]:
                defender_position = listed.get(pair["defender_id"])
                pair["current_listed_position"] = defender_position
                pair["same_current_listed_position"] = position == defender_position if position and defender_position else None
        return {"schema": SCHEMA, "cutoff_at": self.cutoff.isoformat(), "team": self._team(opponent),
                "opponent_venue": ("away" if home else "home") if home is not None else None,
                "role": cohorts, "zones": zones, "zone_summary": _zone_summary(zones),
                "zone_source": "verified_located_shots_with_prior_shooter_adjustment",
                "defenders": defenders}
