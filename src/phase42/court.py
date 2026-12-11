"""Local shot zones and observed offense, defense, and lineup context."""
from math import hypot, isfinite

import numpy as np
import pandas as pd

from src.phase1.storage import timestamp

ZONES = (
    "restricted_area", "paint", "short_midrange", "long_midrange", "left_corner_three",
    "right_corner_three", "left_wing_three", "right_wing_three", "above_break_three", "backcourt",
)
ZONE_LABELS = dict(zip(ZONES, (
    "Restricted area", "Paint outside restricted area", "Short midrange", "Long midrange",
    "Left corner three", "Right corner three", "Left wing three", "Right wing three",
    "Above-the-break three", "Backcourt",
), strict=True))
SOURCE_ZONES = {
    "restricted area": "restricted_area",
    "in the paint (non-ra)": "paint",
    "left corner 3": "left_corner_three",
    "right corner 3": "right_corner_three",
    "backcourt": "backcourt",
}
PREGAME_TIMEZONE = "America/New_York"


def normalize_coordinates(x, y, *, units="tenths_feet"):
    """Return rim-relative lateral and downcourt feet, or a missing pair."""
    scale = {"tenths_feet": 10, "feet": 1}[units]
    try:
        lateral, depth = float(x) / scale, float(y) / scale
    except (TypeError, ValueError):
        return None, None
    if not (isfinite(lateral) and isfinite(depth) and abs(lateral) <= 25 and -5.25 <= depth <= 88.75):
        return None, None
    return lateral, depth


def court_zone(x, y, shot_value, *, provider_zone=None):
    """Classify a located shot with NBA zone labels preferred where supplied."""
    if x is None or y is None or shot_value not in (2, 3):
        return None
    native = SOURCE_ZONES.get(str(provider_zone).casefold())
    if native is not None:
        return native
    distance = hypot(x, y)
    if y > 41.75:
        return "backcourt"
    if shot_value == 3:
        side = "left" if x < 0 else "right"
        if abs(x) >= 22 and y < 8.95:
            return f"{side}_corner_three"
        return f"{side}_wing_three" if abs(x) >= 15 else "above_break_three"
    if str(provider_zone).casefold() == "mid-range":
        return "short_midrange" if distance < 16 else "long_midrange"
    if distance <= 4:
        return "restricted_area"
    if abs(x) <= 8 and y <= 13.75:
        return "paint"
    return "short_midrange" if distance < 16 else "long_midrange"


def _known_before(frame, cutoff):
    if cutoff is None or frame.empty:
        return frame
    at = timestamp(cutoff)
    observed = pd.Series(True, index=frame.index)
    for column in ("retrieved_at", "published_at"):
        if column in frame:
            value = pd.to_datetime(frame[column], format="mixed", errors="coerce", utc=True)
            known = value.le(at)
            if column == "published_at":
                known |= frame[column].isna()
            observed &= known
        elif column == "retrieved_at":
            observed &= False
    day = at.tz_convert(PREGAME_TIMEZONE).date().isoformat()
    earlier = frame["game_date"].astype(str).str[:10].lt(day)
    if "completed_at" in frame:
        complete = pd.to_datetime(frame["completed_at"], format="mixed", errors="coerce", utc=True)
        earlier = complete.le(at).where(complete.notna(), earlier)
    return frame.loc[observed & earlier]


def shot_window(shots, *, player_id=None, team_id=None, defense=False, games=None, season=None,
                cutoff=None, start=None, end=None):
    """Select observed located shots. Defensive shots belong to opponents."""
    result = _known_before(shots, cutoff)
    if result.empty:
        return result
    result = result.loc[result["zone"].isin(ZONES)].copy()
    if player_id is not None:
        result = result.loc[result["player_id"].eq(int(player_id))]
    if team_id is not None:
        identity = "opponent_id" if defense else "team_id"
        result = result.loc[result[identity].eq(int(team_id))]
    ordering = result["game_date"].astype(str).str[:10]
    if season is not None:
        result = result.loc[result["season"].eq(season)]
    if start is not None:
        result = result.loc[ordering.ge(str(start)[:10])]
    if end is not None:
        result = result.loc[ordering.le(str(end)[:10])]
    if games is not None and not result.empty:
        if isinstance(games, int) and games < 1:
            raise ValueError("Recent shot-game window must be positive")
        ids = (result.sort_values(["game_date", "game_id"]).drop_duplicates("game_id")["game_id"].tail(games)
               if isinstance(games, int) else set(games))
        result = result.loc[result["game_id"].isin(ids)]
    return result


def _aggregates(shots):
    prepared = shots.assign(three_made=shots["made"].astype(int) * shots["shot_value"].eq(3))
    return prepared.groupby("zone", sort=False).agg(
        attempts=("made", "size"), makes=("made", "sum"), three_made=("three_made", "sum"),
        points=("points", "sum"), games=("game_id", "nunique"),
    ).reindex(ZONES, fill_value=0)


def zone_profile(shots, *, player_id=None, team_id=None, defense=False, games=None, season=None,
                 cutoff=None, start=None, end=None, prior=30, league_min_attempts=75):
    """Compare a shot profile with like-zone league rates, with sample-aware shrinkage."""
    selected = shot_window(shots, player_id=player_id, team_id=team_id, defense=defense, games=games,
                           season=season, cutoff=cutoff, start=start, end=end)
    if selected.empty:
        return pd.DataFrame()
    if league_min_attempts < 1 or prior < 0:
        raise ValueError("Invalid zone comparison settings")
    league = shot_window(shots, season=season, cutoff=cutoff, start=start, end=end)
    if season is None and "season" in selected:
        league = league.loc[league["season"].isin(selected["season"].unique())]
    if player_id is not None:
        league = league.loc[league["player_id"].ne(int(player_id))]
    if team_id is not None:
        league = league.loc[league["opponent_id" if defense else "team_id"].ne(int(team_id))]
    result, baseline = _aggregates(selected), _aggregates(league)
    attempts = result["attempts"].replace(0, np.nan)
    league_attempts = baseline["attempts"].where(baseline["attempts"].ge(league_min_attempts))
    result["frequency"] = result["attempts"] / len(selected)
    result["fg_pct"] = result["makes"] / attempts
    result["efg_pct"] = (result["makes"] + 0.5 * result["three_made"]) / attempts
    result["points_per_attempt"] = result["points"] / attempts
    result["league_attempts"] = baseline["attempts"]
    result["league_frequency"] = baseline["attempts"] / len(league) if len(league) else np.nan
    result["league_pps"] = baseline["points"] / league_attempts
    result["shrunk_delta_pps"] = (result["points"] - result["league_pps"] * attempts) / (attempts + prior)
    result["zone_label"] = result.index.map(ZONE_LABELS)
    return result.rename_axis("zone").reset_index()


def matchup_zones(shots, player_id, opponent_id, **window):
    """Align the player's observed shot distribution and the opponent's observed defense."""
    offense = zone_profile(shots, player_id=player_id, **window)
    defense = zone_profile(shots, team_id=opponent_id, defense=True, **window)
    if offense.empty or defense.empty:
        return pd.DataFrame()
    return offense.merge(defense.drop(columns="zone_label"), on="zone", suffixes=("_player", "_allowed"), validate="1:1")


def zone_features(shots, player_id, opponent_id, cutoff, *, games=20, min_attempts=30):
    """Numerical fields from independently verified prior-game locations."""
    comparison = matchup_zones(shots, player_id, opponent_id, cutoff=cutoff, games=games)
    if comparison.empty or min(comparison["attempts_player"].sum(), comparison["attempts_allowed"].sum()) < min_attempts:
        return {}
    values = {"zone_player_attempts": int(comparison["attempts_player"].sum()),
              "zone_opponent_attempts": int(comparison["attempts_allowed"].sum())}
    indexed = comparison.set_index("zone")
    for feature, members in {"rim": ["restricted_area"], "corner": ["left_corner_three", "right_corner_three"],
                             "midrange": ["short_midrange", "long_midrange"]}.items():
        grouped = indexed.loc[members]
        values[f"{feature}_frequency"] = float(grouped["frequency_player"].sum())
        values[f"opponent_{feature}_frequency"] = float(grouped["frequency_allowed"].sum())
        defense = grouped.dropna(subset=["shrunk_delta_pps_allowed"])
        support = defense["attempts_allowed"].sum()
        if support:
            values[f"opponent_{feature}_delta_pps"] = float(np.average(
                defense["shrunk_delta_pps_allowed"], weights=defense["attempts_allowed"]))
    chosen = comparison.dropna(subset=["shrunk_delta_pps_allowed"])
    if not chosen.empty:
        values["zone_compatibility"] = float((chosen["frequency_player"] * chosen["shrunk_delta_pps_allowed"]).sum())
    return values


def defender_profile(matches, *, player_id=None, defender_id=None, cutoff=None, minimum_possessions=15):
    """Aggregate provider-observed defender pairings with their exposure."""
    frame = _known_before(matches, cutoff)
    if frame.empty:
        return frame
    if player_id is not None:
        frame = frame.loc[frame["player_id"].eq(int(player_id))]
    if defender_id is not None:
        frame = frame.loc[frame["defender_id"].eq(int(defender_id))]
    totals = frame.groupby(["player_id", "defender_id"]).agg(
        games=("game_id", "nunique"), possessions=("possessions", lambda x: x.sum(min_count=1)),
        minutes=("minutes", lambda x: x.sum(min_count=1)), attempts=("attempts", lambda x: x.sum(min_count=1)),
        makes=("makes", lambda x: x.sum(min_count=1)), points=("points", lambda x: x.sum(min_count=1)),
    ).reset_index()
    totals = totals.loc[totals["possessions"].ge(minimum_possessions)].copy()
    totals["fg_pct"] = totals["makes"] / totals["attempts"].replace(0, np.nan)
    return totals.sort_values("possessions", ascending=False)


def _fraction(numerator, denominator):
    return numerator / denominator.where(denominator.gt(0))


def team_game_profile(team_boxes, *, team_id=None, games=None, season=None, home=None, cutoff=None):
    """Join both validated final team boxes and derive pace and shooting context."""
    data = _known_before(team_boxes, cutoff)
    if data.empty:
        return data
    if season is not None:
        data = data.loc[data["season"].eq(season)]
    counts = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
              "tov", "stl", "blk", "pf")
    metadata = ["game_id", "game_date", "season", "team_id", "opponent_id", "home", "game_minutes", "possessions",
                "off_rating", "def_rating", "pace"]
    own = data.reindex(columns=[*metadata, *counts])
    opponent = data.reindex(columns=["game_id", "team_id", "possessions", *counts]).rename(
        columns={field: f"opp_{field}" for field in ("possessions", *counts)} | {"team_id": "opponent_id"})
    profile = own.merge(opponent, on=["game_id", "opponent_id"], validate="1:1")
    if team_id is not None:
        profile = profile.loc[profile["team_id"].eq(int(team_id))]
    if home is not None:
        profile = profile.loc[profile["home"].eq(bool(home))]
    profile = profile.sort_values(["game_date", "game_id"])
    if games is not None:
        if games <= 0:
            raise ValueError("Team-game window must be positive")
        profile = profile.groupby("team_id", sort=False).tail(games)
    for side in ("", "opp_"):
        p = lambda metric: profile[f"{side}{metric}"]
        profile[f"{side}fg2m"] = p("fgm") - p("fg3m")
        profile[f"{side}fg2a"] = p("fga") - p("fg3a")
        profile[f"{side}fg_pct"] = _fraction(p("fgm"), p("fga"))
        profile[f"{side}fg3_pct"] = _fraction(p("fg3m"), p("fg3a"))
        profile[f"{side}three_rate"] = _fraction(p("fg3a"), p("fga"))
        profile[f"{side}free_throw_rate"] = _fraction(p("fta"), p("fga"))
        profile[f"{side}efg_pct"] = _fraction(p("fgm") + .5 * p("fg3m"), p("fga"))
        profile[f"{side}ts_pct"] = _fraction(p("pts"), 2 * (p("fga") + .44 * p("fta")))
        profile[f"{side}estimated_possessions"] = p("fga") + .44 * p("fta") - p("oreb") + p("tov")
        profile[f"{side}rating_possessions"] = p("possessions").where(p("possessions").gt(0), p("estimated_possessions"))
    profile["possession_source"] = np.where(profile["possessions"].gt(0) & profile["opp_possessions"].gt(0),
                                             "verified_box", "includes_box_estimate")
    profile["offensive_rating"] = profile["off_rating"].combine_first(
        100 * _fraction(profile["pts"], profile["rating_possessions"]))
    profile["defensive_rating"] = profile["def_rating"].combine_first(
        100 * _fraction(profile["opp_pts"], profile["opp_rating_possessions"]))
    profile["net_rating"] = profile["offensive_rating"] - profile["defensive_rating"]
    possessions = .5 * (profile["rating_possessions"] + profile["opp_rating_possessions"])
    profile["pace_estimate"] = 48 * _fraction(possessions, profile["game_minutes"])
    profile["pace_per_48"] = profile["pace"].combine_first(profile["pace_estimate"])
    profile["oreb_pct"] = _fraction(profile["oreb"], profile["oreb"] + profile["opp_dreb"])
    profile["dreb_pct"] = _fraction(profile["dreb"], profile["dreb"] + profile["opp_oreb"])
    profile["assisted_fgm_share"] = _fraction(profile["ast"], profile["fgm"])
    profile["turnovers_per_100"] = 100 * _fraction(profile["tov"], profile["rating_possessions"])
    profile["forced_turnovers_per_100"] = 100 * _fraction(profile["opp_tov"], profile["opp_rating_possessions"])
    return profile


def role_archetypes(player_boxes, *, cutoff=None, minimum_games=12, prior=20):
    """Summarize observed styles from per-minute production with league shrinkage."""
    boxes = _known_before(player_boxes, cutoff)
    if boxes.empty:
        return pd.DataFrame()
    if "played" in boxes:
        boxes = boxes.loc[boxes["played"].eq(True)]
    stats = {"fga": "shot_volume", "fg3a": "perimeter_shooting", "fta": "free_throw_volume",
             "ast": "playmaking", "reb": "rebounding", "blk": "rim_activity"}
    required = {"game_id", "player_id", "minutes", *stats}
    if not required <= set(boxes):
        return pd.DataFrame()
    rollup = boxes.groupby("player_id").agg(
        games=("game_id", "nunique"), minutes=("minutes", "sum"),
        **{name: (field, "sum") for field, name in stats.items()},
    )
    rollup = rollup.loc[rollup["games"].ge(minimum_games) & rollup["minutes"].gt(0)].copy()
    if rollup.empty:
        return rollup.reset_index()
    names = list(stats.values())
    league_rate = rollup[names].sum() / rollup["minutes"].sum()
    adjusted = rollup[names].add(prior * league_rate).div(rollup["minutes"] + prior, axis=0) * 36
    ranks = adjusted.rank(pct=True)
    rollup[names] = adjusted
    rollup["primary_style"] = ranks.idxmax(axis=1).where(ranks.max(axis=1).ge(.7), "mixed")
    return rollup.reset_index()
