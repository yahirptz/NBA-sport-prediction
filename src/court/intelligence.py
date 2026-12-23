"""Local advanced shooting, team profiles, and matchup visualizations."""
from math import atan2, cos, sin

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.court.components import empty, metric_tiles, number, pct, section
from src.court.data import TEAMS
from src.phase1.storage import ParquetView
from src.phase1.validation import TEAM_IDS
from src.phase42.advanced import read_advanced
from src.phase42.court import defender_profile, matchup_zones, role_archetypes, shot_window, zone_profile
from src.phase42.rotation import LINEUP_CHECKS, LINEUP_STINTS, common_units, read_lineups


@st.cache_resource(max_entries=9, show_spinner=False)
def _advanced(marks, kind):
    return read_advanced(ParquetView(marks), kind)


def advanced_table(data, kind):
    table = f"advanced_{kind}.parquet"
    marks = tuple(path for path in data.view.commits if (path / table).is_file())
    return _advanced(marks, kind)


def _court_lines():
    shapes = {
        "Boundary": [(-25, 41.75), (-25, -5.25), (25, -5.25), (25, 41.75)],
        "Lane": [(-8, -5.25), (-8, 13.75), (8, 13.75), (8, -5.25)],
        "Rim": [(.75 * cos(a), .75 * sin(a)) for a in np.linspace(0, 2 * np.pi, 35)],
        "Restricted area": [(4 * cos(a), 4 * sin(a)) for a in np.linspace(0, np.pi, 50)],
        "Free throw circle": [(6 * cos(a), 13.75 + 6 * sin(a)) for a in np.linspace(0, 2 * np.pi, 70)],
    }
    radius = 23.75
    corner = (radius**2 - 22**2)**.5
    angle = atan2(corner, 22)
    shapes["Three-point line"] = [(22, -5.25), *[(radius * cos(a), radius * sin(a))
                                      for a in np.linspace(angle, np.pi - angle, 70)], (-22, -5.25)]
    return pd.DataFrame([{"Segment": name, "Order": index, "X": x, "Y": y}
                         for name, points in shapes.items() for index, (x, y) in enumerate(points)])


def _court_map(frame, metric, *, key):
    if frame.empty:
        empty("Shot locations unavailable", "The selected player or team has no verified attempts in this window.")
        return
    visible = frame.loc[frame.x.between(-25, 25, inclusive="left") & frame.y.between(-5.25, 41.75, inclusive="left")]
    if visible.empty:
        empty("No half-court coordinates", "Unlocated and backcourt attempts are included separately in the zone counts.")
        return
    bins = visible.assign(X=np.floor(visible.x / 2.5) * 2.5, Y=np.floor((visible.y + 5.25) / 2.5) * 2.5 - 5.25)
    squares = bins.groupby(["X", "Y"]).agg(Attempts=("made", "size"), Makes=("made", "sum")).reset_index()
    squares["X2"], squares["Y2"] = squares.X + 2.5, squares.Y + 2.5
    squares["FG%"] = squares.Makes / squares.Attempts
    x_scale, y_scale = alt.Scale(domain=[-25, 25], nice=False), alt.Scale(domain=[-5.25, 41.75], nice=False)
    legend = alt.Legend(format=".0%" if metric == "Efficiency" else "d")
    value = "FG%" if metric == "Efficiency" else "Attempts"
    tile = alt.Chart(squares).mark_rect(clip=True).encode(
        x=alt.X("X:Q", axis=None, scale=x_scale), x2="X2:Q",
        y=alt.Y("Y:Q", axis=None, scale=y_scale), y2="Y2:Q",
        color=alt.Color(f"{value}:Q", scale=alt.Scale(scheme="tealblues"), legend=legend),
        tooltip=["Attempts:Q", "Makes:Q", alt.Tooltip("FG%:Q", format=".1%")])
    outline = alt.Chart(_court_lines()).mark_line(color="#b9cbe4", opacity=.7, strokeWidth=1, clip=True).encode(
        x=alt.X("X:Q", axis=None, scale=x_scale), y=alt.Y("Y:Q", axis=None, scale=y_scale), detail="Segment:N", order="Order:Q")
    st.altair_chart((tile + outline).properties(height=310), width="stretch", key=key)
    st.caption(f"{len(visible):,} located half-court attempts · Rim-relative feet. Hover to see attempts and makes.")


def _zones_tab(profiles):
    if profiles.empty:
        return
    frame = profiles.loc[profiles.attempts.gt(0), ["zone_label", "attempts", "makes", "frequency", "fg_pct", "efg_pct",
                                                  "points_per_attempt", "league_attempts", "shrunk_delta_pps"]]
    st.dataframe(frame.rename(columns={"zone_label": "Zone", "attempts": "Attempts", "makes": "Made",
                   "frequency": "Shot share", "fg_pct": "FG%", "efg_pct": "eFG%", "points_per_attempt": "Points/shot",
                   "league_attempts": "League attempts", "shrunk_delta_pps": "Points/shot vs zone baseline"}).round(3),
                 hide_index=True, width="stretch")
    st.caption("The zone comparison shrinks small samples toward the league rate for that zone.")


def _window(data, frame, key):
    seasons = sorted(frame.season.dropna().unique(), reverse=True)
    options = {"Last 5 games": 5, "Last 10 games": 10, "Last 20 games": 20}
    options.update({f"Season {year}": year for year in seasons})
    options["Custom dates"] = "custom"
    selected = st.selectbox("Shot sample", options, index=2, key=f"{key}_period")
    value = options[selected]
    window = {"cutoff": data.now}
    if value == "custom":
        dates = pd.to_datetime(frame.game_date, errors="coerce")
        chosen = st.date_input("Start and end dates", value=(dates.min().date(), dates.max().date()), key=f"{key}_dates")
        if len(chosen) == 2:
            window |= {"start": chosen[0], "end": chosen[1]}
    elif isinstance(value, int):
        window["games"] = value
    else:
        window["season"] = value
    return window


@st.cache_resource(max_entries=1, show_spinner=False)
def _adjusted_defense(commits, cutoff):
    from src.phase63.defense import DefenseEvidence

    return DefenseEvidence.from_view(ParquetView(commits), cutoff=cutoff, include_matchups=False)


def _adjusted_zones(data, player_id, opponent):
    evidence = _adjusted_defense(tuple(data.view.commits), data.now.floor("10min").isoformat())
    summary = evidence.zone_summary(player_id, TEAM_IDS[opponent])
    if not summary["player_attempts"] or summary["compatibility_pps"] is None:
        empty("Insufficient matched zone data", "The adjustment needs both player shot volume and verified opponent shots by zone.")
        return
    metrics = [("Located player attempts", summary["player_attempts"]),
               ("Opponent points per shot change", f'{summary["compatibility_pps"]:+.3f}')]
    if summary["three_point_compatibility_pps"] is not None:
        metrics.append(("Opponent points per three-point attempt change", f'{summary["three_point_compatibility_pps"]:+.3f}'))
    metric_tiles(metrics)
    st.caption("The estimate weights each zone by the player's shot mix and adjusts opponent results for shooter strength. "
               "Small samples are weighted toward the zone average.")


def render_shooting(data, player_id, opponent=None):
    shots = advanced_table(data, "shots")
    if shots.empty:
        empty("Verified shot locations are unavailable", "Import the verified historical shot archive to view court analysis.")
        return
    key = f"p42_player_court_{player_id}"
    window = _window(data, shots, key)
    metric = st.radio("Show", ["Frequency", "Efficiency"], horizontal=True, key=f"{key}_metric")
    profile = shot_window(shots, player_id=player_id, **window)
    _court_map(profile, metric, key=key)
    _zones_tab(zone_profile(shots, player_id=player_id, **window))
    if opponent in TEAM_IDS:
        team = TEAM_IDS[opponent]
        section(f"{opponent} defense", "Opponent shots allowed from the same reporting window")
        opposing = shot_window(shots, team_id=team, defense=True, **window)
        _court_map(opposing, metric, key=f"{key}_defense")
        aligned = matchup_zones(shots, player_id, team, **window)
        if not aligned.empty:
            selected = aligned.loc[aligned.attempts_player.gt(0), ["zone_label", "attempts_player", "frequency_player",
                                                                      "attempts_allowed", "shrunk_delta_pps_allowed"]]
            st.dataframe(selected.rename(columns={"zone_label": "Zone", "attempts_player": "Player attempts",
                "frequency_player": "Player shot share", "attempts_allowed": "Defense attempts allowed",
                "shrunk_delta_pps_allowed": "Defense points/shot vs zone baseline"}).round(3), hide_index=True)
        if st.toggle("Show opponent-adjusted shot compatibility", key=f"{key}_compatibility"):
            _adjusted_zones(data, player_id, opponent)
    show_defenders = st.toggle("Show observed defender pairings", key=f"{key}_defenders")
    if show_defenders:
        perspective = st.radio("Matchup role", ("As scorer", "As defender"), horizontal=True, key=f"{key}_matchup_role")
        field, other = ("player_id", "defender_id") if perspective == "As scorer" else ("defender_id", "player_id")
        matched = defender_profile(advanced_table(data, "matchups"), **{field: player_id}, cutoff=data.now)
        if matched.empty:
            empty("No supported individual matchup", "A pairing needs at least 15 recorded matchup possessions.")
        else:
            names = data.player_directory(data.records(data.slate()))
            matched["Defender" if other == "defender_id" else "Scorer"] = [names.get(pid, f"NBA ID {pid}") for pid in matched[other]]
            st.dataframe(matched.drop(columns=["player_id", "defender_id"]).head(20).round(2), hide_index=True)
        st.caption("These are recorded matchup possessions. Future defensive assignments are unavailable.")


def render_team_court(data, team):
    shots = advanced_table(data, "shots")
    if shots.empty:
        empty("Verified court data are unavailable", "Import the historical shot archive to enable this view.")
        return
    key = f"p42_team_court_{team}"
    window = _window(data, shots, key)
    defense = st.radio("Perspective", ("Offense", "Defense"), horizontal=True, key=f"{key}_side") == "Defense"
    metric = st.radio("Show", ["Frequency", "Efficiency"], horizontal=True, key=f"{key}_stat")
    target = TEAM_IDS[team]
    _court_map(shot_window(shots, team_id=target, defense=defense, **window), metric, key=key)
    _zones_tab(zone_profile(shots, team_id=target, defense=defense, **window))


@st.cache_resource(max_entries=30, show_spinner=False)
def _lineups(marks, team_id):
    return read_lineups(ParquetView(marks), team_id=team_id)


def render_team_lineups(data, team):
    marks = tuple(path for path in data.view.commits if any(
        (path / f"{table}.parquet").is_file() for table in (LINEUP_STINTS, LINEUP_CHECKS)))
    stints = _lineups(marks, TEAM_IDS[team])
    if stints.empty:
        empty("Verified five-player units are unavailable", "This view needs team box scores and validated substitution history.")
        return
    stop = pd.Timestamp(data.now)
    known = stints.loc[pd.to_datetime(stints.derived_at, utc=True, format="mixed").le(stop)
                      & pd.to_datetime(stints.evidence_available_at, utc=True).le(stop)]
    if known.empty:
        empty("Verified five-player units are unavailable", "Select a later analysis date to see the archived reconstructions.")
        return
    section("Historical five-player units")
    windows = {"Last 5 verified games": 5, "Last 10 verified games": 10, "Last 20 verified games": 20}
    windows.update({season: season for season in sorted(known.season.unique(), reverse=True)})
    window = windows[st.selectbox("Lineup sample", windows, index=2, key=f"p42_rotations_{team}")]
    games = window if isinstance(window, int) else None
    if games is None:
        known = known.loc[known.season.eq(window)]
    units = common_units(known, TEAM_IDS[team], games=games, minimum_minutes=4)
    if units.empty:
        empty("Limited minutes together", "A five-player unit needs at least four verified minutes in this window.")
        return
    names = data.player_directory(data.records(data.slate()))
    missing = {pid for combo in units.players for pid in combo if pid not in names}
    if missing:
        (boxes,) = data.tables("players", box=True)
        if not boxes.empty:
            historical = boxes.loc[boxes.player_id.isin(missing)].drop_duplicates("player_id", keep="last")
            names.update(zip(historical.player_id, historical.player_name))
    units["Players"] = [" · ".join(names.get(pid, f"NBA ID {pid}") for pid in combo) for combo in units.players]
    fields = {"Players": "Players", "games": "Games", "minutes": "Minutes", "points": "Points",
              "points_allowed": "Points allowed", "plus_minus": "Plus/minus"}
    st.dataframe(units[list(fields)].rename(columns=fields).round(1).head(30), hide_index=True, width="stretch")
    sample = min(int(known.game_id.nunique()), games) if games else int(known.game_id.nunique())
    st.caption(f"{sample} verified games. Historical lineups reconcile observed substitutions, player box minutes, and final scores.")


def _ratio(a, b):
    return float(a / b) if pd.notna(a) and pd.notna(b) and b > 0 else None


def team_box_profile(frame):
    """Compute normalized on-court rates from complete paired historical boxes."""
    if frame.empty:
        return {}
    sums = frame.select_dtypes(include="number").sum(min_count=1)
    value = sums.get
    estimate = frame.get("fga", np.nan) + .44 * frame.get("fta", np.nan) + frame.get("tov", np.nan) - frame.get("oreb", np.nan)
    defense = frame.get("fga_allowed", np.nan) + .44 * frame.get("fta_allowed", np.nan) + frame.get("tov_allowed", np.nan) - frame.get("oreb_allowed", np.nan)
    possession = (estimate + defense) / 2
    possession = possession.where(possession.gt(0)) if isinstance(possession, pd.Series) else pd.Series(dtype=float)
    complete = frame.loc[possession.notna()] if len(possession) else frame.iloc[:0]
    pace = possession.mean() if len(complete) else None
    if len(complete) == len(frame) and "game_minutes" in frame and frame.game_minutes.gt(0).all():
        pace = (48 * possession / frame.game_minutes).mean()
    points, allowed = value("pts", np.nan), value("pts_allowed", np.nan)
    fg, fga, threes, fta = (value(key, np.nan) for key in ("fgm", "fga", "fg3m", "fta"))
    against_fg, against_fga, against_three = (value(key, np.nan) for key in ("fgm_allowed", "fga_allowed", "fg3m_allowed"))
    off_rating = _ratio(100 * complete.pts.sum(), possession.sum()) if len(complete) else None
    def_rating = _ratio(100 * complete.pts_allowed.sum(), possession.sum()) if len(complete) else None
    return {"Verified games": len(frame), "Points/game": _ratio(points, len(frame)),
            "Points allowed/game": _ratio(allowed, len(frame)), "Estimated pace": pace,
            "Estimated offense per 100 possessions": off_rating, "Estimated defense per 100 possessions": def_rating,
            "Estimated net rating": off_rating - def_rating if off_rating is not None and def_rating is not None else None,
            "Effective FG%": _ratio(fg + .5 * threes, fga), "True shooting %": _ratio(points, 2 * (fga + .44 * fta)),
            "Three-point attempt rate": _ratio(value("fg3a", np.nan), fga), "Free-throw rate": _ratio(fta, fga),
            "Opponent effective FG%": _ratio(against_fg + .5 * against_three, against_fga),
            "Offensive rebound share": _ratio(value("oreb", np.nan), value("oreb", np.nan) + value("dreb_allowed", np.nan)),
            "Defensive rebound share": _ratio(value("dreb", np.nan), value("dreb", np.nan) + value("oreb_allowed", np.nan)),
            "Opponent free-throw attempts/game": _ratio(value("fta_allowed", np.nan), len(frame)),
            "Opponent rebounds/game": _ratio(value("reb_allowed", np.nan), len(frame)),
            "Opponent assists/game": _ratio(value("ast_allowed", np.nan), len(frame)),
            "Opponent made threes/game": _ratio(against_three, len(frame))}


def render_team_efficiency(data, team, *, key=None):
    frame = data.team_history(team)
    if frame.empty:
        return
    season = frame.season.iloc[-1] if "season" in frame else None
    options = {"Last 5": frame.tail(5), "Last 10": frame.tail(10), "Last 20": frame.tail(20)}
    if season:
        season_games = frame.loc[frame.season.eq(season)]
        options[f"{season} season"] = season_games
        if "home" in frame:
            options["Season home"] = season_games.loc[season_games.home.eq(True)]
            options["Season away"] = season_games.loc[season_games.home.eq(False)]
    section(f"{TEAMS.get(team, team)} efficiency")
    chosen = st.selectbox("Team sample", options, index=1, key=f"p42_efficiency_{team}_{key}")
    profile = team_box_profile(options[chosen])
    if not profile:
        return
    lead = ("Verified games", "Points/game", "Points allowed/game", "Estimated pace",
            "Estimated offense per 100 possessions", "Estimated defense per 100 possessions")
    metric_tiles([(item, profile[item] if item == "Verified games" else number(profile[item])) for item in lead])
    with st.expander("Rates and opponent box scores"):
        table = [{"Measure": item, "Value": pct(value) if "%" in item or item.endswith("rate") or item.endswith("share")
                  else number(value)} for item, value in profile.items() if item not in lead]
        st.dataframe(pd.DataFrame(table), hide_index=True)
    st.caption("Possessions are estimated from paired field-goal attempts, free throws, turnovers and offensive rebounds.")
    if st.toggle("Show opponents by playing style", key=f"p42_opponent_style_{team}_{key}"):
        _render_opponent_styles(data, team, options[chosen])


def _render_opponent_styles(data, team, selected):
    (boxes,) = data.tables("players", box=True)
    if boxes.empty or selected.empty:
        return
    first_day = pd.Timestamp(str(selected.game_date.min())[:10])
    dates = pd.to_datetime(boxes.game_date.astype(str).str[:10], errors="coerce")
    prior = boxes.loc[dates.between(first_day - pd.Timedelta(days=365), first_day, inclusive="left")]
    styles = role_archetypes(prior)
    if styles.empty:
        empty("Limited opponent role evidence", "A style uses at least 12 verified appearances before the selected games.")
        return
    opponents = boxes.loc[boxes.game_id.isin(selected.game_id) & boxes.team_id.ne(TEAM_IDS[team]) & boxes.played.eq(True)]
    columns = ("pts", "reb", "ast", "fg3a", "fta", "tov")
    opponents = opponents.merge(styles[["player_id", "primary_style"]], on="player_id", validate="many_to_one")
    role = opponents.groupby("primary_style").agg(games=("game_id", "nunique"), appearances=("player_id", "size"),
        minutes=("minutes", "sum"), **{stat: (stat, lambda values: values.sum(min_count=1)) for stat in columns})
    role = role.loc[role.games.ge(3) & role.minutes.ge(60)].reset_index()
    if role.empty:
        empty("Limited opponent role evidence", "Each style needs at least three games and 60 verified minutes in the selected sample.")
        return
    role[list(columns)] = role[list(columns)].div(role.minutes, axis=0) * 36
    names = {"shot_volume": "High shot volume", "perimeter_shooting": "Perimeter shooting", "free_throw_volume": "Free-throw volume",
             "playmaking": "Playmaking", "rebounding": "Rebounding", "rim_activity": "Shot blocking", "mixed": "Mixed"}
    role.primary_style = role.primary_style.map(names)
    st.dataframe(role.rename(columns={"primary_style": "Observed style", "games": "Games", "appearances": "Appearances",
                 "minutes": "Minutes", **{stat: f"{stat.upper()}/36" for stat in columns}}).round(1), hide_index=True, width="stretch")
    st.caption("Retrospective opponent box outcomes by role from earlier games. Opponent quality, minutes, and matchups vary across groups.")
