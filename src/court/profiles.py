"""Player, team and injury pages using verified local NBA records."""
from html import escape
from math import ceil, floor

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.court.components import (AVAIL, DIRECTION_LABELS, ROLE, chip, empty as _empty, initials, leg_label,
                                  link_to, metric_tiles, number, pct, required_outcome, team_logo, time_label)
from src.court.data import SHORT_STATS, STATS, TEAMS, hit_splits, hits, read_json, teammate_splits
from src.court.media import media_html
from src.phase1.config import season_for
from src.phase1.validation import TEAM_IDS
from src.phase2.targets import OPERATORS
from src.phase3.distribution import SUPPORTED_TARGETS
from src.phase46.registry import DESCRIPTIONS, readiness_for, registry_path

SUMMARY_STATS = ("pts", "reb", "ast", "fg3m", "pts_reb_ast", "minutes", "usage_pct")
GAME_STATS = ("minutes", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov")
DEFAULT_LINES = {"pts": 24.5, "reb": 7.5, "ast": 5.5, "fg3m": 2.5, "pts_reb_ast": 35.5,
                 "minutes": 29.5, "tov": 2.5, "pts_reb": 29.5, "pts_ast": 29.5, "reb_ast": 11.5}
TEAM_STATS = {"off_rating": "Offensive rating", "def_rating": "Defensive rating", "pace": "Pace",
              "pts": "Points scored", "pts_allowed": "Points allowed", "reb_allowed": "Rebounds allowed",
              "ast_allowed": "Assists allowed", "fg3m_allowed": "Threes allowed"}
TEAM_CODES = tuple(sorted(TEAM_IDS, key=lambda key: TEAMS.get(key, key)))
DIRECTIONS = (">", "<", ">=", "<=")


def _text(value):
    return str(value).replace("_", " ").capitalize() if value is not None and pd.notna(value) else "Unreported"


def _time(value, data):
    return time_label(value if pd.notna(value) else None, data.zone, full=True)


def _average(frame, stat):
    if stat not in frame:
        return None, 0
    values = pd.to_numeric(frame[stat], errors="coerce").dropna()
    return (float(values.mean()), len(values)) if len(values) else (None, 0)


def _value(value, *, percent=False):
    return pct(value) if percent else number(value)


def _about_matchup(game, team):
    if not game:
        return None
    return game.get("away_team") if game.get("home_team") == team else game.get("home_team")


def _game_label(game, data):
    return f"{game['away_team']} at {game['home_team']} · {_time(game.get('tipoff_at'), data)}"


def _game_choices(data, game_id):
    games = data.slate()
    if game_id and all(str(row["game_id"]) != str(game_id) for row in games):
        frame = data.games()
        if not frame.empty:
            exact = frame.loc[frame.game_id.astype(str).eq(str(game_id)) & frame.tipoff_at.notna()]
            games = [*exact.to_dict("records"), *games]
    return games


def _player_roster(data, player_id):
    (frame,) = data.tables("rosters")
    if frame.empty:
        return {}
    seen = pd.to_datetime(frame.retrieved_at, utc=True, format="mixed", errors="coerce")
    matching = frame.loc[frame.player_id.eq(player_id) & seen.le(data.now)].sort_values("retrieved_at", kind="stable")
    return matching.iloc[-1].dropna().to_dict() if len(matching) else {}


def _known_completed(frame, data):
    if frame.empty:
        return frame
    dates = pd.to_datetime(frame.game_date.astype("string").str[:10], errors="coerce")
    valid = dates.le(pd.Timestamp(data.date))
    for key in ("completed_at", "observed_at", "published_at"):
        if key in frame:
            known = pd.to_datetime(frame[key], utc=True, format="mixed", errors="coerce")
            valid &= known.isna() | known.le(data.now)
    return frame.loc[valid]


def _choose_player_game(data, games, records, player_id, team, game_id):
    choices = {}
    for game in games:
        stored = next((player for player in records.get(game["game_id"], {}).get("players", [])
                       if player["player_id"] == player_id), None)
        if stored or (game["status"] in {"scheduled", "in_progress"} and team in (game["home_team"], game["away_team"])):
            choices[game["game_id"]] = game, stored
    if not choices:
        return None, None, None
    upcoming = next((key for key, (game, _) in choices.items() if game["status"] == "scheduled"), next(iter(choices)))
    requested = next((key for key in choices if str(key) == str(game_id)), upcoming)
    selected = st.selectbox("Game", tuple(choices), index=tuple(choices).index(requested),
                            format_func=lambda key: _game_label(choices[key][0], data), key=f"cp_profile_game_{player_id}_{game_id}")
    game, player = choices[selected]
    return game, player, records.get(selected)


def _player_header(data, name, player_id, team, roster, player, game, opponent):
    designation = player.get("injury_status") if player else None
    availability = (player.get("availability_evidence") or player.get("availability")) if player else None
    if game and not availability:
        injuries = data.injuries(game["game_id"], TEAM_IDS.get(team))
        match = injuries.loc[injuries.player_id.eq(player_id)] if not injuries.empty else injuries
        if len(match):
            row = match.iloc[-1]
            availability, designation = row.get("availability"), row.get("status")
    position = roster.get("position")
    jersey = roster.get("jersey_number")
    jersey = str(jersey).removesuffix(".0") if jersey is not None else None
    team_text = TEAMS.get(team, team or "Team unavailable")
    identity = " · ".join(str(value) for value in (team_text, position, f"#{jersey}" if jersey else None) if value)
    injury = AVAIL.get(availability, _text(availability)) if availability is not None else "Availability unreported"
    if designation and pd.notna(designation) and designation not in {"unknown", "missing"}:
        injury += f" · {_text(designation)}"
    matchup = (f"{TEAMS.get(opponent, opponent)} · {_time(game.get('tipoff_at'), data)}" if game and opponent else
               "No saved matchup")
    portrait = media_html(data.settings, "player", player_id, f"{name} headshot", initials(name), eager=True)
    logo = team_logo(data.settings, team)
    warning = (availability not in {"available", "confirmed_available", "not_listed_on_current_team_report"})
    input_warnings = [value for value in (player or {}).get("data_warnings", ()) if value.startswith("stale_")]
    metadata_warning = "".join(chip(_text(value), "warn") for value in input_warnings)
    st.html(f'<div class="cp-profile cp-detail">{portrait}<div><h2>{escape(name)}</h2>'
            f'<p class="cp-team">{logo}{escape(identity)}</p><p class="cp-meta">{escape(matchup)}</p>'
            f'<div class="cp-pair">{chip(injury, "warn" if warning else "good")}{metadata_warning}</div></div></div>')


def _player_summary(played, season, player):
    season_rows = played.loc[played.season.eq(season)] if "season" in played else played.iloc[:0]
    recent = played.tail(10)
    tiles = []
    for stat in SUMMARY_STATS:
        season_avg, season_n = _average(season_rows, stat)
        recent_avg, recent_n = _average(recent, stat)
        projection = (player or {}).get("validated_projections", {}).get(stat, {}).get("expected")
        tiles.append(f'<div class="cp-tile"><span>{SHORT_STATS[stat]}</span>'
                     f'<strong>{_value(season_avg, percent=stat == "usage_pct")}</strong>'
                     f'<span>Season · {season_n} games</span><span>Recent · {_value(recent_avg, percent=stat == "usage_pct")}'
                     f' ({recent_n})</span><span>Validated projection · {_value(projection)}</span></div>')
    st.html(f'<div class="cp-metrics cp-profile-summary">{"".join(tiles)}</div>')


def _bin_event(value, expression, line):
    if not pd.notna(value):
        return "Unavailable"
    if OPERATORS[expression](value, line):
        return "Hit"
    return "Push" if expression in {">", "<"} and value == line else "Miss"


def _player_chart(played, stat, threshold, direction):
    if played.empty or stat not in played or not played[stat].notna().any():
        _empty("No games in this window", "Choose a longer period or a statistic with verified results.")
        return
    chart = played.loc[:, [key for key in dict.fromkeys(("game_date", "home", "opponent", "minutes", stat)) if key in played]].copy()
    chart["date_key"] = pd.to_datetime(chart.game_date.astype("string").str[:10], errors="coerce").dt.strftime("%Y-%m-%d")
    chart["result"] = [_bin_event(value, direction, threshold) for value in chart[stat]]
    chart["venue"] = chart.home.map({True: "Home", False: "Away"}).fillna("Unreported") if "home" in chart else "Unreported"
    label = STATS[stat]
    tooltips = [alt.Tooltip("date_key:N", title="Game date"), alt.Tooltip(f"{stat}:Q", title=label, format=".1f"),
                alt.Tooltip("result:N", title="Threshold result"), alt.Tooltip("venue:N", title="Venue")]
    if "opponent" in chart:
        tooltips.append(alt.Tooltip("opponent:N", title="Opponent"))
    if "minutes" in chart and stat != "minutes":
        tooltips.append(alt.Tooltip("minutes:Q", title="Minutes", format=".1f"))
    base = alt.Chart(chart).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("date_key:O", title="", axis=alt.Axis(labels=len(chart) <= 20, labelAngle=-40, labelOverlap="greedy")),
        y=alt.Y(f"{stat}:Q", title=label), tooltip=tooltips,
        color=alt.Color("result:N", title="Threshold", scale=alt.Scale(
            domain=["Hit", "Miss", "Push", "Unavailable"], range=["#6ed8a7", "#de909c", "#f3bf73", "#93a2bd"]),
            legend=alt.Legend(orient="top")))
    rules = pd.DataFrame({"line": [threshold, chart[stat].mean()], "label": ["Selected threshold", "Observed average"]})
    reference = alt.Chart(rules).mark_rule(strokeWidth=1.6, strokeDash=[5, 4]).encode(
        y="line:Q", color=alt.Color("label:N", scale=alt.Scale(
            domain=["Selected threshold", "Observed average"], range=["#f0ca87", "#afc3ff"]), legend=None),
        tooltip=[alt.Tooltip("label:N", title="Guide"), alt.Tooltip("line:Q", title="Value", format=".1f")])
    st.altair_chart(alt.layer(base, reference).resolve_scale(color="independent").properties(height=250), width="stretch")
    st.caption("Verified results. Amber dashed line is the selected threshold. Blue dashed line is the observed average.")


def _count_shadow(player, stat, direction, line):
    boundary = ceil(line) if direction in {">=", "<"} else floor(line) + 1
    return next((row for row in player.get("distribution_shadows", ())
                 if row["target"] == stat and row["operator"] == ">=" and row["threshold"] == boundary), None)


def _threshold_snapshot(data, record, player, stat, directory, selected, line, direction):
    historical_hits, count = hits(directory, stat, direction, line)
    history_text = f"{historical_hits}/{count} · {historical_hits / count:.1%}" if count else "Unavailable"
    if not record or not player or not player.get("donors"):
        _empty("No saved model output for this threshold", f"Historical hit rate across the selected games is {history_text}.")
        return
    exact = next((candidate for candidate in player.get("individual_predictions", [])
                  if candidate["stat"] == stat and candidate["operator"] == direction and candidate["threshold"] == line
                  and candidate.get("validation_status") in {"champion", "frozen_reference"}), None)
    try:
        joint = data.simulation(record, selected)
        estimate = joint.threshold(stat, line, direction)
    except (KeyError, TypeError, ValueError):
        _empty("Saved distribution unavailable", f"Historical hit rate across the selected games is {history_text}.")
        return
    figures = [("Over", _value(estimate["over"], percent=True)), ("Under", _value(estimate["under"], percent=True)),
               ("Push" if direction in {">", "<"} else "At threshold", _value(estimate["push"], percent=True)),
               ("Observed hit rate", history_text)]
    if exact:
        figures.append(("Validated threshold probability", _value(exact["probability"], percent=True)))
    challenger = _count_shadow(player, stat, direction, line)
    if challenger:
        probability = challenger["probability"] if direction in {">", ">="} else 1 - challenger["probability"]
        figures.append(("Challenger probability", _value(probability, percent=True)))
    metric_tiles(figures)
    summary = player.get("validated_projections", {}).get(stat)
    model = "Validated model projection" if summary else "Experimental distribution projection"
    if not summary:
        summary = joint.forecast.summary(stat)
    projected = _value(summary.get("expected", summary.get("mean")))
    low, high = _value(summary.get("lower")), _value(summary.get("upper"))
    st.caption(f"{model} · {projected} · Interval {low}–{high} · Saved {_time(record['cutoff_at'], data)}")
    st.caption(f"Experimental over, under and equality estimates are conditional on playing. "
               f"{leg_label(dict(stat=stat, operator=direction, threshold=line))} has "
               f"{estimate['probability']:.1%} distribution probability.")
    if exact:
        st.caption(f"Exact forecast source {ROLE[exact['validation_status']]} · {exact['model_version']}")
    if challenger:
        dist = challenger["distribution"]
        st.caption(f'Experimental {challenger["model_family"].replace("_", " ")} challenger · '
                   f'Expected {_value(dist["expected"])} · Interval {_value(dist["lower"])}–{_value(dist["upper"])} · '
                   f'Version {challenger["model_version"][:12]}')
    elif not exact:
        registry = read_json(registry_path(data.root, data.service.environment))
        readiness = readiness_for(registry, stat, direction, line)
        if readiness in {"historically_validated_challenger", "prospective_challenger"}:
            st.caption(f'{DESCRIPTIONS[readiness]} evidence exists for this line. The displayed probability comes from the saved research distribution.')


def _injury_table(data, report):
    if report.empty:
        _empty("No local injury report", "Availability appears when the service saves a published team report.")
        return
    listed = report.loc[report.player_id.notna()]
    if listed.empty:
        markers = sorted({_text(value) for value in report.get("submission_status", ()) if pd.notna(value) and value})
        _empty("No players listed in this report", ", ".join(markers) or "No individual designations were published.")
        return
    teams = {identity: code for code, identity in TEAM_IDS.items()}
    display = []
    for row in listed.to_dict("records"):
        published = row.get("published")
        age = (data.now - published).total_seconds() / 3600 if published is not None and pd.notna(published) else None
        display.append({"Player": row.get("player_name") or row.get("raw_player_name"),
                        "Team": teams.get(row.get("team_id")), "Designation": _text(row.get("status")),
                        "Details": row.get("description"), "Published": _time(published, data),
                        "Age (hours)": round(age, 1) if age is not None else None})
    st.dataframe(pd.DataFrame.from_records(display), hide_index=True, width="stretch")


def _matchup(data, played, opponent, game):
    if not opponent or not game:
        _empty("No matchup selected", "Select one of the player's stored scheduled games to see opponent data.")
        return
    opposing = _known_completed(data.team_history(opponent), data).tail(10)
    matchup_stats = {key: label for key, label in TEAM_STATS.items() if key not in {"off_rating", "pts"}}
    comparison = []
    for key, label in matchup_stats.items():
        average, sample = _average(opposing, key)
        player_key = key.removesuffix("_allowed")
        recent, n = _average(played.tail(10), player_key) if key.endswith("_allowed") else (None, 0)
        if sample:
            comparison.append({"Statistic": label, "Opponent average": round(average, 1), "Opponent games": sample,
                               "Player recent average": round(recent, 1) if n else None, "Player games": n or None})
    st.subheader(TEAMS.get(opponent, opponent))
    if comparison:
        st.caption("The latest 10 verified games provide team-wide defensive context. Player averages reflect individual appearances.")
        st.dataframe(pd.DataFrame.from_records(comparison), hide_index=True, width="stretch")
    else:
        _empty("No verified matchup statistics", "Opponent box scores are unavailable from the local store.")
    with st.expander("Opponent injury report"):
        _injury_table(data, data.injuries(game["game_id"], TEAM_IDS.get(opponent)))


def _injury_impact(data, played, team, game, player_id):
    if not team or not game:
        _empty("No current teammate report", "Availability observations become available after a game report is collected.")
        return
    report = data.injuries(game["game_id"], TEAM_IDS.get(team))
    _injury_table(data, report)
    if report.empty:
        return
    people = report.loc[report.player_id.notna() & ~report.player_id.eq(player_id)]
    if "status" in people:
        people = people.loc[~people.status.eq("available")]
    if people.empty:
        return
    names = {int(row["player_id"]): row.get("player_name") or str(row["player_id"]) for row in people.to_dict("records")}
    teammate_id = st.selectbox("Compare with teammate", list(names), format_func=names.get, key=f"cp_impact_{player_id}")
    (boxes,) = data.tables("players", box=True)
    minimum = data.settings.teammate_min_games
    sample = teammate_splits(played, _known_completed(boxes, data), teammate_id, minimum=minimum)
    if not sample:
        _empty("Insufficient matched teammate history", f"Each group needs at least {minimum} verified games. "
               "A teammate absent from the box score is excluded.")
        return
    report = pd.DataFrame.from_records(sample).rename(columns={key: STATS[key] for key in STATS})
    config = {"Usage": st.column_config.NumberColumn(format="percent")} if "Usage" in report else {}
    st.dataframe(report, hide_index=True, width="stretch", column_config=config)
    st.caption("Historical associations across verified games where both were listed for the same team. Role and matchup can affect the split.")


def _game_logs(data, games, stat, line, direction, player_id, name):
    if games.empty:
        _empty("No verified game logs", "Pick a different time window to look for recorded appearances.")
        return
    frame = games.copy()
    if "opponent" in frame:
        codes = sorted(frame.opponent.dropna().unique())
        opponent = st.selectbox("Filter opponents", (None, *codes), format_func=lambda value: value or "All opponents",
                                key=f"cp_log_opponent_{player_id}")
        if opponent:
            frame = frame.loc[frame.opponent.eq(opponent)]
    columns = ["game_date", "opponent", *GAME_STATS]
    table = frame.reindex(columns=columns).rename(columns={"game_date": "Date", "opponent": "Opponent"} | STATS)
    table.insert(2, "Venue", frame.home.map({True: "Home", False: "Away"}) if "home" in frame else "Unreported")
    table["Result"] = [_bin_event(value, direction, line) for value in frame[stat]] if stat in frame else "Unavailable"
    table = table.sort_values("Date", ascending=False, kind="stable")
    size = data.settings.history_rows_per_page
    pages = max(1, (len(table) + size - 1) // size)
    page = (st.number_input("Log page", min_value=1, max_value=pages, value=1,
                            key=f"cp_logs_page_{player_id}_{pages}") if pages > 1 else 1)
    st.dataframe(table.iloc[(page - 1) * size:page * size], hide_index=True, width="stretch")
    st.download_button("Export game logs CSV", table.to_csv(index=False), file_name=f"{name.replace(' ', '-')}-game-logs.csv",
                       mime="text/csv", key=f"cp_logs_export_{player_id}", on_click="ignore")


def render_players(data, *, player_id=None, game_id=None, statistic=None, threshold=None, operator=None):
    games = _game_choices(data, game_id)
    records = data.records(games)
    names = data.player_directory(records)
    if not names:
        _empty("No player profiles available", "Profiles become available after verified NBA rosters or player analyses are saved.")
        return
    order = sorted(names, key=lambda key: (names[key].casefold(), key))
    index = order.index(player_id) if player_id in names else 0
    selected = st.selectbox("Player", order, index=index, format_func=names.get, key=f"cp_explorer_player_{player_id}")
    roster = _player_roster(data, selected)
    career = _known_completed(data.history(selected), data)
    team = roster.get("team") or (career.team.iloc[-1] if not career.empty and "team" in career else None)
    game, player, record = _choose_player_game(data, games, records, selected, team, game_id)
    team = (player.get("team") or team) if player else team
    opponent = _about_matchup(game, team)
    _player_header(data, names[selected], selected, team, roster, player, game, opponent)
    if not player and game and (next_analysis := data.next_prediction(game)):
        st.caption(f"Next scheduled player analysis · {_time(next_analysis, data)}")
    season = season_for(data.date)
    _player_summary(career, season, player)
    st.caption(f"{season} season and last 10 verified appearances. Per-statistic sample sizes reflect available fields.")
    st.subheader("Threshold analysis")
    options = tuple(key for key in STATS if key in SUPPORTED_TARGETS and
                    (key in career or key in (player or {}).get("projections", {})))
    if not options:
        _empty("No verified statistical history", "The local store has no usable appearances for this player.")
        return
    left, middle, right = st.columns((2, 1, 1))
    stat = left.selectbox("Statistical market", options, index=options.index(statistic) if statistic in options else 0,
                          format_func=STATS.get, key=f"cp_stat_{selected}_{statistic}")
    direction = middle.selectbox("Pick direction", DIRECTIONS, index=DIRECTIONS.index(operator) if operator in DIRECTIONS else 0,
                                 format_func=DIRECTION_LABELS.get, key=f"cp_direction_{selected}_{operator}")
    anchor = threshold if (stat == statistic and isinstance(threshold, (int, float)) and np.isfinite(threshold)
                           and threshold >= 0) else DEFAULT_LINES.get(stat, .5)
    line_key = f"cp_threshold_{selected}_{stat}_{anchor}"
    if line_key not in st.session_state:
        st.session_state[line_key] = float(anchor)
    line = right.number_input("Statistical line", min_value=0.0, step=.5, key=line_key)

    def adjust_line(amount):
        st.session_state[line_key] = round(max(0.0, st.session_state[line_key] + amount), 2)

    lower, raise_line, description = st.columns((1, 1, 4), vertical_alignment="center")
    lower.button("Lower line (−0.5)", key=f"{line_key}_lower", disabled=line == 0, on_click=adjust_line, args=(-.5,))
    raise_line.button("Raise line (+0.5)", key=f"{line_key}_raise", on_click=adjust_line, args=(.5,))
    description.caption(f"{leg_label(dict(stat=stat, operator=direction, threshold=line))}. "
                        f"{required_outcome(stat, direction, line)}")
    windows = ("Last 5", "Last 10", "Last 15", "Last 20", "Current season")
    period = st.radio("Game window", windows, index=1, horizontal=True, key=f"cp_form_period_{selected}")
    season_games = career.loc[career.season.eq(season)] if "season" in career else career.iloc[:0]
    observed = season_games if period == windows[-1] else career.tail(int(period.split()[-1]))
    _threshold_snapshot(data, record, player, stat, observed, selected, line, direction)
    if record and player:
        st.html(link_to("View research for this condition", "daily-research", action=True, player=selected,
                        game=record["game"]["game_id"], snapshot=record["snapshot_id"], stat=stat,
                        operator=direction, threshold=line))
    form, match, availability, logs, shooting = st.tabs(("Recent form", "Matchup", "Injury impact", "Game logs", "Court map"),
                                                       key=f"cp_profile_details_{selected}", on_change="rerun")
    if form.open:
        with form:
            _player_chart(observed, stat, line, direction)
            splits = hit_splits(career, stat, direction, line, season=season, opponent=opponent)
            st.dataframe(pd.DataFrame.from_records(splits), hide_index=True, width="stretch",
                         column_config={"Historical rate": st.column_config.NumberColumn(format="percent")})
            st.caption("Hit rates count recorded appearances under each filter. Conditions for home, away and opponent are shown separately.")
    if match.open:
        with match:
            _matchup(data, career, opponent, game)
    if availability.open:
        with availability:
            _injury_impact(data, career, team, game, selected)
    if logs.open:
        with logs:
            _game_logs(data, observed, stat, line, direction, selected, names[selected])
    if shooting.open:
        from src.court.intelligence import render_shooting

        with shooting:
            render_shooting(data, selected, opponent)


def _team_chart(history):
    if history.empty or not {"pts", "pts_allowed"} <= set(history):
        return
    values = history.tail(20).reindex(columns=["game_date", "pts", "pts_allowed", "opponent"]).copy()
    values["Date"] = pd.to_datetime(values.game_date.astype("string").str[:10], errors="coerce")
    values = values.rename(columns={"pts": "Scored", "pts_allowed": "Allowed", "opponent": "Opponent"})
    chart = alt.Chart(values).transform_fold(["Scored", "Allowed"], as_=["Metric", "Points"]).mark_line(point=True).encode(
        x=alt.X("Date:T", axis=alt.Axis(format="%b %d"), title=""), y=alt.Y("Points:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Metric:N", scale=alt.Scale(domain=["Scored", "Allowed"], range=["#9db8ff", "#e598a5"]), title=""),
        tooltip=[alt.Tooltip("Date:T", format="%b %d, %Y"), "Opponent:N", "Metric:N", "Points:Q"])
    st.altair_chart(chart.properties(height=240), width="stretch")


def render_teams(data, *, team=None):
    index = TEAM_CODES.index(team) if team in TEAM_CODES else 0
    selected = st.selectbox("NBA team", TEAM_CODES, index=index, format_func=lambda code: TEAMS.get(code, code),
                            key=f"cp_team_{team}")
    name = TEAMS.get(selected, selected)
    logo = media_html(data.settings, "team", selected, f"{name} logo", selected, eager=True)
    st.html(f'<div class="cp-profile cp-detail">{logo}<div><h2>{escape(name)}</h2>'
            '<p class="cp-meta">Team results, roster and upcoming games</p></div></div>')
    history = _known_completed(data.team_history(selected), data)
    season = season_for(data.date)
    current = history.loc[history.season.eq(season)] if "season" in history else history.iloc[:0]
    recent = history.tail(10)
    if history.empty:
        _empty("No verified team results", "Team averages populate once the local box-score ledger has results.")
    else:
        metrics = []
        for field, label in TEAM_STATS.items():
            value, count = _average(current, field)
            observation, recent_count = _average(recent, field)
            if count or recent_count:
                metrics.append({"Statistic": label, f"{season} average": round(value, 1) if count else None,
                                "Season games": count, "Last 10 average": round(observation, 1) if recent_count else None,
                                "Recent games": recent_count})
        if "pts" in recent and "pts_allowed" in recent:
            scores = recent.dropna(subset=["pts", "pts_allowed"])
            wins = scores.pts.gt(scores.pts_allowed).sum()
            if len(scores):
                st.caption(f"Recent record · {wins:.0f} wins in {len(scores)} verified games")
        if metrics:
            st.dataframe(pd.DataFrame.from_records(metrics), hide_index=True, width="stretch")
        st.subheader("Recent scoring")
        _team_chart(history)
    if st.toggle("Show advanced team efficiency", key=f"p42_team_efficiency_{selected}"):
        from src.court.intelligence import render_team_efficiency

        render_team_efficiency(data, selected)
    if st.toggle("Show verified court maps", key=f"p42_team_map_{selected}"):
        from src.court.intelligence import render_team_court

        render_team_court(data, selected)
    if st.toggle("Show verified lineups", key=f"p42_team_lineups_{selected}"):
        from src.court.intelligence import render_team_lineups

        render_team_lineups(data, selected)
    st.subheader("Roster")
    roster = data.roster(selected, season)
    if roster.empty:
        _empty("No current roster snapshot", f"The local store does not have a verified {season} roster for this team.")
    else:
        fields = {"player_name": "Player", "position": "Position", "jersey_number": "Jersey", "two_way": "Two-way"}
        st.dataframe(roster.reindex(columns=list(fields)).rename(columns=fields), hide_index=True, width="stretch")
    st.subheader("Upcoming schedule")
    games = data.games()
    if not games.empty:
        sides = games.home_team.eq(selected) | games.away_team.eq(selected)
        seen = pd.to_datetime(games.tipoff_at, utc=True, format="mixed", errors="coerce")
        games = games.loc[sides & games.status.eq("scheduled") & seen.ge(data.now)].head(8)
    if games.empty:
        _empty("No upcoming games in the schedule", "A scheduled matchup is displayed when local schedule data is available.")
        return
    st.dataframe([{"Game": f"{row['away_team']} at {row['home_team']}", "Tipoff": _time(row["tipoff_at"], data),
                   "Venue": row.get("venue_name")} for row in games.to_dict("records")], hide_index=True, width="stretch")
    st.subheader("Upcoming injury reports")
    game_id = games.iloc[0].game_id
    _injury_table(data, data.injuries(game_id, TEAM_IDS[selected]))
    if st.toggle("Show next team forecast", key=f"p42_team_forecast_{selected}"):
        from src.court.full_slate import render_team_forecast

        render_team_forecast(data, games.iloc[0].to_dict())


def render_injuries(data):
    slate = data.slate()
    if not slate:
        _empty("No games in the current slate", "The injury report follows stored NBA matchups.")
        return
    choices = {game["game_id"]: game for game in slate}
    gid = st.selectbox("Game", list(choices), format_func=lambda key: _game_label(choices[key], data), key="cp_injury_game")
    game = choices[gid]
    report = data.injuries(gid)
    cards = []
    for side in ("away", "home"):
        team = game[f"{side}_team"]
        team_id = game.get(f"{side}_team_id")
        portion = report.loc[report.team_id.eq(team_id)] if not report.empty else report
        name = TEAMS.get(team, team)
        count = int(portion.player_id.notna().sum()) if len(portion) else 0
        logo = media_html(data.settings, "team", team, f"{name} logo", team)
        details = (f"{count} player designations · {_time(portion.published.max(), data)}" if len(portion) else
                   "No published team report saved")
        cards.append(f'<div class="cp-card"><p class="cp-team">{logo}<strong>{escape(name)}</strong></p>'
                     f'<p class="cp-meta">{escape(details)}</p></div>')
    st.html(f'<div class="cp-scoreboard">{"".join(cards)}</div>')
    _injury_table(data, report)
