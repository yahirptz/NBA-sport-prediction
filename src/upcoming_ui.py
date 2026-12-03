"""Streamlit views for scheduled NBA matchups and the rolling external check."""
from datetime import timedelta
import json

import pandas as pd
import streamlit as st

from src.evaluate import score
from src.feature_engineering import engineer
from src.nba_data import (CACHE, CENTRAL, SEASON, local_time, operational_history, refresh, snapshots, team_players,
                          upcoming, utc_now)
from src.phase1.config import Settings
from src.phase1.legacy import merge_phase1
from src.phase1.storage import ParquetStore
from src.preprocess import TARGETS
from src.upcoming import (OPTIONS, forecasts, load_options, matchup_features, past_games,
                          save_forecast, saved_forecasts, team_forecasts)

LABELS = {"pts": "20+ Points", "reb": "5+ Rebounds", "ast": "3+ Assists"}


@st.cache_resource
def model_options():
    return load_options()


@st.cache_data(show_spinner=False)
def cached_snapshot(base, fingerprint, today, root):
    schedule, rosters = snapshots()
    history = operational_history(base, schedule, rosters, utc_now())
    return merge_phase1(ParquetStore(root).view(), schedule, rosters, history)


def local_data(base):
    root = Settings.load().root
    files = sorted([*CACHE.glob("teams/*.json"), *CACHE.glob("*.parquet"), root / "quality.json"])
    files = [path for path in files if path.exists()]
    return cached_snapshot(base, tuple((str(path), path.stat().st_mtime_ns) for path in files),
                           utc_now().astimezone(CENTRAL).date(), root)


def game_label(game):
    tipoff = pd.Timestamp(game["tipoff"]).tz_convert(CENTRAL)
    return f"{tipoff:%a %b %d · %I:%M %p %Z} · {game['away']['code']} at {game['home']['code']}"


def freshness(history, schedule, rosters, now):
    latest = history.game_date.max()
    timestamp = min((team["fetched_at"] for team in rosters.values()), default=None)
    if timestamp:
        st.caption(f"Local roster cache · {len(rosters)} of 30 team snapshots · oldest retrieved {local_time(timestamp)}")
    st.caption(f"Latest verified box-score date {latest:%B %d, %Y} · "
               f"{(now.astimezone(CENTRAL).date()-latest.date()).days} calendar days behind today")
    for path, label in [(CACHE / "huggingface.json", "Hugging Face"), (CACHE / "archive.json", "Stats archive")]:
        if path.exists():
            retrieved = json.loads(path.read_text(encoding="utf-8"))["fetched_at"]
            st.caption(f"{label} cache retrieved {local_time(retrieved)}")
    missing = {g["game_id"] for g in schedule if g["status"] == 3 and not g["inactive"]} - set(history.game_id)
    if missing:
        st.warning(f"{len(missing)} completed 2026–27 games in the schedule have no verified player logs in this cache.")


def player_analysis(player_games, game, side, now, schedule):
    if player_games.empty:
        st.info("No prior NBA appearance in the available data. A model forecast is unavailable for this player.")
        return
    latest = player_games.iloc[-1].game_date
    game_day = pd.Timestamp(game["date"]).date()
    team_id = game[side]["id"]
    now_day = now.astimezone(CENTRAL).date()
    intervening = [prior for prior in schedule if prior["game_id"] != game["game_id"] and not prior["inactive"]
                   and prior["status"] in (1, 2) and team_id in (prior["home"]["id"], prior["away"]["id"])
                   and pd.Timestamp(prior["tipoff"]) < pd.Timestamp(game["tipoff"])
                   and (prior["status"] == 2 or now < pd.Timestamp(prior["tipoff"]))]
    st.caption(f"Last recorded appearance {latest:%b %d, %Y} · {(now_day-latest.date()).days} calendar days ago. "
               f"Model rest for this matchup is {(game_day-latest.date()).days-1} intervening days since that appearance.")
    if intervening:
        projected = max(pd.Timestamp(prior["date"]).date() for prior in intervening)
        st.warning("Intervening team games are scheduled. This forecast can change when those outcomes become available. "
                   f"Estimated schedule-based rest is {max(0, (game_day-projected).days-1)} intervening days "
                   "if the player appears in the last scheduled game.")
    if len(player_games) < 5:
        st.warning(f"Limited player history · {len(player_games)} recorded appearances.")
    if (game_day-latest.date()).days > 14:
        st.warning("Latest recorded appearance is more than two weeks before this matchup.")
    opponent = game["away" if side == "home" else "home"]["code"]
    vs = player_games.loc[player_games.opponent.eq(opponent)]
    season_label = game.get("season", SEASON)
    season = player_games.loc[player_games.season.eq(season_label)]
    with st.expander("Player history and sample sizes", expanded=True):
        summaries = []
        for label, rows in [("Last 5", player_games.tail(5)), ("Last 10", player_games.tail(10)),
                            (season_label, season), (f"Against {opponent}", vs)]:
            summaries.append({"Sample": label, "Games": len(rows), "Minutes avg": rows.minutes.mean(),
                              **{f"{stat.upper()} avg": rows[stat].mean() for stat in TARGETS},
                              **{LABELS[stat]: rows[stat].ge(threshold).mean() for stat, threshold in TARGETS.items()}})
        st.dataframe(pd.DataFrame(summaries).round(3), hide_index=True)
        if len(vs) < 5:
            st.caption(f"Opponent history is limited to {len(vs)} recorded appearances.")
        last = player_games.tail(10)
        st.line_chart(last.set_index("game_date")[list(TARGETS)].rename(columns={
            "pts": "Points", "reb": "Rebounds", "ast": "Assists"}))
        st.dataframe(last[["game_date", "team", "opponent", "minutes", *TARGETS]].iloc[::-1], hide_index=True)


def render_upcoming(base):
    st.header("Upcoming Games")
    st.caption("CourtPredict · Regular season · Central Time")
    st.write("Threshold probabilities are conditional on participation. "
             "Player availability and injury status are not verified by this model.")
    if st.button("Refresh NBA Data", key="nba_refresh"):
        with st.spinner("Checking NBA.com schedules, team rosters, and completed player logs"):
            failures = refresh()
        st.session_state.pop("nba_prediction", None)
        st.session_state.pop("nba_team_prediction", None)
        if failures:
            st.warning("Some sources could not be refreshed. Existing snapshots are used where available.")
            with st.expander("Refresh details"):
                st.text("\n".join(failures))
        else:
            st.success("Schedule, roster and player log caches refreshed.")

    schedule, rosters, history = local_data(base)
    now = utc_now()
    today = now.astimezone(CENTRAL).date()
    freshness(history, schedule, rosters, now)
    mode = st.radio("Schedule dates", ["Today", "Tomorrow", "Next 7 Days", "Custom date"],
                    horizontal=True, key="nba_dates")
    start = st.date_input("Central date", value=today, key="nba_custom") if mode == "Custom date" else (
        today + timedelta(days=1) if mode == "Tomorrow" else today)
    end = start + timedelta(days=6) if mode == "Next 7 Days" else start
    eligible = upcoming(schedule, start, end, now)
    if not eligible:
        st.info("No eligible upcoming regular-season games in the local schedule for these dates.")
    else:
        render_matchup(eligible, schedule, rosters, history, now)
    with st.expander("Saved pregame forecasts"):
        previous = saved_forecasts(history)
        if previous.empty:
            st.caption("Saved forecasts appear here with verified outcomes when box scores become available.")
        else:
            st.dataframe(previous, hide_index=True)
            st.caption("A missing outcome can indicate an unavailable box score or no recorded participation.")


def render_matchup(eligible, schedule, rosters, history, now):
    by_id = {game["game_id"]: game for game in eligible}
    game_id = st.selectbox("Scheduled matchup", list(by_id), format_func=lambda key: game_label(by_id[key]),
                           key="nba_game")
    game = by_id[game_id]
    with st.container(border=True):
        away_logo, matchup_text, home_logo = st.columns([1, 5, 1], vertical_alignment="center")
        for column, side in ((away_logo, "away"), (home_logo, "home")):
            logo = CACHE / "logos" / f"{game[side]['id']}.svg"
            if logo.exists():
                column.image(str(logo), width=64)
        matchup_text.subheader(f"{game['away']['name']} ({game['away']['code']}) at "
                               f"{game['home']['name']} ({game['home']['code']})")
        matchup_text.caption(f"{local_time(game['tipoff'])} · Scheduled · {game['arena'] or 'Arena unavailable'} "
                             f"· NBA game {game_id} · checked {local_time(game['fetched_at'])}")
    options, unavailable = model_options()
    if unavailable:
        st.caption("Unavailable models: " + ", ".join(f"{OPTIONS[name]} ({reason})" for name, reason in unavailable.items()))
    if not options:
        return
    model = st.selectbox("Forecast model", list(options), format_func=OPTIONS.get, key="nba_model")
    bundles = options[model]
    side = st.radio("Roster team", ["away", "home"], format_func=lambda key: game[key]["name"],
                    horizontal=True, key="nba_side")
    past = past_games(history, game, now)
    roster, source = team_players(rosters.get(game[side]["id"]), game[side], past)
    st.caption(source)
    if not roster:
        st.info("No roster or last-known affiliations are available for this team.")
        return
    players = {entry["player_id"]: entry for entry in sorted(roster, key=lambda row: row["player"])}
    pid = st.selectbox("Search or select a player", list(players), format_func=lambda key: players[key]["player"],
                       key="nba_player")
    player = players[pid]
    player_games = past.loc[past.player_id.eq(pid)]
    compare = st.checkbox("Compare available algorithms", key="nba_compare")
    forecast_key = (game_id, side, pid, model, compare)
    if st.button("Generate Predictions", disabled=player_games.empty, key="nba_generate", type="primary"):
        generated = utc_now()
        try:
            features, frozen_past = matchup_features(history, game, side, [player], generated)
            probability = forecasts(features, bundles).loc[pid].to_dict()
            comparison = [{"Model": OPTIONS[name], **forecasts(features, fitted).loc[pid].to_dict()}
                          for name, fitted in options.items()] if compare else []
            st.session_state["nba_prediction"] = (forecast_key, probability, frozen_past.game_date.max(),
                                                   generated, comparison, features)
        except ValueError as error:
            st.warning(str(error))
    current = st.session_state.get("nba_prediction")
    if current and current[0] == forecast_key:
        _, probability, cutoff, generated, comparison, *snapshots = current
        for column, (stat, value) in zip(st.columns(3), probability.items()):
            baseline = player_games.tail(10)[stat].ge(TARGETS[stat]).mean()
            column.metric(LABELS[stat], f"{value:.1%}")
            column.caption(f"{OPTIONS[bundles[stat]['configuration']['model']]} · Historical hit rate {baseline:.1%}")
        st.caption(f"Forecast generated {local_time(generated)} · Box-score cutoff {cutoff:%b %d, %Y}")
        if comparison:
            st.dataframe(pd.DataFrame(comparison).rename(columns=LABELS), hide_index=True,
                         column_config={label: st.column_config.NumberColumn(format="percent") for label in LABELS.values()})
        if st.button("Save pregame prediction", key="nba_save"):
            try:
                save_forecast(game, side, player, model, bundles, probability, cutoff, generated, utc_now(),
                              feature_snapshot=snapshots[0] if snapshots else None)
                st.success("Saved as a pregame forecast.")
            except ValueError as error:
                st.warning(str(error))
    player_analysis(player_games, game, side, now, schedule)
    both = st.checkbox("Include both teams", key="nba_both")
    team_key = (game_id, side, model, both)
    if st.button("Generate Team Predictions", key="nba_generate_team"):
        selected_sides = ("away", "home") if both else (side,)
        generated = utc_now()
        try:
            frames = [team_forecasts(history, game, choice, team_players(
                rosters.get(game[choice]["id"]), game[choice], past)[0], bundles, generated)
                      for choice in selected_sides]
            st.session_state["nba_team_prediction"] = (team_key, pd.concat(frames, ignore_index=True))
        except ValueError as error:
            st.warning(str(error))
    team_result = st.session_state.get("nba_team_prediction")
    if team_result and team_result[0] == team_key:
        frame = team_result[1]
        st.dataframe(frame, hide_index=True, column_config={
            col: st.column_config.NumberColumn(format="percent") for col in frame if col.startswith("P(")})
        st.download_button("Download matchup CSV", frame.to_csv(index=False), f"nba-{game_id}.csv", "text/csv")


@st.cache_data(show_spinner=False)
def external_metrics(history):
    features = engineer(history)
    external = features.loc[features.season.eq(SEASON)]
    probabilities = forecasts(external, model_options()[0]["selected"])
    records = []
    for stat in TARGETS:
        y = external[f"target_{stat}"].to_numpy()
        if len(set(y)) < 2:
            continue
        p = probabilities[stat].to_numpy()
        train = features.loc[features.season.isin(["2021-22", "2022-23", "2023-24"])]
        baseline = external[f"hit_{stat}_10"].fillna(train[f"target_{stat}"].mean()).to_numpy()
        for name, estimates in [("Frozen selected pipeline", p), ("Historical hit rate", baseline)]:
            metrics = score(y, estimates >= .5, estimates)
            records.append({"Target": LABELS[stat], "Method": name, "Appearances": len(y),
                            **{key: metrics[key] for key in ("accuracy", "f1", "roc_auc", "brier")}})
    return pd.DataFrame(records)


def render_external(base):
    st.header("2026–27 External Validation")
    st.write("Evaluate the frozen research models on completed 2026–27 games. "
             "These retrospective scores use prior game dates and remain separate from saved pregame forecasts.")
    _, _, history = local_data(base)
    current = history.loc[history.season.eq(SEASON)]
    if current.empty:
        st.info("Refresh NBA Data to acquire completed 2026–27 game logs.")
    else:
        st.caption(f"{len(current):,} player-games · {current.game_date.min():%b %d, %Y} "
                   f"through {current.game_date.max():%b %d, %Y}")
        if st.button("Run frozen-model evaluation", key="nba_external") or st.session_state.get("external_show"):
            st.session_state["external_show"] = True
            with st.spinner("Scoring completed 2026–27 appearances"):
                st.dataframe(external_metrics(history).round(4), hide_index=True)
