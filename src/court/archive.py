"""Preserved academic research and phase-specific tools."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.feature_engineering import FEATURE_PATH
from src.phase1.dashboard import render_data_status
from src.phase2.dashboard import render_engine
from src.phase3.dashboard import render_phase3
from src.phase4.dashboard import render_phase4
from src.predict import hypothetical, load_models, predict_row
from src.preprocess import PROCESSED, TARGETS
from src.upcoming_ui import render_external, render_upcoming

TABLES = Path("results/tables")
FIGURES = Path("results/figures")
LABELS = {"pts": "20+ points", "reb": "5+ rebounds", "ast": "3+ assists"}
MODELS = {"logistic": "Logistic regression", "tree": "Decision tree", "forest": "Random forest",
          "boosting": "Histogram gradient boosting", "mlp": "Multilayer perceptron"}

@st.cache_data
def read(path):
    if str(path).endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


@st.cache_resource
def bundles():
    return load_models()


def image(name):
    path = FIGURES / f"{name}.png"
    if path.exists():
        st.image(str(path), width="stretch")


def render_archive():
    st.title("NBA research archive")
    st.caption("CS 565 Data Mining · Western Kentucky University")
    if not all(path.exists() for path in [TABLES / "test_results.csv", Path("models/metadata.json"), PROCESSED,
                                          *(Path("models") / f"{stat}_selected.joblib" for stat in TARGETS)]):
        st.info("Run python main.py --all from the project folder to generate the dataset, models, and evaluation.")
        st.stop()

    overview, upcoming_games, prediction, comparison, external, reliability, data_status, engine, phase3, phase4 = st.tabs(
        ["Overview", "Upcoming Games", "Player Prediction", "Model Comparison",
         "External Validation", "Reliability and Limitations", "Data Status", "Autonomous Engine", "Phase 3", "Phase 4"],
        key="nba_navigation", on_change="rerun")
    summary = json.loads((TABLES / "dataset_summary.json").read_text())
    metadata = json.loads(Path("models/metadata.json").read_text())
    test = read(TABLES / "test_results.csv")
    with overview:
        st.write("Can pregame player history improve predictions of three NBA box-score thresholds?")
        for column, (label, value) in zip(st.columns(3), [("Player-games", f"{summary['rows']:,}"),
                ("Players", f"{summary['players']:,}"), ("Season coverage", "2021–22 to 2025–26")]):
            column.metric(label, value)
        selected = test.loc[test.model.eq("selected"), ["target", "accuracy", "f1", "roc_auc", "brier"]].copy()
        selected["model"] = selected.target.map(lambda stat: MODELS[metadata["selected"][stat]["model"]])
        selected.target = selected.target.map(LABELS)
        st.subheader("Selected models on the 2025–26 holdout")
        st.dataframe(selected.round(4), hide_index=True)
        image("target_class_distribution")

    with prediction:
        games = read(PROCESSED)
        players = games.drop_duplicates("player_id", keep="last").sort_values("player_name")
        names = players.set_index("player_id").player_name.to_dict()
        mode = st.radio("Prediction mode", ["Historical backtest", "Hypothetical matchup"], horizontal=True)
        eligible = games.loc[games.season.eq("2025-26")] if mode == "Historical backtest" else games
        ids = players.loc[players.player_id.isin(eligible.player_id), "player_id"].tolist()
        with st.form(f"prediction_{mode}"):
            player_id = st.selectbox("Player", ids, format_func=lambda value: names[value])
            if mode == "Historical backtest":
                st.caption("Choose a player and submit to list their held-out appearances.")
            else:
                opponent = st.selectbox("Opponent", sorted(games.opponent.unique()))
                venue = st.radio("Venue", ["Home", "Away"], horizontal=True)
                date = st.date_input("Prediction date", value=(games.game_date.max()+pd.Timedelta(days=1)).date(),
                                     min_value=pd.Timestamp("2025-04-14").date())
            submit = st.form_submit_button("Load matchup")
        if submit:
            st.session_state["matchup"] = (mode, player_id) if mode == "Historical backtest" else (
                mode, player_id, opponent, venue, date)
        matchup = st.session_state.get("matchup", ())
        if matchup and matchup[0] == mode:
            try:
                if mode == "Historical backtest":
                    selected_id = matchup[1]
                    features = read(FEATURE_PATH)
                    options = features.loc[features.player_id.eq(selected_id) & features.season.eq("2025-26")]
                    game = st.selectbox("Held-out appearance", options.index.tolist(),
                        format_func=lambda i: f"{options.at[i, 'game_date']:%Y-%m-%d} · "
                                              f"{'Home' if options.at[i, 'home'] else 'Away'} vs {options.at[i, 'opponent']}")
                    row = options.loc[[game]]
                    history = games.loc[games.player_id.eq(selected_id) & games.game_date.lt(row.game_date.iloc[0])].tail(10)
                else:
                    _, selected_id, opponent, venue, date = matchup
                    row, history = hypothetical(games, selected_id, opponent, venue == "Home", date)
                st.subheader(names[selected_id])
                probabilities = predict_row(row, bundles())
                for column, (stat, probability) in zip(st.columns(3), probabilities.items()):
                    column.metric(LABELS[stat], f"{probability:.1%}")
                st.caption("Probabilities are conditional on participation. The source snapshot ends in April 2026.")
                if mode == "Historical backtest":
                    st.write("Observed box score", {LABELS[stat]: int(row[stat].iloc[0]) for stat in TARGETS})
                if not history.empty:
                    st.subheader(f"Previous {len(history)} appearances")
                    stats = [{"Statistic": LABELS[stat], "Average": history[stat].mean(),
                              "Historical hit rate": history[stat].ge(threshold).mean()}
                             for stat, threshold in TARGETS.items()]
                    st.dataframe(pd.DataFrame(stats).round(3), hide_index=True)
                    st.line_chart(history.set_index("game_date")[list(TARGETS)].rename(
                        columns={"pts": "Points", "reb": "Rebounds", "ast": "Assists"}))
            except ValueError as error:
                st.warning(str(error))

    with comparison:
        st.subheader("Held-out model and baseline metrics")
        st.dataframe(test.round(4), hide_index=True)
        for name in ["baseline_comparison", "model_accuracy", "model_f1", "model_roc_auc",
                     "lookback_comparison", "feature_comparison", "importance_pts", "importance_reb", "importance_ast"]:
            image(name)

    with reliability:
        st.write("A predicted probability estimates how often an event occurs across similar forecasts. "
                 "Classification confidence is the probability assigned to the predicted class. "
                 "Bootstrap intervals describe sampling variability in aggregate metrics.")
        st.dataframe(test.loc[test.model.isin(["selected", "historical_hit_rate"]), ["target", "model", "brier"]].round(4),
                     hide_index=True)
        for name in ["calibration_curves", "confidence_accuracy", "probability_distributions"]:
            image(name)
        st.subheader("Error analysis")
        st.dataframe(read(TABLES / "error_analysis.csv").round(4), hide_index=True)
        st.write("The model uses historical box scores and matchup context. It lacks live injury reports, "
                 "lineups, schedules, and current role or minutes projections. Small error-analysis groups "
                 "can produce unstable estimates.")


    if upcoming_games.open:
        with upcoming_games:
            render_upcoming(read(PROCESSED))

    if external.open:
        with external:
            render_external(read(PROCESSED))


    if data_status.open:
        with data_status:
            render_data_status()


    if engine.open:
        with engine:
            render_engine()


    if phase3.open:
        with phase3:
            render_phase3()


    if phase4.open:
        with phase4:
            render_phase4()
