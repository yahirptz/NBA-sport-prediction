"""Route the main CourtPredict navigation and local searches."""
import streamlit as st

from src.court.components import style
from src.court.data import DashboardData
from src.phase2.config import ServiceSettings

PAGES = {
    "overview": "Overview", "daily-predictions": "Daily Predictions", "games": "Today’s Games", "daily-research": "Daily Research",
    "ai-research": "AI Research Center",
    "predictions": "Player Predictions", "combinations": "Full-Slate Parlay Research",
    "players": "Player Explorer", "teams": "Team Analysis", "injuries": "Injury Report",
    "bet-tracker": "Bet Tracker", "history": "Prediction History", "performance": "Model Performance",
    "learning": "Learning Activity", "settings": "Settings",
}


def _player_id(value):
    if value is None:
        return None
    try:
        player = int(value)
    except (ValueError, TypeError):
        return None
    return player if player > 0 else None


def render_app(service=None, *, now=None):
    style()
    data = DashboardData(service or ServiceSettings.load(), now=now)
    route = st.query_params.get("view", "overview")
    if route not in PAGES and route != "research":
        route = "overview"
    buttons = list(PAGES)
    if st.session_state.get("cp_routed") != route:
        st.session_state["cp_routed"] = route
        st.session_state["cp_navigation"] = "settings" if route == "research" else route

    def navigate():
        dest = st.session_state["cp_navigation"]
        st.query_params.from_dict({"view": dest})
        st.session_state["cp_routed"] = dest

    with st.sidebar:
        st.html('<div class="cp-brand"><span class="cp-brand-mark" aria-hidden="true">CP</span>'
                '<div><b>CourtPredict</b><small>NBA analytics</small></div></div>')
        st.radio("Main navigation", buttons, format_func=PAGES.get, key="cp_navigation", label_visibility="collapsed",
                 on_change=navigate)
        st.caption("Statistical research and paper testing")
        if data.service.environment == "simulation":
            st.warning("Simulation data")

    if route == "research":
        from src.court.archive import render_archive

        render_archive()
        return
    game = st.query_params.get("game")
    player = _player_id(st.query_params.get("player"))
    if route == "ai-research":
        from src.court.ai_research import render_ai_research

        render_ai_research(data)
    elif route == "daily-predictions":
        from src.court.daily_predictions import render_daily_predictions

        render_daily_predictions(data)
    elif route == "bet-tracker":
        from src.court.bet_tracker import render_bet_tracker

        render_bet_tracker(data)
    elif route == "daily-research":
        from src.court.research import render_research

        try:
            threshold = float(st.query_params.get("threshold", ""))
        except ValueError:
            threshold = None
        render_research(data, game_id=game, player_id=player, stat=st.query_params.get("stat"),
                        operator=st.query_params.get("operator"), threshold=threshold,
                        snapshot=_player_id(st.query_params.get("snapshot")))
    elif route == "players":
        from src.court.profiles import render_players

        try:
            threshold = float(st.query_params.get("threshold", ""))
        except ValueError:
            threshold = None
        render_players(data, player_id=player, game_id=game, statistic=st.query_params.get("stat"),
                       threshold=threshold, operator=st.query_params.get("operator"))
    elif route in {"teams", "injuries"}:
        from src.court.profiles import render_injuries, render_teams

        if route == "teams":
            render_teams(data, team=st.query_params.get("team"))
        else:
            render_injuries(data)
    elif route in {"predictions", "combinations"}:
        if route == "predictions":
            from src.court.discovery import render_predictions

            render_predictions(data, game_id=game)
        else:
            from src.court.full_slate import render_analyzer

            render_analyzer(data, token=st.query_params.get("slate"), player_id=player, game_id=game,
                            legs=st.query_params.get("legs"))
    else:
        from src.court.pages import (
            render_games, render_history, render_learning, render_overview, render_performance, render_settings,
        )

        if route == "games":
            render_games(data, game_id=game)
        else:
            pages = {"overview": render_overview, "history": render_history, "learning": render_learning,
                     "performance": render_performance, "settings": render_settings}
            pages[route](data)
