"""Manual controls and archived results for CourtPredict's local analysts."""

import os
from pathlib import Path

import streamlit as st

from src.court.ai_learning import render_learning, render_postgame
from src.court.ai_results import ROUNDS, render_details, render_final, render_history
from src.court.components import label, link_to, section, time_label
from src.court.data import STATS
from src.phase1.storage import timestamp, utc_now
from src.phase42.slate import PLAYER_STATS
from src.phase5.evidence import MODE_LIMITS, eligible_slate, evidence_freshness
from src.phase5.llm import OllamaClient, OllamaError
from src.phase5.report import render_report
from src.phase5.runner import _partial, start_background
from src.phase5.settings import MODES, ResearchSettings, research_request
from src.phase5.store import AnalysisBusy, AnalysisStore

TEAM_CATEGORIES = {"moneyline": "Team win", "spread": "Scoring margin", "game_total": "Game total",
                   "team_total": "Team total"}
PLAYER_CATEGORIES = {key: STATS.get(key, label(key)) for key in PLAYER_STATS}
SCOPES = {"both": "Player and team statistics", "player": "Player statistics", "team": "Team statistics"}


@st.cache_data(ttl=20, show_spinner=False)
def _local_models(endpoint):
    try:
        with OllamaClient(endpoint, timeout=3) as client:
            return client.list_models(), None
    except (OllamaError, ValueError) as error:
        return [], str(error)


def _name(game):
    return f'{game.get("away_team", "Away")} at {game.get("home_team", "Home")}'


def _elapsed(seconds):
    minutes, rest = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02}m"
    return f"{minutes}m {rest:02}s" if minutes else f"{rest}s"


def _countdown(data, upcoming):
    if not upcoming:
        return "—"
    return _elapsed((timestamp(upcoming[0]["tipoff_at"]) - data.now).total_seconds())


def _progress(store, record):
    section("Analysis in progress")
    elapsed = _elapsed((utc_now() - timestamp(record["created_at"])).total_seconds())
    if record.get("cancel_requested"):
        st.caption("Cancellation requested. Saved checkpoints remain available.")
    if record["status"] == "queued":
        st.caption(f"Starting the local research worker · {elapsed} elapsed")
        return
    checkpoints = store.checkpoints(record["id"], "phase", "analyst", "discussion")
    phases = [row["payload"].get("state") for row in checkpoints if row["event"] == "phase"]
    events = [row["payload"] for row in checkpoints if row["event"] in {"analyst", "discussion"}]
    rounds = [item["round"] for item in events if item.get("round") in ROUNDS]
    if rounds:
        stage = rounds[-1]
        st.progress((stage - 1) / len(ROUNDS))
        next_stages = " · ".join(title for value, title in ROUNDS.items() if value > stage)
        st.caption(f'{ROUNDS[stage]} · Stage {stage} of {len(ROUNDS)} · {elapsed} elapsed'
                   + (f" · Upcoming {next_stages}" if next_stages else ""))
    else:
        st.caption(f'{label(phases[-1], "Preparing analysis") if phases else "Preparing analysis"} · {elapsed} elapsed')
    analysts = [item for item in events if item.get("stage") in {"analyst", "debate"} and item.get("agent_id")]
    if analysts:
        last = analysts[-1]
        states = {item["agent_id"]: item["state"] for item in analysts if item.get("stage") == "analyst"}
        complete = [label(name) for name, state in states.items() if state == "completed"]
        failed = [label(name) for name, state in states.items() if state in {"failed", "partial"}]
        current = label(last["agent_id"])
        st.caption(f'{current} · {len(complete)} completed · {len(failed)} incomplete')
        if failed:
            st.caption(f'Incomplete analysts · {", ".join(failed)}')


def _read_report(store, run_id):
    saved = store.get(run_id, events=False)
    if not saved:
        return None
    if not saved.get("report") or saved["status"] != "completed":
        saved["events"] = store.checkpoints(run_id)
    if not saved.get("report"):
        evidence = next((entry["payload"] for entry in saved.get("events", ()) if entry["event"] == "evidence"), None)
        if evidence:
            saved["report"] = render_report(evidence, _partial(saved["events"]), saved["request"], status=saved["status"])
    return saved


def _grade_status(settlement, eligible_count):
    if not eligible_count:
        return "Research archive only"
    summary = settlement.get("summary", {})
    counts = [summary.get(name, {}) for name in ("forecasts", "expectations")]
    pending = sum(row.get("pending", 0) + row.get("partial", 0) for row in counts)
    resolved = sum(sum(row.values()) for row in counts) - pending
    if not resolved:
        return "Awaiting verified results"
    return f"{resolved} resolved · {pending} awaiting results" if pending else f"{resolved} resolved"


def _receipt(saved):
    if not saved or not saved.get("publication"):
        return
    publication = saved["publication"]
    forecasts = len(publication.get("forecasts", ()))
    expectations = len(publication.get("expectations", ()))
    if forecasts or expectations:
        status = _grade_status(saved.get("settlement") or {}, forecasts + expectations)
        st.caption(f'{forecasts} published conditions · {expectations} research expectations · {status}')


def _archived_reports(store, data, metadata, latest):
    reports = {row["id"]: row for row in metadata if row["id"] != latest and row["status"] not in {"running", "queued"}}
    if not reports:
        return
    with st.expander("Earlier analysis reports"):
        def describe(run_id):
            run = reports[run_id]
            stamp = time_label(run["created_at"], data.zone, full=True)
            return f'{stamp} · {MODES.get(run["request"].get("mode"), "Research")} · {label(run["status"])}'

        identity = st.selectbox("Saved session", tuple(reports), format_func=describe, index=None,
                                placeholder="Choose a previous analysis")
    if identity is not None:
        saved = _read_report(store, identity)
        _receipt(saved)
        render_details(saved, None, suffix="earlier", archive=True)


def _settings(connection, config, games):
    choices = {row["game_id"]: _name(row) for row in games}
    models, error = (connection["models"], connection["error"]) if connection else ((), None)
    names = (tuple(row["name"] if row.get("name") else row["model"] for row in models)
             if connection and not error else (config.preferred_model,))
    left, center, right = st.columns((.9, 1.2, .9))
    mode = left.selectbox("Research mode", tuple(MODES), index=1, format_func=MODES.get)
    selected = center.multiselect("Games", tuple(choices), format_func=choices.get, placeholder="Full upcoming slate")
    default = names.index(config.preferred_model) if config.preferred_model in names else 0 if names else None
    model = right.selectbox("Local model", names, index=default, disabled=not names, placeholder="No local models")
    with st.expander("Combination settings"):
        left, right = st.columns(2)
        legs = left.selectbox("Number of conditions", (None, 2, 3, 4, 5),
                              format_func=lambda value: f"{value} conditions" if value else "Automatic")
        scope = right.selectbox("Statistics", tuple(SCOPES), format_func=SCOPES.get)
        categories = ((PLAYER_CATEGORIES if scope != "team" else {}) | (TEAM_CATEGORIES if scope != "player" else {}))
        options = tuple(sorted(categories, key=categories.get))
        left, right = st.columns(2)
        included = left.multiselect("Include categories", options, format_func=categories.get, placeholder="All categories")
        excluded = right.multiselect("Exclude categories", tuple(key for key in options if key not in included),
                                     format_func=categories.get, placeholder="No exclusions")
        low, high = st.slider("Research probability range", min_value=0, max_value=100, value=(0, 100), format="%d%%")
        experimental = st.checkbox("Show experimental research combinations separately", value=True)
        compare = st.checkbox("Compare five research methods", help="Runs additional local analyses against the same frozen slate.")
    return mode, model, selected, {"leg_count": legs, "research_scope": scope, "categories": included,
                                   "excluded_categories": excluded, "probability_range": (low / 100, high / 100),
                                   "include_experimental": experimental, "compare": compare}, error


def render_ai_research(data):
    st.html(f'<style>{Path(__file__).with_name("ai_research.css").read_text(encoding="utf-8")}</style>')
    st.title("AI Research Center")
    history = st.query_params.get("section") == "history"
    research_link = link_to("Research", "ai-research", action=not history)
    history_link = link_to("AI Prediction History", "ai-research", action=history, section="history")
    st.html(f'<nav class="cp-ai-navigation" aria-label="AI Research Center">{research_link}{history_link}</nav>')
    store = AnalysisStore(data.root, data.service.environment)
    if history:
        from src.court.ai_history import render_prediction_history

        render_prediction_history(store, data)
        return
    config_path = os.environ.get("COURTPREDICT_RESEARCH_CONFIG", "phase5.toml")
    try:
        config = ResearchSettings.load(config_path)
    except (OSError, ValueError, TypeError) as error:
        st.error(str(error))
        return
    store.recover()
    active = store.active()
    games = eligible_slate(data.service, now=data.now, view=data.view)
    connection = st.session_state.get("cp_research_connection")
    if connection and connection["endpoint"] != config.endpoint:
        connection = None
    mode, model, selected, criteria, error = _settings(connection, config, games)
    selected_games = [row for row in games if not selected or row["game_id"] in selected]
    freshness = evidence_freshness(data.service, now=data.now, view=data.view, games=selected_games)
    fresh = label(freshness.get("status"), "Unavailable")
    until = _countdown(data, selected_games)
    st.html(f'<div class="cp-ai-slate"><span><strong>{len(selected_games)}</strong> upcoming games</span>'
            f'<span>First tip in <strong>{until}</strong></span>'
            f'<span>Data <strong>{fresh}</strong></span></div>')
    actions = st.columns((.95, 1.05, 1.2))
    if actions[0].button("Run AI Analysis", type="primary", disabled=bool(active or not model or not games)):
        try:
            request = research_request(mode, model, game_ids=selected, **criteria)
            start_background(data.service, request, service_config=os.environ.get("COURTPREDICT_CONFIG", "phase1.toml"),
                             research_config=config_path)
        except AnalysisBusy:
            st.rerun()
        except (OSError, ValueError, RuntimeError) as failure:
            st.error(str(failure))
        else:
            st.rerun()
    if actions[1].button("Check Ollama connection"):
        models, error = _local_models(config.endpoint)
        st.session_state["cp_research_connection"] = {"endpoint": config.endpoint, "models": models, "error": error}
        st.rerun()
    if active and actions[2].button("Cancel analysis", disabled=active.get("cancel_requested", False)):
        store.cancel(active["id"])
        st.rerun()
    if error:
        st.warning(error)
    elif connection:
        count = len(connection["models"])
        st.caption(f'{count} local Ollama {"model" if count == 1 else "models"} detected'
                   if count else "Install a local GGUF model to run the selected analysis.")
    if active:
        @st.fragment(run_every=2)
        def progress():
            current = store.active()
            if current is None:
                st.rerun()
            _progress(store, current)

        progress()
    records = store.history(limit=40)
    latest = next((row["id"] for row in records if row["status"] not in {"queued", "running"}), None)
    saved = _read_report(store, latest) if latest else None
    best = render_final(saved, data)
    _receipt(saved)
    render_details(saved, best)
    if saved:
        render_postgame(store, saved["id"], data.zone, case_id=best["id"] if best else None)
    render_history(store, data)
    render_learning(store, data)
    _archived_reports(store, data, records, latest)
    if selected_games:
        with st.expander("Upcoming slate and source freshness"):
            st.caption(f'{MODE_LIMITS[mode]} candidate research conditions maximum')
            for game in selected_games:
                game_sources = freshness.get("by_game", {}).get(game["game_id"], {})
                statuses = [item.get("status", "unknown") for group in ("rosters", "injuries")
                            for item in game_sources.get(group, {}).values()]
                listed = ", ".join(sorted(set(statuses))) if statuses else "unavailable"
                st.caption(f'{_name(game)} · {time_label(game["tipoff_at"], data.zone, full=True)} · Sources {listed}')
