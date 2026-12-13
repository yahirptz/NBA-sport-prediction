"""Manual control and saved research views for CourtPredict's local analysts."""

import os

import streamlit as st

from src.court.components import metric_tiles, section, time_label
from src.court.research import _copy
from src.phase1.storage import timestamp
from src.phase5.evidence import MODE_LIMITS, eligible_slate, evidence_freshness
from src.phase5.llm import OllamaClient, OllamaError
from src.phase5.report import export_json, render_report
from src.phase5.runner import _partial, start_background
from src.phase5.settings import MODES, ResearchSettings, research_request
from src.phase5.store import AnalysisBusy, AnalysisStore


@st.cache_data(ttl=20, show_spinner=False)
def _local_models(endpoint):
    try:
        with OllamaClient(endpoint, timeout=3) as client:
            return client.list_models(), None
    except (OllamaError, ValueError) as error:
        return [], str(error)


def _name(game):
    return f'{game.get("away_team", "Away")} at {game.get("home_team", "Home")}'


def _countdown(data, upcoming):
    hours = max(0, (timestamp(upcoming[0]["tipoff_at"]) - data.now).total_seconds()) if upcoming else None
    if hours is None:
        return "—"
    minutes = int(hours // 60)
    return f"{minutes // 60}h {minutes % 60:02}m" if minutes >= 60 else f"{minutes}m"


def _progress(store, record):
    section("Analysis in progress")
    if record.get("cancel_requested"):
        st.caption("Cancellation requested. Saved checkpoints remain available.")
    if record["status"] == "queued":
        st.caption("Starting the local research worker.")
        return
    events = store.checkpoints(record["id"], "phase", "analyst")
    analyst_events = [row["payload"] for row in events if row["event"] == "analyst" and row["payload"].get("stage") == "analyst"]
    phases = [row.get("payload", {}).get("state") for row in events if row.get("event") == "phase"]
    last = (analyst_events or [{}])[-1]
    states = {item["agent_id"]: item["state"] for item in analyst_events}
    complete = [name.replace("_", " ").title() for name, state in states.items() if state == "completed"]
    failed = [name.replace("_", " ").title() for name, state in states.items() if state in {"failed", "partial"}]
    if last.get("agent_id"):
        st.caption(f'Current analyst · {str(last["agent_id"]).replace("_", " ").title()}')
        st.caption(f'Completed {len(complete)} · Failed {len(failed)}')
        if complete:
            st.caption("Completed · " + ", ".join(complete))
        if failed:
            st.caption("Failed · " + ", ".join(failed))
    elif phases:
        st.caption(str(phases[-1]).replace("_", " ").capitalize())


def _history(store, data):
    section("Analysis history")
    history = store.history(limit=30)
    if not history:
        st.caption("Run an analysis to save its evidence and report here.")
        return
    by_id = {row["id"]: row for row in history}

    def label(identifier):
        run = by_id[identifier]
        time = time_label(run["created_at"], data.zone, full=True)
        return f'{time} · {MODES.get(run["request"].get("mode"), "Research")} · {run["status"].capitalize()}'

    identifier = st.selectbox("Saved session", tuple(by_id), format_func=label)
    saved = store.get(identifier)
    if not saved:
        return
    if saved["status"] != "completed":
        st.warning(f'{saved["status"].capitalize()} analysis')
    for event in reversed(saved.get("events", ())):
        if event.get("event") == "diagnostic":
            st.caption(event.get("payload", {}).get("message", ""))
            break
    publication = saved.get("publication") or {}
    settlement = saved.get("settlement") or {}
    if publication:
        registered = publication.get("registered") or publication.get("forecasts") or publication.get("conditions") or ()
        expectations = publication.get("expectations") or ()
        st.caption(f'{len(registered)} published conditions · {len(expectations)} research expectations · '
                   f'{_grade_status(settlement, len(registered) + len(expectations))}')
    if settlement:
        with st.expander("Postgame evidence"):
            st.json(settlement)
    report = saved.get("report")
    if not report:
        evidence = next((entry["payload"] for entry in saved.get("events", ()) if entry["event"] == "evidence"), None)
        if evidence:
            report = render_report(evidence, _partial(saved["events"]), saved["request"], status=saved["status"])
        else:
            return
    if report.get("markdown"):
        st.markdown(report["markdown"])
        controls = st.columns(3)
        controls[0].download_button("Download Markdown", report["markdown"], f"courtpredict-{identifier}.md",
                                    "text/markdown", on_click="ignore")
        controls[1].download_button("Download text", report["text"], f"courtpredict-{identifier}.txt",
                                    "text/plain", on_click="ignore")
        controls[2].download_button("Download JSON", export_json(saved | {"report": report}), f"courtpredict-{identifier}.json",
                                    "application/json", on_click="ignore")
        _copy(report["markdown"])
    metrics = report.get("metrics") or {}
    charge = metrics.get("shared_collection_transports", 0)
    st.caption(f'External basketball requests · Direct {metrics.get("direct_external_requests", 0)} · '
               f'Shared collection {charge if charge is not None else "Awaiting receipt"}')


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


def render_ai_research(data):
    st.title("AI Research Center")
    config_path = os.environ.get("COURTPREDICT_RESEARCH_CONFIG", "phase5.toml")
    try:
        config = ResearchSettings.load(config_path)
    except (OSError, ValueError, TypeError) as error:
        st.error(str(error))
        return
    store = AnalysisStore(data.root, data.service.environment)
    store.recover()
    active = store.active()
    games = eligible_slate(data.service, now=data.now, view=data.view)
    connection = st.session_state.get("cp_research_connection")
    if st.button("Check Ollama connection"):
        models, error = _local_models(config.endpoint)
        connection = {"endpoint": config.endpoint, "models": models, "error": error}
        st.session_state["cp_research_connection"] = connection
    if connection and connection["endpoint"] != config.endpoint:
        connection = None
    models, error = (connection["models"], connection["error"]) if connection else ((), None)
    names = (tuple(row.get("name") or row.get("model") for row in models)
             if connection and not error else (config.preferred_model,))
    if not connection:
        st.caption("Local Ollama connection unchecked")
    else:
        st.caption(f'Ollama reachable at last check · {len(names)} local models' if not error else "Ollama unavailable at last check")
    if error:
        st.warning(error)
    elif not names:
        st.info("Install a local GGUF model in Ollama to run research.")

    choices = {row["game_id"]: _name(row) for row in games}
    left, center, right = st.columns((1.1, 1.25, 1.15))
    mode = left.selectbox("Research mode", tuple(MODES), index=1, format_func=MODES.get)
    selected = center.selectbox("Game scope", (None, *choices), format_func=lambda key: choices.get(key, "Full upcoming slate"))
    default_model = names.index(config.preferred_model) if config.preferred_model in names else 0 if names else None
    model = right.selectbox("Local model", names, index=default_model,
                            disabled=not names, placeholder="No local models")
    selected_games = games if selected is None else [row for row in games if row["game_id"] == selected]
    freshness = evidence_freshness(data.service, now=data.now, game_id=selected, view=data.view, games=selected_games)
    metric_tiles([("Upcoming games", len(selected_games)), ("Until first tip", _countdown(data, selected_games)),
                  ("Estimated shortlist", f"Up to {MODE_LIMITS[mode]}"),
                  ("Data freshness", str(freshness.get("status", "Unavailable")).replace("_", " ").title())])
    if selected_games:
        with st.expander("Upcoming slate and source freshness", expanded=True):
            for game in selected_games:
                game_sources = freshness.get("by_game", {}).get(game["game_id"], {})
                statuses = [item.get("status", "unknown") for group in ("rosters", "injuries")
                            for item in game_sources.get(group, {}).values()]
                listed = ", ".join(sorted(set(statuses))) if statuses else "unavailable"
                st.caption(f'{_name(game)} · {time_label(game["tipoff_at"], data.zone, full=True)} · Source status {listed}')
    if st.button("Run AI Analysis", type="primary", disabled=bool(active or not model or not games)):
        try:
            request = research_request(mode, model, selected)
            start_background(data.service, request, service_config=os.environ.get("COURTPREDICT_CONFIG", "phase1.toml"),
                             research_config=config_path)
        except AnalysisBusy:
            pass
        except (OSError, ValueError, RuntimeError) as failure:
            st.error(str(failure))
        else:
            st.rerun()
    if active:
        if st.button("Cancel analysis", disabled=active.get("cancel_requested", False)):
            store.cancel(active["id"])
            st.rerun()

        @st.fragment(run_every=2)
        def progress():
            current = store.active()
            if current is None:
                st.rerun()
            _progress(store, current)

        progress()
    _history(store, data)
