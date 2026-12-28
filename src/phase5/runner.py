"""Manual orchestration for a separate local research process."""

import logging
import os
from pathlib import Path
from sqlite3 import Error as SQLiteError
import subprocess
import sys
from time import monotonic, sleep

from src.phase1.storage import timestamp, utc_now
from src.phase5.final_prediction import final_prediction
from src.phase5.refresh import read_request, request_refresh
from src.phase5.report import render_report
from src.phase5.settings import ResearchSettings, research_request

LOG = logging.getLogger(__name__)


def _refresh_intent(freshness):
    kinds = set()
    for item in freshness.get("by_game", {}).values():
        if item.get("schedule", {}).get("status") in {"stale", "missing", "unavailable"}:
            kinds.add("schedule")
        for name in ("rosters", "injuries"):
            if any(section.get("status") in {"stale", "missing", "unavailable", "not_submitted"}
                   for section in item.get(name, {}).values()):
                kinds.add(name)
    return kinds


def _optional_refresh(settings, config, request, store, run_id):
    from src.phase5.evidence import evidence_freshness

    if not request["refresh"] or not config.allow_essential_refresh or not request["register"]:
        return {"status": "disabled", "external_requests": 0}
    freshness = evidence_freshness(settings, game_id=request["game_id"], game_ids=request["game_ids"])
    kinds = _refresh_intent(freshness)
    root, env = settings.phase1.root, settings.environment
    receipt = request_refresh(root, env, freshness.get("by_game", {}), kinds)
    if receipt["status"] not in {"queued", "collecting"}:
        return receipt
    store.checkpoint(run_id, "refresh", receipt)
    deadline = monotonic() + config.refresh_wait_seconds
    while monotonic() < deadline and not store.cancelled(run_id):
        latest = read_request(root, env)
        if latest.get("id") == receipt["id"] and latest.get("status") not in {"queued", "collecting"}:
            return latest | {"shared": bool(receipt.get("shared"))}
        sleep(.35)
    return receipt | {"status": "pending_in_shared_worker", "external_requests": None}


def _records(snapshot, analysis, final):
    forecasts, expectations = [], []
    published = {row["id"]: row for row in ([final["primary"]] if final["primary"] else []) + final["alternatives"]}
    for candidate in snapshot.get("candidates", ()):
        settle = candidate.get("settlement") or {}
        forecast = settle.get("forecast")
        if forecast:
            card = published.get(candidate["id"])
            forecast = forecast | {"analyst_claims": [row for row in analysis.get("verified_claims", ())
                                                       if row.get("candidate_id") == candidate["id"]]}
            if card:
                decision = "primary" if final["primary"] and card["id"] == final["primary"]["id"] else "alternative"
                forecast = forecast | {"selection_role": decision, "consolidated_prediction": card}
            forecasts.append(forecast)
        expectations.extend(settle.get("expectations", ()))
    return forecasts, expectations


def _partial(events):
    analytics = {}
    discussion = []
    for record in events:
        payload = record.get("payload", {})
        if payload.get("result") and payload.get("agent_id"):
            analytics[payload["agent_id"]] = payload["result"]
        if payload.get("discussion"):
            discussion.append(payload["discussion"])
    return {"analysts": analytics, "discussion": discussion}


def _comparison_deadline(snapshot):
    members = {gid for candidate in snapshot.get("candidates", ()) if candidate.get("combination")
               for gid in candidate["game_ids"]}
    return min((timestamp(game["tipoff_at"]) for game in snapshot.get("games", ())
                if str(game["game_id"]) in members), default=None)


def run_saved(settings, store, run_id, *, config=None, client=None, frozen_evidence=None, collaborate=True,
              use_memory=True):
    """Execute only a previously created explicit request and retain any partial evidence."""
    from src.phase5.analysts import run_analysts
    from src.phase5.evidence import ResearchTools, prepare_evidence
    from src.phase5.llm import AnalysisCancelled, OllamaClient, OllamaError, OllamaUnavailable
    from src.phase5.memory import attach_memory, backfill_memory

    config = config or ResearchSettings.load()
    owns_client = client is None
    snapshot, results, model_info, refresh, memory_backfill, controls = {}, {}, {}, {}, {}, {}
    with store.worker(run_id):
        stored = store.get(run_id)
        request = research_request(**stored["request"])

        def progress(*args):
            event = args[-1]
            store.checkpoint(run_id, "analyst", event)

        def cancelled():
            return store.cancelled(run_id)

        def abort_if_cancelled():
            if cancelled():
                raise AnalysisCancelled("Analysis was cancelled")

        started = monotonic()
        try:
            abort_if_cancelled()
            store.checkpoint(run_id, "phase", {"state": "preparing_evidence"})
            if frozen_evidence is not None and request["register"]:
                raise ValueError("Only an isolated research run may reuse frozen benchmark evidence")
            refresh = _optional_refresh(settings, config, request, store, run_id)
            abort_if_cancelled()
            snapshot = (prepare_evidence(settings, mode=request["mode"], game_id=request["game_id"],
                                         game_ids=request["game_ids"], request=request, cancelled=cancelled)
                        if frozen_evidence is None else frozen_evidence)
            without_memory = snapshot
            if use_memory and "analyst_memory" not in snapshot:
                if request["register"]:
                    memory_backfill = backfill_memory(store, snapshot["cutoff_at"])
                snapshot = attach_memory(store, snapshot)
            store.checkpoint(run_id, "evidence", snapshot)
            abort_if_cancelled()
            client = client or OllamaClient(config.endpoint, timeout=config.inference_timeout_seconds,
                                            keep_alive=config.keep_alive)
            models = client.list_models()
            model_info = next((item for item in models if item.get("name", item.get("model")) == request["model"]), None)
            if model_info is None:
                raise OllamaUnavailable(f'{request["model"]} is not installed in local Ollama')
            if not snapshot.get("candidates"):
                results = {"analysts": {}, "head": {}, "status": "no_candidates", "metrics": {"model_calls": 0}}
            else:
                results = run_analysts(client, request["model"], snapshot, analysis_id=run_id, mode=request["mode"],
                                       tools=ResearchTools(snapshot), progress=progress, cancelled=cancelled,
                                       response_tokens=config.response_token_limit(request["mode"]), collaborate=collaborate,
                                       instruction_profile="phase52")
            abort_if_cancelled()
            if request["compare"] and results.get("status") == "completed":
                scheduled = _comparison_deadline(snapshot)
                buffer = {"quick": 180, "deep": 420, "maximum": 720}[request["mode"]]
                for name, packet, shared in (("independent", without_memory, False), ("collaborative", without_memory, True),
                                              ("memory", snapshot, True)):
                    if scheduled is None or (scheduled - timestamp(utc_now())).total_seconds() < buffer:
                        store.checkpoint(run_id, "phase", {"state": "comparison_window_closed"})
                        break
                    abort_if_cancelled()
                    store.checkpoint(run_id, "phase", {"state": f"comparison_{name}"})
                    try:
                        controls[name] = run_analysts(client, request["model"], packet, analysis_id=run_id, mode=request["mode"],
                                                    tools=ResearchTools(packet), cancelled=cancelled, collaborate=shared,
                                                    skepticism=False, instruction_profile="phase52",
                                                    response_tokens=config.response_token_limit(request["mode"]))
                    except (OllamaError, OSError, ValueError, TypeError, KeyError) as error:
                        store.checkpoint(run_id, "diagnostic", {"message": f"{name} comparison: {str(error)[:400]}"})
                abort_if_cancelled()
            phase = ("completed" if results.get("status") in {"completed", "no_candidates"} else
                     "failed" if results.get("status") == "unavailable" else "partial")
        except AnalysisCancelled as error:
            phase = "cancelled"
            store.checkpoint(run_id, "diagnostic", {"message": str(error)})
        except (OllamaError, OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
            phase = "cancelled" if cancelled() else "failed"
            store.checkpoint(run_id, "diagnostic", {"message": str(error)[:500]})
        if not results:
            results = _partial(store.get(run_id).get("events", []))
        results["memory"] = snapshot.get("analyst_memory", {}).get("by_role", {})
        if memory_backfill:
            results["memory_backfill"] = memory_backfill
        metrics = results.setdefault("metrics", {})
        if "elapsed_seconds" in metrics:
            metrics["inference_elapsed_seconds"] = metrics["elapsed_seconds"]
        metrics["elapsed_seconds"] = monotonic() - started
        metrics["candidates"] = len(snapshot.get("candidates", ()))
        metrics["direct_external_requests"] = 0
        metrics["shared_collection_transports"] = refresh.get("shared_collection_transports", refresh.get("external_requests", 0))
        if client is not None and hasattr(client, "running_models") and not cancelled():
            try:
                model_info = (model_info or {}) | {"runtime": client.running_models()}
            except OllamaError:
                pass
        if client is not None and owns_client:
            client.close()
        final = final_prediction(snapshot, results, request, completed=phase == "completed",
                                 assessed_at=utc_now() if request["register"] else snapshot.get("cutoff_at"))
        results["final_prediction"] = final
        report = render_report(snapshot, results, request, status=phase, model_info=model_info, refresh=refresh)
        if request["compare"] and snapshot and phase == "completed":
            from src.phase5.comparison import build_comparison

            try:
                report["comparison"] = build_comparison(snapshot, request, controls | {"skepticism": results},
                                                        assessed_at=utc_now() if request["register"] else snapshot["cutoff_at"])
            except (ValueError, TypeError, KeyError) as error:
                store.checkpoint(run_id, "diagnostic", {"message": f"Comparison not registered: {str(error)[:400]}"})
        official = phase == "completed" and request["register"]
        forecasts, expectations = _records(snapshot, results, final) if official else ([], [])
        result = store.finish(run_id, phase, report, games=snapshot.get("games", ()), forecasts=forecasts,
                              expectations=expectations)
        if official and request.get("daily_research"):
            from src.phase65.archive import DailyArchive

            try:
                DailyArchive(settings.phase1.root, settings.environment).import_ai_publication(store, run_id)
            except (OSError, SQLiteError, ValueError, TypeError, KeyError, RuntimeError):
                LOG.exception("Daily history will retry a saved AI publication")
        return result


def start_background(settings, request, *, service_config, research_config="phase5.toml"):
    """Start a worker on explicit UI action with process-independent cancellation."""
    from src.phase5.store import AnalysisStore

    store = AnalysisStore(settings.phase1.root, settings.environment)
    store.recover()
    run = store.start(request)
    args = [sys.executable, "-m", "src.phase5", "--config", str(service_config), "--root", str(settings.phase1.root),
            "--research-config", str(research_config), "worker", "--run-id", run["id"]]
    try:
        subprocess.Popen(args, cwd=Path.cwd(), start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         env=os.environ | {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2"})
    except OSError as error:
        store.finish(run["id"], "failed", {"diagnostic": str(error)[:500]})
        raise
    return run
