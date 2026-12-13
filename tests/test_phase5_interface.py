"""Verify explicit manual UI execution and shared collection guard rails."""

from datetime import timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.phase1.storage import timestamp
from src.phase2.config import ServiceSettings
from src.phase5.refresh import claim_refresh, finish_refresh, read_request, request_refresh
from src.phase5.report import render_report
from src.phase5.store import AnalysisStore


GAME = "0022600349"
AT = "2026-12-13T16:00:00+00:00"
FUTURE = "2026-12-13T20:00:00+00:00"


def test_interface_needs_explicit_click_and_disables_duplicate_launch(tmp_path, monkeypatch):
    from src.court import ai_research

    game = {"game_id": GAME, "home_team": "BKN", "away_team": "BOS", "tipoff_at": FUTURE}
    calls = []
    options = ServiceSettings.load(root=tmp_path)
    monkeypatch.setattr(ai_research, "eligible_slate", lambda *args, **kwargs: [game])
    monkeypatch.setattr(ai_research, "evidence_freshness", lambda *args, **kwargs: {"status": "fresh", "by_game": {}})
    monkeypatch.setattr(ai_research, "_local_models", lambda endpoint: ([{"name": "qwen2.5:3b"}], None))

    def launch(settings, request, **_):
        calls.append(request)
        return AnalysisStore(settings.phase1.root, settings.environment).start(request)

    monkeypatch.setattr(ai_research, "start_background", launch)
    code = f'''
import streamlit as st
from src.court.app import render_app
from src.phase2.config import ServiceSettings
render_app(ServiceSettings.load(root={str(tmp_path)!r}), now={AT!r})
'''
    app = AppTest.from_string(code, default_timeout=25)
    app.query_params["view"] = "ai-research"
    app.run()
    assert not app.exception and not calls
    app.selectbox[0].select("quick").run()
    assert not app.exception and not calls
    next(button for button in app.button if button.label == "Run AI Analysis").click().run()
    assert not app.exception
    assert len(calls) == 1 and calls[0]["mode"] == "quick"
    assert next(button for button in app.button if button.label == "Run AI Analysis").disabled
    next(button for button in app.button if button.label == "Cancel analysis").click().run()
    assert not app.exception
    assert len(calls) == 1
    assert AnalysisStore(options.phase1.root).history()[0]["status"] == "cancelled"


def test_shared_refresh_deduplicates_and_stays_away_from_final_deadline(tmp_path):
    at = timestamp(AT)
    fresh = request_refresh(tmp_path, "production", [GAME], (), now=at)
    assert fresh == {"status": "fresh", "external_requests": 0}
    assert not read_request(tmp_path, "production")
    unavailable = request_refresh(tmp_path, "production", [GAME], ["injuries"], now=at)
    assert unavailable["status"] == "worker_unavailable"
    original = request_refresh(tmp_path, "production", [GAME], ["injuries"], now=at, require_worker=False)
    duplicate = request_refresh(tmp_path, "production", [GAME], ["injuries"],
                                now=at + timedelta(seconds=15), require_worker=False)
    assert duplicate["id"] == original["id"] and duplicate["shared"]
    games = {GAME: {"status": "scheduled", "tipoff_at": FUTURE}}
    assert claim_refresh(tmp_path, "production", games, at, next_final=at + timedelta(minutes=2)) is None
    claimed = claim_refresh(tmp_path, "production", games, at, next_final=at + timedelta(minutes=8))
    assert claimed["status"] == "collecting" and claimed["kinds"] == ["injuries"]
    assert claim_refresh(tmp_path, "production", games, at) is None
    finish_refresh(tmp_path, "production", claimed, {"injuries": "ok"}, transports=0, now=at)
    assert read_request(tmp_path, "production")["shared_collection_transports"] == 0
    assert request_refresh(tmp_path, "production", [GAME], ["injuries"], now=at, require_worker=False)["status"] == "cooldown"


def test_report_includes_dissent_and_head_conclusion_without_raw_ids():
    snapshot = {"cutoff_at": AT, "games": [], "candidates": [{"id": "condition", "title": "Over rebounds",
                 "evidence_ids": ["fact001"]}], "evidence": {"fact001": {"label": "Recent sample", "text": "Observed 3 of 5",
                 "tool": "recent_hit_rates", "stance": "contradicting"}}}
    result = {"analysts": {"skeptic": {"conditions": [{"candidate_id": "condition", "assessment": "reject",
               "contradicting": ["fact001"], "uncertainties": ["Availability is uncertain."]}]}},
              "head": {"conditions": [{"candidate_id": "condition", "conclusion": "Recent minutes varied."}]}}
    report = render_report(snapshot, result, {"mode": "deep", "model": "qwen2.5:3b"})
    assert "Observed 3 of 5" in report["markdown"]
    assert "Recent minutes varied" in report["markdown"]
    assert "Skeptic assessment" in report["text"]
    assert "fact001" not in report["markdown"]


def test_quick_report_keeps_recent_windows_and_uses_local_tipoff_time():
    evidence = {f"recent{n}": {"label": f"Last {n} appearances", "text": f"Observed {n} of {n}",
                               "tool": "recent_hit_rates"} for n in (3, 5, 10, 15, 20)}
    evidence.update({name: {"label": name, "text": name, "tool": "opportunities"}
                     for name in ("Primary opportunity", "Additional opportunity")})
    snapshot = {"cutoff_at": AT, "timezone": "America/Chicago", "games": [{"tipoff_at": FUTURE}],
                "candidates": [{"id": "condition", "evidence_ids": list(evidence)}], "evidence": evidence}
    results = {"metrics": {"calls": 3, "elapsed_seconds": 24, "call_metrics": [{"raw": "internal"}]}}
    report = render_report(snapshot, results, {"mode": "quick", "model": "qwen2.5:3b"})
    assert "2:00 PM CST" in report["text"]
    assert all(item["label"] in report["text"] for item in list(evidence.values())[:5])
    assert "Primary opportunity" in report["text"]
    assert "Additional opportunity" not in report["text"]
    assert report["snapshot"]["evidence"] == evidence
    assert "3 local model calls" in report["text"]
    assert "internal" not in report["text"]
