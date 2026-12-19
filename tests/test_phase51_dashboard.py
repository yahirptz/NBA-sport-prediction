"""Exercise final research cards and archive views without model or network I/O."""

from zoneinfo import ZoneInfo

from streamlit.testing.v1 import AppTest

from src.court.ai_results import _sample_calibration, combination_html
from src.court.data import DashboardSettings
from src.phase5.store import AnalysisStore

AT = "2026-12-13T20:00:00Z"
TIP = "2026-12-13T20:30:00Z"
LATER = "2026-12-14T02:00:00Z"

A = {"game_id": "0022600349", "home_team_id": 1610612751, "away_team_id": 1610612738, "tipoff_at": TIP}
B = {"game_id": "0022600350", "home_team_id": 1610612760, "away_team_id": 1610612744, "tipoff_at": TIP}
LEGS = [
    {"game_id": A["game_id"], "market_type": "player_prop", "stat": "pts", "threshold": 19.5, "operator": ">",
     "player_id": 1628369, "player_name": "Jayson Tatum", "team_id": A["away_team_id"], "team": "BOS", "opponent": "BKN",
     "tipoff_at": TIP, "probability": .62, "expected": 22.5, "interval": [15, 31], "availability": "confirmed_available",
     "validation_status": "champion"},
    {"game_id": B["game_id"], "market_type": "moneyline", "stat": "margin", "threshold": 0, "operator": ">",
     "team_id": B["home_team_id"], "team": "OKC", "opponent": "GSW", "tipoff_at": TIP, "probability": .78,
     "validation_status": "experimental"},
]


def combination(identity="combination"):
    return {"id": identity, "title": "Two-game combination", "legs": LEGS, "probability": .48, "cutoff_at": AT,
            "fair_odds": {"decimal": 2.08, "american": 108}, "sampling_interval": [.47, .49], "simulations": 12000,
            "independence_probability": .62 * .78, "model_version": "joint-v1"}


def test_card_discloses_original_simulation_and_requires_verified_market_quote():
    data = combination() | {"market_odds": {"american_odds": 143, "bookmaker": "Unverified source"}}
    kwargs = {"settings": DashboardSettings(), "zone": ZoneInfo("America/Chicago")}
    html = combination_html(data, **kwargs, grade={"status": "lost", "legs": [LEGS[0] | {
        "actual_value": 18.0, "status": "lost"}]})
    assert all(piece in html for piece in ("Jayson Tatum", "Over 19.5 Points", "48.0%", "62.0%",
                                          "Actual 18", "Unsuccessful", "2:30 PM CST", "+108", "12,000"))
    assert "Unverified source" not in html and "+143" not in html
    html = combination_html(data | {"market_odds": {"american_odds": 143, "bookmaker": "Verified quote",
                                                   "price_kind": "verified_quote"}}, **kwargs)
    assert "+143" in html and "Verified quote" in html


def test_archive_and_dashboard_reopen_phase51_report_without_inference(tmp_path, monkeypatch):
    def prohibited(*_args, **_kwargs):
        raise AssertionError("Archived dashboard should not execute inference or collect data")

    import requests
    from src.court import ai_research
    monkeypatch.setattr(requests.sessions.Session, "request", prohibited)
    monkeypatch.setattr(ai_research, "start_background", prohibited)
    monkeypatch.setattr(ai_research, "eligible_slate", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(ai_research, "evidence_freshness", lambda *_args, **_kwargs: {"status": "no_games"})

    store = AnalysisStore(tmp_path, now=lambda: AT)
    saved = store.start({"mode": "deep", "model": "local:8b"})
    case = combination()
    reference = {"label": "Small comparable rotation sample", "text": "The archived evidence supports caution."}
    report = {"final_prediction": {"status": "abstained", "primary": None, "alternatives": [case],
              "reasons": ["Joint validation is experimental."], "summary": "The Head preserved the specialist's concern."},
              "analysis": {"discussion": [{"round": 3, "kind": "challenge", "role": "Skeptic Analyst", "verified": True,
                           "status": "unresolved", "finding": reference["text"], "evidence_ids": ["fact-1"]}]},
              "snapshot": {"evidence": {"fact-1": reference}, "candidates": []},
              "model": {"digest": "a" * 64}, "markdown": "## Frozen report", "text": "Frozen report"}
    with store.worker(saved["id"]):
        store.finish(saved["id"], "completed", report, games=[A, B], forecasts=[case])
    settlement = case | {"status": "won", "legs": [item | {"status": "won"} for item in LEGS]}
    store.append_grade(saved["id"], "confirmed-boxes", {"evaluated_at": LATER, "forecasts": [settlement]})
    item, = store.prediction_history()
    assert item["combination"]["probability"] == .48
    assert item["published_at"] and item["grade"]["status"] == "won"

    app = AppTest.from_string(f"""
from src.court.app import render_app
from src.phase2.config import ServiceSettings
render_app(ServiceSettings.load(root={str(tmp_path)!r}), now={AT!r})
""", default_timeout=20)
    app.query_params["view"] = "ai-research"
    app.run()
    assert not app.exception
    rendered = " ".join(item.proto.body for item in app.get("html"))
    assert "No Validated Combination Available" in rendered
    assert "Skeptic Analyst" in rendered and "Small comparable rotation sample" in rendered
    assert "Successful" in rendered
    headers = [node.value for node in app.subheader]
    assert headers.index("AI's Best Research Prediction") < headers.index("AI Prediction History")
    assert {item.proto.label for item in app.get("download_button")} == {"Download Markdown", "Download text", "Download JSON"}


def test_calibration_uses_verified_nonoverlapping_game_groups():
    rows = []
    for number, (games, outcome) in enumerate(((["A", "B"], "won"), (["B", "C"], "lost"),
                                               (["D", "E"], "lost"), (["F", "G"], "push"))):
        rows.append({"created_at": AT, "published_at": f"2026-12-13T20:0{number}:00Z", "kind": "primary",
                     "combination": {"legs": [{"game_id": game} for game in games], "probability": .45},
                     "grade": {"status": outcome}})
    sample, days = _sample_calibration(list(reversed(rows)), ZoneInfo("America/Chicago"))
    assert sample == [(.45, 1), (.45, 0)]
    assert len(days) == 1
