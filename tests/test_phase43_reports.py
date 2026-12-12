"""Verify local research exports, threshold language and measured mistakes."""
from streamlit.testing.v1 import AppTest

from src.court.components import leg_label, required_outcome
from src.phase1.storage import atomic_bytes
from src.phase43.mistakes import error_row, recurring
from src.phase43.reports import _wire, format_report


def test_threshold_language_preserves_integer_and_half_point_conditions():
    assert leg_label({"stat": "pts", "operator": ">", "threshold": 24.5}) == "Over 24.5 Points"
    assert required_outcome("pts", ">", 24.5) == "Needs 25 or more points."
    assert required_outcome("pts", "<", 24.5) == "Needs 24 or fewer points."
    assert "Exactly 24 can push" in required_outcome("pts", ">", 24)
    assert "push" not in required_outcome("reb", ">=", 5)
    assert "fewer" in required_outcome("ast", "<=", 5)
    assert "more than 29.5" in required_outcome("minutes", ">", 29.5)


def test_report_exports_and_inspects_frozen_evidence(tmp_path):
    day = "2026-12-11"
    root = tmp_path / "phase43" / "production" / "reports"
    key = "a" * 24
    report = {"publication": "Prospective nonmonetary research", "day": day, "source_forecast_at": "2026-12-11T22:30:00Z",
              "games": [{"id": "g", "away": "SAN", "home": "BOS", "tipoff": "2026-12-12T01:00:00Z",
                         "players_analyzed": 1, "injuries": []}],
              "single_candidates": [{"title": "Player · At least 3 assists", "leg": {}, "research": {
                  "claims": [{"id": "c", "label": "Recent appearances", "statement": "6 hits in 8 appearances.",
                              "validation_status": "observed", "observations": ["s"]},
                             {"id": "d", "label": "Rotation", "statement": "The starting lineup was unavailable.",
                              "observations": []}],
                  "observations": {"s": {"game_id": "earlier", "value": 6}},
                  "supporting": ["c"], "contradicting": ["d"],
                  "model": {"probability": .6, "projection": {"mean": 6, "interval": .8, "lower": 2, "upper": 10}}}}],
              "combinations": []}
    atomic_bytes(root / "versions" / f"{key}.json", _wire(report))
    atomic_bytes(root / "latest" / f"{day}.json", _wire({"id": key}))
    markdown = format_report(report)
    assert "6 hits in 8 appearances. [c]" in markdown and "game IDs earlier" in markdown
    assert "The starting lineup was unavailable. [d]" in markdown
    assert "Prediction interval 2 to 10" in markdown
    assert not format_report(report, markdown=False).startswith("#")
    app = AppTest.from_string(
        "from src.court.app import render_app\n"
        "from src.phase2.config import ServiceSettings\n"
        f"render_app(ServiceSettings.load(root={str(tmp_path)!r}), now='2026-12-11T23:00:00Z')\n"
    )
    app.query_params["view"] = "daily-research"
    app.run()
    assert not app.exception
    assert any("Prediction interval" in item.proto.body for item in app.get("html"))
    assert app.title[0].value == "Daily Research"
    assert {item.proto.label for item in app.get("download_button")} == {"Markdown", "Plain text", "JSON evidence"}
    assert any("Copy Research Report" in item.proto.body for item in app.get("html"))


def test_errors_compare_observed_outcomes_with_saved_projections():
    row = {"target": "pts", "probability": .92, "outcome": 0, "actual_value": 16, "actual": {"minutes": 25, "played": True},
           "snapshot_id": 1, "prediction_id": 2, "game_id": "g", "player_id": 3, "threshold": 20., "operator": ">=",
           "model_version": "v", "cutoff_at": "t", "evaluated_at": "later", "box_revision": "b",
           "evaluation_status": "evaluated", "brier": .8464}
    result = error_row(row, {"minutes": {"mean": 30}})
    assert result["differences"] == {"minutes": {"expected": 30, "actual": 25, "actual_minus_expected": -5}}
    assert result["actual_participation"] and result["log_loss"] > 2
    assert recurring([result]) == []
