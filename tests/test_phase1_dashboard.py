import json
from types import SimpleNamespace

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.phase1.dashboard import _pipeline_state
from src.phase1.storage import ParquetStore, job_lock


def status_app(root):
    return AppTest.from_string(
        f"from src.phase1.dashboard import render_data_status\nrender_data_status({str(root)!r})",
    )


def test_status_displays_pipeline_metrics_and_player_records(tmp_path):
    phase1 = ParquetStore(tmp_path)
    phase1.append({
        "players": pd.DataFrame([dict(player_id=7, player_name="Example Player", game_id="0022600100",
                                      game_date="2026-11-12", team="BOS", opponent="ATL", minutes=25,
                                      pts=19, reb=7, ast=3, played=True, started=True)]),
        "injuries": pd.DataFrame([dict(player_id=7, team_id=1610612738, game_id="0022600101",
                        status="Questionable", availability="uncertain", description="Ankle soreness",
                        event_time="2026-11-14T00:00:00Z", published_at="2026-11-13T22:00:00Z",
                        retrieved_at="2026-11-13T22:10:00Z")]),
    })
    report = dict(generated_at="2026-11-13T22:15:00Z", last_successful_update="2026-11-13T22:14:00Z",
                  current_season="2026-27", seasons={"2026-27": {"player_records": 1}},
                  latest_completed_game=dict(away_team="ATL", home_team="BOS", game_date="2026-11-12"),
                  upcoming_games=15, games_stored=1, player_game_records=1, team_game_records=2,
                  missing_games=[], injuries={"games_with_pregame_publication": 1}, advanced={"with_any": 0, "total": 1},
                  lineups={"actual_games": 1, "tracked_pregame_games": 0}, warnings=["Some data is missing."])
    (tmp_path / "quality.json").write_text(json.dumps(report), encoding="utf-8")
    app = status_app(tmp_path).run()
    assert not app.exception
    assert {metric.label: metric.value for metric in app.metric}["Latest completed game stored"] == "ATL at BOS"
    assert app.selectbox(key="phase1_player").options == ["Example Player (7)"]
    assert any("Uncertain availability" in frame.value.to_string() for frame in app.dataframe)
    assert any("Pregame publication" in frame.value.to_string() for frame in app.dataframe)
    assert any("CST" in metric.value for metric in app.metric)
    assert app.warning[0].value == "Some data is missing."


def test_manual_refresh_uses_pipeline_and_reports_a_running_writer(tmp_path, monkeypatch):
    commands = []

    def start(command, **_):
        commands.append(command)
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr("src.phase1.dashboard.subprocess.Popen", start)
    app = status_app(tmp_path).run()
    assert not app.exception
    assert app.info[0].value == "Run a data update to generate the first Phase 1 report."
    with job_lock(tmp_path):
        assert _pipeline_state(tmp_path) == "Running"
        assert status_app(tmp_path).run().button(key="phase1_update").disabled
    assert commands == []
    app.button(key="phase1_update").click().run()
    assert not app.exception
    assert app.button(key="phase1_update").disabled
    assert commands[0][1:7] == ["-m", "src.phase1", "--root", str(tmp_path), "update", "--jobs"]
