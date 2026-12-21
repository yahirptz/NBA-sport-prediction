"""AI history renders preserved forecast and result records without running inference."""
from datetime import datetime, timedelta, timezone

from streamlit.testing.v1 import AppTest

from src.phase5.store import AnalysisStore


CLOCK = "2026-12-20T19:00:00Z"


def seed_history(root):
    store = AnalysisStore(root, now=lambda: CLOCK)
    dates = datetime(2026, 12, 15, 21, tzinfo=timezone.utc)
    for number, role, status, title, probability in (
        (0, "primary", "lost", "Boston and Oklahoma City · two-game study", .55),
        (1, "alternative", "won", "Experimental scoring and margin study", .60),
        (2, "primary", "won", "Boston and Oklahoma City · two-leg forecast", .57),
        (3, "alternative", "pending", "Experimental early-slate combination", .52),
    ):
        at = dates + timedelta(days=number)
        tip = (at + timedelta(hours=1)).isoformat()
        final = (at + timedelta(hours=4)).isoformat()
        games = [{"game_id": f"00226003{2 * number + 40}", "away_team": away, "home_team": home, "tipoff_at": tip,
                  "away_team_id": away_id, "home_team_id": home_id}
                 for away, home, away_id, home_id in [("BOS", "BKN", 1610612738, 1610612751),
                                                     ("GSW", "OKC", 1610612744, 1610612760)]]
        games[1]["game_id"] = f"00226003{2 * number + 41}"
        first, second = games
        legs = [
            {"game_id": first["game_id"], "market_type": "player_prop", "stat": "pts", "threshold": 19.5, "operator": ">",
             "player_id": 1628369, "player_name": "Jayson Tatum", "team_id": first["away_team_id"],
             "team": "BOS", "opponent": "BKN", "tipoff_at": tip, "probability": .68, "expected": 23.5},
            {"game_id": second["game_id"], "market_type": "moneyline", "stat": "margin", "threshold": 0, "operator": ">",
             "team_id": second["home_team_id"], "team": "OKC", "opponent": "GSW", "tipoff_at": tip, "probability": .78,
             "expected": 5.8},
        ]
        case = {"id": f"fixture-{number}", "title": title, "legs": legs, "probability": probability,
                "cutoff_at": at.isoformat(), "model_version": "synthetic fixture",
                "summary": "The original review compared the player scoring condition with the independent team matchup.",
                "validated_combination": role == "primary"}
        publication = {"status": "selected", "primary": case if role == "primary" else None,
                       "alternatives": [case] if role == "alternative" else []}
        request = {"mode": "deep" if role == "primary" else "quick", "model": "local:fixture", "register": True}
        session_store = AnalysisStore(root, now=lambda: at)
        started = session_store.start(request)
        with session_store.worker(started["id"]):
            saved = session_store.finish(started["id"], "completed", {"final_prediction": publication},
                                         games=games, forecasts=[case | {"selection_role": role}])
        if status == "pending":
            continue
        original, = saved["publication"]["forecasts"]
        points = 17 if status == "lost" else 26
        boxes = [item | {"status": status if index == 0 else "won", "actual_value": value,
                          "box_revision": f"box-{number}-{index}", "observed_at": final}
                 for index, (item, value) in enumerate(zip(original["legs"], (points, 9), strict=True))]
        observed = {game["game_id"]: {"status": "final", "box_revision": f"box-{number}-{index}", "observed_at": final,
                                     "away_score": 112 if index == 0 else 106, "home_score": 106 if index == 0 else 115,
                                     "players": {"1628369": {"pts": points, "minutes": 34.0}} if index == 0 else {}}
                    for index, game in enumerate(games)}
        store.append_grade(started["id"], f"final-{number}", {
            "evaluated_at": final, "game_context": observed,
            "forecasts": [original | {"status": status, "exact_outcome": int(status == "won"),
                                      "outcome": int(status == "won"), "legs": boxes}],
        })
    return store


def test_dedicated_history_keeps_winners_losers_and_original_receipts(tmp_path, monkeypatch):
    from src.court import ai_research

    def prohibited(*args, **kwargs):
        raise AssertionError("Reading history must never request a model or a feed")

    monkeypatch.setattr(ai_research, "start_background", prohibited)
    monkeypatch.setattr(ai_research, "_local_models", prohibited)
    monkeypatch.setattr("requests.sessions.Session.request", prohibited)
    seed_history(tmp_path)
    app = AppTest.from_string(f"""
from src.court.app import render_app
from src.phase2.config import ServiceSettings

render_app(ServiceSettings.load(root={str(tmp_path)!r}), now={CLOCK!r})
""", default_timeout=20)
    app.query_params["view"] = "ai-research"
    app.query_params["section"] = "history"
    app.run()
    assert not app.exception
    markup = " ".join(item.proto.body for item in app.get("html"))
    for expected in ("data-outcome=\"won\"", "data-outcome=\"lost\"", "data-outcome=\"pending\"",
                     "Individual selection accuracy", "Brier score", "Log loss", "57.0%",
                     "Actual 26", "BOS 112", "Jayson Tatum", "Experimental alternative", "Main forecast"):
        assert expected in markup
    assert any(section.value == "AI Prediction History" for section in app.subheader)

    next(select for select in app.selectbox if select.label == "Result").select("lost").run()
    assert not app.exception
    cards = " ".join(item.proto.body for item in app.get("html") if '<article class="cp-history-card"' in item.proto.body)
    assert 'data-outcome="lost"' in cards and 'data-outcome="won"' not in cards
    assert "Actual 17" in cards and "55.0%" in cards

    next(select for select in app.selectbox if select.label == "Statistical category").select("moneyline").run()
    assert not app.exception
    assert any('data-outcome="lost"' in item.proto.body for item in app.get("html"))
