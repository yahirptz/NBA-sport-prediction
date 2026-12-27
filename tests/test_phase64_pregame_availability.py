"""V6.4 cached lineup evidence does not turn historical starters into confirmations."""

import json
from types import SimpleNamespace

import pandas as pd

from src.phase1.pipeline import Pipeline
from src.phase1.pregame import PROJECTED_SOURCE, project_lineups, read_bulletin, visible
from src.phase1.sources import validate_lineups
from src.phase1.storage import ParquetStore
from src.phase1.validation import TEAM_IDS
from src.phase2.prediction import _lineup, _workload
from src.phase2.scheduler import collection_jobs
from src.phase43.context import ContextResearch


NOW = pd.Timestamp("2026-12-23T23:45:00Z")
TIP = NOW + pd.Timedelta(minutes=15)
HOME, AWAY = TEAM_IDS["ATL"], TEAM_IDS["BOS"]
GAME = {"game_id": "0022600410", "tipoff_at": TIP.isoformat(), "status": "scheduled",
        "home_team_id": HOME, "away_team_id": AWAY}


def _cached(root):
    observed, revisions = [], []
    for offset in reversed(range(1, 5)):
        tip = TIP - pd.Timedelta(days=offset)
        game_id, revision = f"002260040{offset}", f"r{offset}"
        final = (tip + pd.Timedelta(hours=3)).isoformat()
        revisions.append({"game_id": game_id, "revision": revision, "retrieved_at": final})
        for team, ids in ((HOME, (1, 2, 3, 4, 6 if offset > 1 else 5)), (AWAY, range(11, 16))):
            for pid in ids:
                observed.append({"game_id": game_id, "team_id": team, "player_id": pid, "status": "actual",
                                 "revision": revision, "event_time": tip.isoformat(), "observed_at": final,
                                 "retrieved_at": final, "source": "history"})
    # A late correction and a same-game actual lineup remain unavailable to the forecast.
    revisions.append({"game_id": "0022600401", "revision": "late", "retrieved_at": TIP.isoformat()})
    observed.extend([{**row, "revision": "late", "retrieved_at": TIP.isoformat(), "player_id": row["player_id"] + 100}
                     for row in observed if row["game_id"] == "0022600401"])
    rosters = [{"team_id": team, "player_id": pid, "player_name": f"Player {pid}", "snapshot_id": str(team),
                "as_of_date": "2026-12-23", "retrieved_at": (NOW - pd.Timedelta(hours=1)).isoformat()}
               for team, ids in ((HOME, range(1, 7)), (AWAY, range(11, 17))) for pid in ids]
    report = {"game_id": GAME["game_id"], "team_id": HOME, "report_id": "current", "event_time": TIP.isoformat(),
              "published_at": (NOW - pd.Timedelta(minutes=10)).isoformat(),
              "retrieved_at": (NOW - pd.Timedelta(minutes=9)).isoformat(), "source": "official archive"}
    injuries = [report | {"player_id": 1, "availability": "confirmed_unavailable", "status": "out"},
                report | {"player_id": 2, "availability": "uncertain", "status": "questionable"}]
    store = ParquetStore(root)
    store.append({"games": pd.DataFrame([GAME]), "lineups": pd.DataFrame(observed),
                  "box_versions": pd.DataFrame(revisions), "rosters": pd.DataFrame(rosters),
                  "injuries": pd.DataFrame(injuries)})
    return store


def test_existing_economy_job_projects_five_per_team_and_keeps_status(tmp_path):
    store = _cached(tmp_path)
    view = store.view()
    projected = project_lineups(view, [GAME], view.read("rosters"), NOW)
    home = [row for row in projected if row["team_id"] == HOME]
    assert {row["player_id"] for row in home} == {2, 3, 4, 5, 6}
    assert len(projected) == 10
    assert all(row["status"] == "projected" and row["source"] == PROJECTED_SOURCE for row in projected)
    assert next(row for row in home if row["player_id"] == 2)["projection_availability"] == "uncertain"
    assert next(row for row in home if row["player_id"] == 3)["projection_availability"] == "missing"

    class UnavailableProvider:
        def lineups(self, games, rosters):
            raise ValueError("source unavailable")

    assert "lineups" in collection_jobs("last_external", "economy")
    settings = SimpleNamespace(root=tmp_path, feature_horizon_hours=6, pregame_bulletin=None)
    pipeline = Pipeline(settings, UnavailableProvider(), None, store=store, now=lambda: NOW)
    pipeline.lineups()
    pipeline.lineups()
    stored = store.view().read("lineups")
    assert len(stored.loc[stored.status.eq("projected")]) == 10
    packet = ContextResearch(store.view(), NOW)._pregame_lineup(GAME)
    assert len(packet) == 10 and all(row["status"] == "projected" for row in packet)


def test_confirmed_bulletin_is_distinct_and_later_out_can_make_it_stale(tmp_path):
    store = _cached(tmp_path)
    bulletin = tmp_path / "authorized-feed.json"
    common = {"game_id": GAME["game_id"], "team_id": HOME, "source": "https://example.org/team/announcement",
              "published_at": (NOW - pd.Timedelta(minutes=20)).isoformat(), "status": "confirmed"}
    bulletin.write_text(json.dumps({"lineups": [common | {"player_id": pid} for pid in range(1, 6)],
                                    "workload": [common | {"player_id": 5, "minutes_cap": 25, "returning_from_injury": True},
                                                 common | {"player_id": 3, "minutes_cap": 62}]}))
    raw, work = read_bulletin(bulletin, [GAME], NOW)
    confirmed = validate_lineups(raw, {GAME["game_id"]: GAME}, NOW)
    assert len(confirmed) == 5 and work[0]["minutes_cap"] == 25 and len(work) == 1
    store.append({"lineups": pd.DataFrame(confirmed), "pregame_workload": pd.DataFrame(work)})
    lookup = store.view()
    lineup, _ = _lineup(lookup, GAME["game_id"], HOME, NOW, TIP)
    assert lineup[1]["lineup_status"] == "confirmed"
    stale, _ = _lineup(lookup, GAME["game_id"], HOME, NOW, TIP,
                       later_out=(NOW - pd.Timedelta(minutes=10), {1}))
    assert stale[1]["lineup_status"] == "stale" and stale[1]["expected_starter"] is None
    selected = ContextResearch(lookup, NOW)._pregame_lineup(GAME)
    assert len(selected) == 5 and all(row["status"] == "stale" for row in selected)
    payload = _workload(lookup, GAME["game_id"], HOME, NOW, TIP, max_hours=8)
    assert payload[5]["status"] == "confirmed" and payload[5]["returning_from_injury"] is True
    assert _workload(lookup, GAME["game_id"], HOME, NOW - pd.Timedelta(seconds=1), TIP, max_hours=8) == {}


def test_source_validation_rejects_actual_tipoff_and_incomplete_confirmations():
    input_clock = (NOW - pd.Timedelta(minutes=2)).isoformat()
    rows = [{"game_id": GAME["game_id"], "team_id": HOME, "player_id": pid, "status": "confirmed",
             "observed_at": NOW.isoformat(), "published_at": input_clock, "retrieved_at": NOW.isoformat(),
             "source": "https://example.org/team/announcement"} for pid in range(1, 6)]
    assert validate_lineups(rows[:-1], {GAME["game_id"]: GAME}, NOW) == []
    assert validate_lineups(rows, {GAME["game_id"]: GAME | {"actual_tipoff_at": NOW.isoformat()}}, NOW) == []
    future_publication = [row | {"published_at": TIP.isoformat()} for row in rows]
    assert validate_lineups(future_publication, {GAME["game_id"]: GAME}, NOW) == []


def test_workload_cutoff_drops_every_invalid_or_late_row(tmp_path):
    store = _cached(tmp_path)
    early = (NOW - pd.Timedelta(minutes=10)).isoformat()
    late = (NOW + pd.Timedelta(seconds=1)).isoformat()
    valid = {"game_id": GAME["game_id"], "team_id": HOME, "status": "confirmed", "event_time": TIP.isoformat(),
             "player_id": 1, "published_at": early, "retrieved_at": early, "minutes_cap": 24}
    rejected = [valid | {"player_id": 2, "retrieved_at": late}, valid | {"player_id": 3, "available_at": late},
                valid | {"player_id": 4, "published_at": "unknown"}, valid | {"player_id": 5, "retrieved_at": None}]
    store.append({"pregame_workload": pd.DataFrame(rejected)})
    assert _workload(store.view(), GAME["game_id"], HOME, NOW, TIP, max_hours=8) == {}
    frame = pd.DataFrame(rejected, index=[8, 3, 4, 2])
    assert visible(frame, NOW, required=("published_at", "retrieved_at")).empty
    store.append({"pregame_workload": pd.DataFrame([valid, valid | {"minutes_cap": 12, "retrieved_at": late}])})
    result = _workload(store.view(), GAME["game_id"], HOME, NOW, TIP, max_hours=8)
    assert list(result) == [1]
    assert result[1]["minutes_cap"] == 24
