"""Replay two simulated NBA days through the existing service and its local training worker."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.phase1.pipeline import Pipeline
from src.phase2.config import ServiceSettings
from src.phase2.evaluation import write_report
from src.phase2.ledger import Ledger
from src.phase2.prediction import Predictor
from src.phase2.service import Service
from src.phase3.config import LearningSettings
from src.phase3.deployment import ModelStore
from src.phase3.inference import AdaptivePredictor
from src.phase3.jobs import LearningSupervisor
from src.phase3.learning import run_training
from src.phase3.training import fit_candidate
from test_phase2_service import AWAY, GAME, HOME, SOURCE, TIP, Clock, FixtureInjuries, FixtureNba, matchup

MINUTES = "regression:minutes"


class LocalTrainingProcess:
    """Use the real worker function with the same simulation clock, without a wall-clock process."""

    returncode = None

    def poll(self):
        return self.returncode


def historical_turns(now):
    players, versions = [], []
    days = pd.date_range("2026-10-21", periods=40)
    for offset, day in enumerate(days):
        game_id = f"002260{400 + offset:04d}"
        versions.append(dict(game_id=game_id, revision="seed", reason="seed", retrieved_at=now.isoformat()))
        for team, other, code, opponent, first in ((HOME, AWAY, "ATL", "BOS", True), (AWAY, HOME, "BOS", "ATL", False)):
            home = first if offset % 2 == 0 else not first
            for index in range(7):
                # In this fixture the resting rotation permits longer minutes at home.
                made = 12 if index == 0 else 2
                players.append(dict(game_id=game_id, player_id=team * 10 + index, player_name=f"Fixture {team} {index}",
                                    game_date=day.date().isoformat(), season="2026-27", team_id=team,
                                    opponent_id=other, team=code, opponent=opponent, home=home, played=True,
                                    started=index < 5, revision="seed", minutes=41. if home else 17.,
                                    pts=made * 2, ast=3, fgm=made, fga=made + 2, fg3m=0, fg3a=1, ftm=0,
                                    fta=0, reb=5, oreb=1, dreb=4, stl=0, blk=0, tov=0, pf=1, plus_minus=0,
                                    source=SOURCE, retrieved_at=now.isoformat()))
    return {"players": pd.DataFrame(players), "box_versions": pd.DataFrame(versions)}


class RotationFixtureNba(FixtureNba):
    def box_score(self, game):
        players, teams = super().box_score(game)
        for player in players:
            if player["played"]:
                player["minutes"] = 41. if player["home"] else 17.
        return players, teams


@pytest.mark.parametrize("require_shadow", [False, True], ids=["historical-policy", "prospective-shadow-policy"])
def test_simulated_service_trains_promotes_serves_and_rolls_back(tmp_path, require_shadow):
    clock = Clock()
    phase2 = replace(ServiceSettings.load(root=tmp_path).with_mode("detailed"), environment="simulation")
    if require_shadow:
        phase2 = replace(phase2, phase1=replace(phase2.phase1, intervals=phase2.phase1.intervals | {"features": 0}))
    training = LearningSettings(
        minimum_new_games=1, minimum_new_appearances=10, nightly_targets=(MINUTES,), nightly_algorithms=("tree", "ridge"),
        promotion={"require_shadow": require_shadow, "min_rows": 42, "min_dates": 3, "bootstrap_samples": 99,
                   "min_shadow_rows": 20, "min_shadow_dates": 2},
    )
    nba = RotationFixtureNba(clock)
    pipeline = Pipeline(phase2.phase1, nba, FixtureInjuries(clock), now=clock, bootstrap=historical_turns)
    ledger = Ledger(tmp_path, now=clock, environment="simulation")
    models = ModelStore(tmp_path, now=clock, environment="simulation")
    predictor = AdaptivePredictor(Predictor(), models, now=clock)
    launched = []

    def local_spawn(command, **options):
        assert command[-2] == "worker"
        assert str(tmp_path) in command
        assert options["env"]["OMP_NUM_THREADS"] == str(training.threads)
        child = LocalTrainingProcess()
        launched.append((command[-1], child))
        return child

    def candidate(dataset, target, *, algorithm, **options):
        # Both candidates actually fit. The weak one only sees the opponent, which
        # carries no usable information for minutes in the simulated matchups.
        columns = ("opponent",) if algorithm == "tree" else ("home",)
        return fit_candidate(dataset, target, algorithm=algorithm, columns=columns, **options)

    def complete_worker():
        slot, child = launched[-1]
        report = run_training(phase2, training, slot, now=clock, fit=candidate)
        child.returncode = 0
        return report

    def schedule_day(day):
        gid = f"002260{500 + day:04d}"
        game_time = TIP + timedelta(days=day)
        if not any(record["game_id"] == gid for record in nba.games):
            local = game_time.astimezone(ZoneInfo("America/Chicago")).date().isoformat()
            nba.games.append(matchup(gid, game_time) | {"game_date": local})
        return gid

    def play_day(day, expected_role):
        gid = schedule_day(day)
        clock.at((day - 1) * 1440 + 810)
        service.tick()
        clock.at(day * 1440 - 180)
        assert service.tick()["saved"] == 1
        clock.at(day * 1440 - 5)
        assert service.tick()["saved"] == 1
        official = ledger.predictions(gid, official_only=True)
        fitted = [entry for row in official for entry in
                  row["context_features"]["phase3_projections"][MINUTES] if entry["role"] == expected_role]
        assert fitted
        assert all(item["lower"] <= item["median"] <= item["upper"] for item in fitted)
        clock.at(day * 1440)
        service.tick()
        assert ledger.games(gid)[0]["lifecycle"] == "locked"
        next(record for record in nba.games if record["game_id"] == gid)["status"] = "final"
        clock.at(day * 1440 + 150)
        assert service.tick()["evaluated"] > 0
        return gid, fitted

    supervisor = LearningSupervisor(phase2, training, clock=clock, spawn=local_spawn)
    service = Service(phase2, pipeline, ledger, predictor, report_writer=write_report, learning=supervisor)
    clock.at(-600)
    assert service.tick()["games"] == 1
    assert complete_worker()["status"] == "skipped"
    clock.at(-180)
    assert service.tick()["saved"] == 1
    clock.at(-5)
    assert service.tick()["saved"] == 1
    clock.at(0)
    service.tick()
    before = ledger.predictions(GAME, official_only=True)
    assert before and ledger.games(GAME)[0]["lifecycle"] == "locked"
    assert not any("phase3_projections" in row["context_features"] for row in before)
    assert not models.champions()

    nba.games[0]["status"] = "final"
    first_upcoming = schedule_day(1)
    clock.at(150)
    assert service.tick()["evaluated"] > 0
    captured = ledger.evaluations(GAME, official_only=True, model_only=True)
    assert any(row["actual_value"] == 24 and row["outcome"] == 1 for row in captured)
    assert ledger.evaluation_revisions()[GAME]
    if not require_shadow:
        assert first_upcoming in set(pipeline.store.view().read("feature_runs").game_id)

    # Four hours and 30 minutes after the first tip is still before 3 a.m. Central.
    clock.at(270)
    service.tick()
    assert len(launched) == 1
    clock.at(510)
    service.tick()
    assert launched[-1][0] == "2026-12-04-nightly"
    nba_calls = list(nba.calls)
    result = complete_worker()
    assert nba.calls == nba_calls
    assert result["status"] == "completed", result
    assert result["new_games"] == 1 and result["new_appearances"] == 12
    by_algorithm = {row["algorithm"]: row for row in result["candidates"]}
    assert not by_algorithm["tree"]["decision"]["historical_qualified"]
    ridge = by_algorithm["ridge"]
    assert ridge["decision"]["historical_qualified"]
    assert models.manifest(ridge["version"])["training_rows"] > 0
    assert Path(result["dataset_manifest"]).is_file()
    first_bundle_version = ridge["version"]
    service.tick()
    assert len(launched) == 2
    assert run_training(phase2, training, launched[-1][0], now=clock, fit=candidate) == result

    if require_shadow:
        assert not ridge["decision"]["qualified"]
        assert ridge["decision"]["shadow_required"]
        assert models.champions() == {}
        for day in (1, 2):
            _, shadow = play_day(day, "shadow")
            assert {item["version"] for item in shadow} == {first_bundle_version}
            assert models.champions() == {}
            clock.at(day * 1440 + 510)
            service.tick()
            reviewed = complete_worker()
            if day == 1:
                assert models.champions() == {}
            else:
                approval = next(item for item in reviewed["reviews"] if item["version"] == first_bundle_version)
                assert approval["decision"]["shadow"]["dates"] >= 2
                assert approval["promotion"]["action"] == "promotion"
        served_day = 3
    else:
        assert ridge["decision"]["qualified"]
        assert ridge["promotion"]["action"] == "promotion"
        served_day = 1

    deployed = models.champion(MINUTES)
    assert deployed["version"] == first_bundle_version
    assert len(models.history(MINUTES)) == 1
    next_id, projections = play_day(served_day, "champion")
    assert {item["version"] for item in projections} == {deployed["version"]}
    fields = ("prediction_id", "model_version", "probability", "created_at")
    assert [tuple(item[name] for name in fields) for item in ledger.predictions(GAME, official_only=True)] == [
        tuple(item[name] for name in fields) for item in before
    ]
    assert ledger.evaluation_revisions()[next_id]
    artifact = models.root / "models" / deployed["version"] / "model.joblib"
    artifact.write_bytes(b"simulated damaged model")
    assert models.health_check(MINUTES)["status"] == "rolled_back"
    assert models.champions() == {}
    assert models.history(MINUTES)[-1]["previous_version"] == deployed["version"]
    assert artifact.exists()
    assert not (tmp_path / "predictions.sqlite3").exists()
    assert not (tmp_path / "phase3").exists()
