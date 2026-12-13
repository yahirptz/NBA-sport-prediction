"""Deterministic multi-game Economy-mode replay with isolated synthetic evidence."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import pandas as pd

from src.phase1.pipeline import Pipeline
from src.phase1.storage import timestamp
from src.phase1.validation import TEAM_IDS
from src.phase2.config import ServiceSettings
from src.phase2.ledger import Ledger
from src.phase2.prediction import Predictor
from src.phase2.service import Service
from src.phase3.config import LearningSettings
from src.phase3.deployment import ModelStore
from src.phase3.inference import AdaptivePredictor
from src.phase3.jobs import LearningSupervisor
from src.phase3.learning import run_training
from src.phase3.training import fit_candidate
from src.phase4.analysis import PropEngine
from src.phase4.config import PropSettings, SelectionPolicy
from src.phase4.simulation import TIPOFF, _Clock, _TrainingProcess, _game, _player, _stats
from src.phase42.config import IntelligenceSettings
from src.phase42.ledger import SlateLedger
from src.phase42.service import IntelligenceEngine
from src.preprocess import PROCESSED, STATS

FIXTURE_GAMES = ("0022600520", "0022600521")
CLUBS = (("ATL", "BOS"), ("CHI", "MIA"))
SOURCE = "https://fixture.invalid/phase42-slate-replay"


def _fixture(identity, tip, home, away):
    return _game(identity, tip) | {"home_team": home, "away_team": away,
                                  "home_team_id": TEAM_IDS[home], "away_team_id": TEAM_IDS[away]}


def _box(game, offset, source):
    players, teams = [], []
    for side, other in (("home", "away"), ("away", "home")):
        club, opponent = game[f"{side}_team"], game[f"{other}_team"]
        home = side == "home"
        context = {"game_id": game["game_id"], "game_date": game["game_date"], "season": game["season"],
                   "team": club, "opponent": opponent, "team_id": TEAM_IDS[club], "opponent_id": TEAM_IDS[opponent],
                   "home": home} | source
        rotation = []
        for index in range(7):
            row = _player(club, index) | context | {"played": index < 6, "started": index < 5}
            if row["played"]:
                made = 6 + (index + offset) % 6 + int(home and offset % 3 == 0)
                free_throws = (index + offset * (1 if home else 2)) % 7 + int(home)
                threes = (index + offset) % 4
                points = 2*made + threes + free_throws
                rotation_stat = _stats(index, home, offset, minutes=40 if index % 2 else 37 + index % 5)
                row |= rotation_stat | {"fgm": made, "fga": made + (4 + offset % 7), "fg3m": threes, "fg3a": threes + 3,
                                        "ftm": free_throws, "fta": free_throws + 2, "pts": points,
                                        "ast": (index + offset // 3) % 8}
            rotation.append(row)
        teams.append(context | {name: sum(row.get(name, 0) for row in rotation) for name in STATS} | {"minutes": 48})
        players.extend(rotation)
    return players, teams


def _history(now):
    players, teams, versions = [], [], []
    for index, day in enumerate(pd.date_range("2026-10-10", periods=48)):
        local_tip = (day + pd.Timedelta(hours=19)).tz_localize("America/Chicago")
        for n, pair in enumerate(CLUBS):
            home, away = pair if (index + n) % 2 else pair[::-1]
            game = _fixture(f"002260{300 + index * 2 + n:04d}", local_tip, home, away)
            observed = {"revision": "seed", "source": SOURCE, "retrieved_at": now.isoformat()}
            player_rows, team_rows = _box(game, index + n, observed)
            players.extend(player_rows)
            teams.extend(team_rows)
            versions.append({"game_id": game["game_id"], **observed})
    return {"players": pd.DataFrame(players), "teams": pd.DataFrame(teams), "box_versions": pd.DataFrame(versions)}


def _training_summary(run):
    comparisons = []
    for candidate in run.get("candidates", ()):
        decision = candidate["decision"]
        comparisons.append({"target": candidate["target_key"], "baseline": decision["champion_version"],
                            "historical_rows": decision["historical"]["n"], "paired_shadow_rows": decision["shadow"]["n"],
                            "qualified": decision["qualified"], "promoted": bool(candidate["promotion"]),
                            "reasons": decision["reasons"]})
    team = run.get("team_candidate") or {}
    return {key: run.get(key) for key in ("slot", "status", "new_games", "new_appearances")} | {
        "comparisons": comparisons, "team_candidate_status": team.get("status"),
        "team_candidate_validation": team.get("validation_status"), "dataset_prepared": bool(run.get("dataset_manifest"))}


class _OfflineNBA:
    def __init__(self, clock):
        self.clock = clock
        self.games = [_fixture(gid, TIPOFF + timedelta(minutes=30 * idx), *CLUBS[idx])
                      for idx, gid in enumerate(FIXTURE_GAMES)]
        self.calls = []

    def _source(self):
        return {"source": SOURCE, "retrieved_at": self.clock().isoformat()}

    def schedule(self, _season):
        self.calls.append(("schedule", self.clock().isoformat()))
        return [game | self._source() for game in self.games]

    def game_statuses(self, games):
        self.calls.append(("scoreboard", self.clock().isoformat()))
        ids = {game["game_id"] for game in games}
        return [game | self._source() for game in self.games if game["game_id"] in ids]

    def rosters(self, _season):
        self.calls.append(("rosters", self.clock().isoformat()))
        return [_player(code, index) | self._source() for pair in CLUBS for code in pair for index in range(7)]

    def lineups(self, _games, _roster):
        self.calls.append(("lineups", self.clock().isoformat()))
        return []

    def box_score(self, game):
        self.calls.append((f"box:{game['game_id']}", self.clock().isoformat()))
        return _box(game, 55 + FIXTURE_GAMES.index(game["game_id"]), self._source())

    def finish(self, index):
        game = self.games[index]
        game.update(status="final", actual_tipoff_at=game["tipoff_at"], game_minutes=48, overtime_periods=0)


class _OfflineInjuries:
    failures = ()

    def __init__(self, clock):
        self.clock, self.requests = clock, []
        self.successful_reports = ()

    def reports(self, games, _rosters, **_):
        now = self.clock()
        stamp = (now - timedelta(minutes=1)).isoformat()
        self.requests.append(now.isoformat())
        observed = []
        for game in games:
            if game["status"] != "scheduled" or not now < timestamp(game.get("tipoff_at")) <= now + timedelta(hours=3):
                continue
            for team in (game["home_team"], game["away_team"]):
                for pos in range(7):
                    role = "Questionable" if pos == 5 and now > TIPOFF - timedelta(minutes=120) else "Available"
                    observed.append(_player(team, pos) | {
                        "game_id": game["game_id"], "report_id": stamp, "event_time": game["tipoff_at"],
                        "published_at": stamp, "retrieved_at": now.isoformat(), "source": SOURCE,
                        "submission_status": "submitted", "status": role,
                        "availability": "uncertain" if role == "Questionable" else "confirmed_available",
                    })
        self.successful_reports = (stamp,) if observed else ()
        return observed


def _execute(root):
    repo = Path(__file__).resolve().parents[2]
    path = repo / "phase1.toml"
    settings = ServiceSettings.load(path, root=root).with_mode("economy")
    settings = replace(settings, environment="simulation", model_directory=repo / "models",
                       phase1=replace(settings.phase1, historical_start=2026))
    clock = _Clock()
    nba, injuries = _OfflineNBA(clock), _OfflineInjuries(clock)
    pipeline = Pipeline(settings.phase1, nba, injuries, now=clock, bootstrap=_history)
    ledger = Ledger(root, now=clock, environment="simulation")
    model_store = ModelStore(root, now=clock, environment="simulation")
    predictor = AdaptivePredictor(Predictor(settings.model_directory, training_path=repo / PROCESSED), model_store, now=clock)
    prop_config = PropSettings(simulations=5000, selection=SelectionPolicy(max_candidates=8, max_combinations=4))
    props = PropEngine(root, prop_config, environment="simulation", now=clock)
    config = IntelligenceSettings(max_candidates=32, max_evaluations=240, max_saved_combinations=20,
                                  player_lines={"pts": (17.5, 22.5), "reb": (5.5,), "ast": (3.5,), "ftm": (2.5, 4.5)})
    engine = IntelligenceEngine(root, config, environment="simulation", now=clock)
    policy = LearningSettings(minimum_new_games=1, minimum_new_appearances=10, nightly_targets=("regression:minutes",),
                              nightly_algorithms=("ridge",), promotion={"require_shadow": True, "min_rows": 42, "min_dates": 3,
                                                                        "bootstrap_samples": 99})
    workers, training = {}, []

    def spawn(command, **_):
        worker = _TrainingProcess()
        workers[command[-1]] = worker
        return worker

    def fit(dataset, target, **options):
        return fit_candidate(dataset, target, **(options | {"columns": ("home",)}))

    supervisor = LearningSupervisor(settings, policy, service_config=path, clock=clock, spawn=spawn)
    service = Service(settings, pipeline, ledger, predictor, props=props, intelligence=engine, learning=supervisor)

    def tick(minutes, network=True):
        clock.at(minutes)
        result = service.tick(network=network)
        for slot, child in workers.items():
            if child.returncode is None:
                run = run_training(settings, policy, slot, now=clock, fit=fit)
                training.append(_training_summary(run))
                child.returncode = 0
        return result

    tick(-600)
    from src.phase43.reports import write_report as write_research
    from src.phase45.claims import grade_claims

    for minute in (-180, -150, -15, -5, 0, 15, 25, 30):
        tick(minute, network=minute not in {-5, 0, 25, 30})
        if minute in {-5, 25}:
            write_research(settings, pipeline.store.view(), engine.store.slate(), now=clock())
    forecasts = engine.ledger.records(mode="individual")
    selections = engine.ledger.records(mode="shadow")
    teams = [record["team_forecast"] for gid in FIXTURE_GAMES if (record := engine.store.game(gid))]
    available = {str(player.get("availability")) for gid in FIXTURE_GAMES
                 for player in props.analyses.game(gid)["players"]}
    eligible_mixed = [row for row in selections if row["market_group"] == "mixed"]
    nba.finish(0)
    first = tick(180)
    partial = engine.ledger.records(mode="shadow")
    # Reopen the ledgers and service to verify the late game finishes a frozen selection.
    engine = IntelligenceEngine(root, config, environment="simulation", now=clock)
    service = Service(settings, pipeline, ledger, predictor, props=props, intelligence=engine, learning=supervisor)
    nba.finish(1)
    second = tick(210)
    settled = engine.ledger.records(mode="shadow")
    tick(530)
    from src.phase44.errors import write_reliability

    reliability = write_reliability(settings, clock())
    claims = grade_claims(settings, pipeline.store.view(), now=clock())
    immutable = {row["id"]: row["probability"] for row in selections} == {row["id"]: row["probability"] for row in settled}
    return {"environment": "simulation", "api_mode": "economy", "game_ids": list(FIXTURE_GAMES),
            "fixture_requests": [name for name, _ in nba.calls], "availability_refreshes": len(injuries.requests),
            "pregame_availability_states": sorted(available),
            "external_requests": 0, "individual_predictions": len(forecasts),
            "forecast_markets": sorted({row["legs"][0]["market_type"] for row in forecasts}),
            "phase2_evaluated": first["evaluated"] + second["evaluated"],
            "reliability_rows": reliability["records"], "reliability_games": reliability["games"],
            "research_claims": claims,
            "slate_individual_evaluated": engine.ledger.summary("individual")["scored"],
            "team_feature_count": len(set().union(*(team["features"] for team in teams))),
            "frozen_shadow_combinations": len(selections), "mixed_shadow_combinations": len(eligible_mixed),
            "cross_player_shadow_combinations": sum(len({leg["player_id"] for leg in row["legs"] if leg["player_id"]}) > 1
                                                    for row in selections),
            "cross_game_shadow_combinations": sum(row["scope"] == "cross_game" for row in selections),
            "partially_settled_after_first_game": sum(row["status"] == "partial" for row in partial),
            "official_box_revisions": engine.ledger.evaluated_revisions(), "original_probabilities_immutable": immutable,
            "earliest_tipoff_lock_verified": bool(selections) and all(timestamp(row["created_at"]) < timestamp(row["lock_at"])
                                                                      for row in selections),
            "frozen_original_no_promotion": not model_store.champions(), "training_runs": training,
            "qualified_paper_combinations": len(engine.ledger.records(mode="paper")),
            "production_records": len(SlateLedger(root).records()), "shadow": engine.ledger.summary("shadow")}


def simulate_phase42(root=None):
    """Run the unified worker against two labeled fixture games with separate tipoffs and finishes."""
    if root is None:
        with TemporaryDirectory(prefix="nba-phase42-simulation-") as directory:
            return _execute(Path(directory))
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="phase42-simulation-", dir=root))
    return _execute(directory) | {"simulation_directory": str(directory)}
