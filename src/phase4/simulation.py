"""Offline end-to-end replay of the NBA service with labeled synthetic inputs."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zoneinfo import ZoneInfo

import pandas as pd

from src.phase1.pipeline import Pipeline
from src.phase1.validation import TEAM_IDS
from src.phase2.config import ServiceSettings
from src.phase2.evaluation import write_report
from src.phase2.ledger import Ledger
from src.phase2.prediction import Predictor
from src.phase2.service import Service
from src.phase3.config import LearningSettings
from src.phase3.deployment import ModelStore
from src.phase3.inference import AdaptivePredictor
from src.phase3.jobs import LearningSupervisor, write_json
from src.phase3.learning import run_training
from src.phase3.training import fit_candidate
from src.phase4.config import PropSettings, SelectionPolicy
from src.phase4.joint import MODEL_VERSIONS, PHASE4_METHOD
from src.phase4.markets import MarketStore
from src.phase4.paper import PaperLedger
from src.preprocess import PROCESSED, STATS

TIPOFF = datetime(2026, 12, 4, 0, 30, tzinfo=timezone.utc)
GAME_ID = "0022600500"
MISSED_GAME = "0022600501"
SOURCE = "https://fixture.invalid/phase4-simulation"
TEAM_PAIRS = (("ATL", "BOS"), ("BOS", "ATL"))
PREGAME_MINUTES = (180, 120, 60, 30, 10, 5)


class _Clock:
    def __init__(self):
        self.at(-600)

    def at(self, minutes):
        self.value = TIPOFF + timedelta(minutes=minutes)

    def __call__(self):
        return self.value


def _game(identity, tipoff):
    return {
        "game_id": identity, "tipoff_at": tipoff.isoformat(), "season": "2026-27",
        "game_date": tipoff.astimezone(ZoneInfo("America/Chicago")).date().isoformat(),
        "status": "scheduled", "home_team_id": TEAM_IDS["ATL"], "away_team_id": TEAM_IDS["BOS"],
        "home_team": "ATL", "away_team": "BOS",
    }


def _player(code, index):
    return {"player_id": TEAM_IDS[code] * 10 + index, "player_name": f"Simulation {code} {index}",
            "team_id": TEAM_IDS[code]}


def _stats(index, home, offset, *, corrected=False, minutes=None):
    made = 1 if corrected else 8 + index % 3 + offset % 2
    rebounds = 4 + index % 3 + offset % 2
    return dict.fromkeys(STATS, 0) | {
        "minutes": minutes if minutes is not None else (40 if home else 29) + index % 3,
        "fgm": made, "fga": made + 5, "pts": 2 * made + 1, "fg3m": 1, "fg3a": 3,
        "oreb": 1, "dreb": rebounds - 1, "reb": rebounds, "ast": 4 + offset % 2,
        "pf": 1, "blk": index % 2, "stl": 1,
    }


def _history(now):
    players, versions = [], []
    for offset, day in enumerate(pd.date_range("2026-10-21", periods=40)):
        identity = f"002260{400 + offset:04d}"
        versions.append({"game_id": identity, "revision": "seed", "reason": "simulation",
                         "retrieved_at": now.isoformat()})
        for code, opponent in TEAM_PAIRS:
            home = (code == "ATL") == (offset % 2 == 0)
            for index in range(7):
                made = 5 + offset % 5
                rebounds = 3 + (offset // 2) % 4
                variation = {"fgm": made, "fga": made + 5, "pts": 2 * made + 1,
                             "reb": rebounds, "dreb": rebounds - 1, "ast": 2 + (offset // 3) % 4}
                players.append(_player(code, index) | _stats(index, home, offset) | variation | {
                    "game_id": identity, "game_date": day.date().isoformat(), "season": "2026-27",
                    "opponent_id": TEAM_IDS[opponent], "team": code, "opponent": opponent,
                    "home": home, "played": True, "started": index < 5, "revision": "seed",
                    "source": SOURCE, "retrieved_at": now.isoformat(),
                })
    return {"players": pd.DataFrame(players), "box_versions": pd.DataFrame(versions)}


class _SyntheticNBA:
    def __init__(self, now):
        self.now = now
        self.games = [_game(GAME_ID, TIPOFF), _game(MISSED_GAME, TIPOFF + timedelta(days=1))]
        self.corrected = False
        self.box_requests = []

    def _source(self):
        return {"source": SOURCE, "retrieved_at": self.now().isoformat()}

    def schedule(self, _season):
        return [game | self._source() for game in self.games]

    def rosters(self, _season):
        return [_player(code, index) | self._source() for code, _ in TEAM_PAIRS for index in range(7)]

    def lineups(self, _games, _rosters):
        return []

    def box_score(self, game):
        self.box_requests.append((game["game_id"], self.now().isoformat()))
        players, teams = [], []
        for code, opponent in TEAM_PAIRS:
            home = code == "ATL"
            context = self._source() | {
                "game_id": game["game_id"], "team_id": TEAM_IDS[code], "opponent_id": TEAM_IDS[opponent],
                "team": code, "opponent": opponent, "home": home,
            }
            rotation = []
            for index in range(7):
                played = index < 6
                row = _player(code, index) | context | {"played": played, "started": index < 5}
                if played:
                    corrected = self.corrected and home and index == 0
                    row |= _stats(index, home, 1, corrected=corrected, minutes=45 if index == 5 else 44)
                    if index % 2 == 0:
                        row["ast"] = 3
                rotation.append(row)
            totals = {name: sum(row.get(name, 0) for row in rotation) for name in STATS}
            teams.append(context | totals | {"minutes": 53})
            players.extend(rotation)
        return players, teams


class _SyntheticInjuries:
    failures = ()

    def __init__(self, now):
        self.now = now
        self.successful_reports = ()

    def reports(self, games, _rosters, **_):
        observed = self.now()
        report_id = (observed - timedelta(minutes=1)).isoformat()
        self.successful_reports = ()
        records = []
        for game in games:
            if game["status"] != "scheduled" or not observed < pd.Timestamp(game["tipoff_at"]) <= observed + timedelta(hours=3):
                continue
            for code, _ in TEAM_PAIRS:
                for index in range(7):
                    uncertain = code == "ATL" and index == 5 and observed >= TIPOFF - timedelta(minutes=60)
                    records.append(_player(code, index) | {
                        "game_id": game["game_id"], "tipoff_at": game["tipoff_at"], "event_time": game["tipoff_at"],
                        "report_id": report_id, "published_at": report_id, "retrieved_at": observed.isoformat(),
                        "source": SOURCE, "submission_status": "submitted", "status": "Questionable" if uncertain else "Available",
                        "availability": "uncertain" if uncertain else "confirmed_available",
                    })
        if records:
            self.successful_reports = (report_id,)
        return records


class _SyntheticMarkets:
    def __init__(self, root, now):
        self.now = now
        self.store = MarketStore(root, now=now, environment="simulation")
        self.requests = []

    def refresh(self, games, _roster, *, cutoff=None):
        quotes = []
        observed = cutoff if cutoff is not None else self.now()
        for game in games:
            self.requests.append((game["game_id"], observed.isoformat()))
            quotes.append({
                "source_kind": "simulation", "provider": "simulation", "sportsbook": "synthetic feed",
                "game_id": game["game_id"], "player_id": _player("ATL", 0)["player_id"],
                "team_id": game["home_team_id"], "opponent_id": game["away_team_id"],
                "legs": [{"stat": "pts", "operator": ">", "threshold": 12.5},
                         {"stat": "reb", "operator": ">", "threshold": 3.5}],
                "decimal_odds": 3, "published_at": observed, "retrieved_at": observed,
                "tipoff_at": game["tipoff_at"], "status": "active", "verified_actual": False,
            })
        self.store.save_many(quotes)
        return {"status": "simulated", "quotes": len(quotes)}


class _TrainingProcess:
    returncode = None

    def poll(self):
        return self.returncode


def _run(root):
    from src.phase4.analysis import PropEngine

    repository = Path(__file__).resolve().parents[2]
    config_file = repository / "phase1.toml"
    service_config = replace(ServiceSettings.load(config_file, root=root).with_mode("detailed"), environment="simulation",
                             model_directory=repository / "models")
    service_config = replace(service_config, phase1=replace(service_config.phase1, correction_hours=1))
    settings = PropSettings(
        simulations=5_000, thresholds={"pts": (14.5,), "reb": (4.5,), "ast": (3.5,), "minutes": (34.5,)},
        selection=SelectionPolicy(max_candidates=8, max_combinations=4, max_shadow_per_player=2,
                                  min_history=5, min_effective_n=1, max_interval_width=1),
    )
    learning = LearningSettings(minimum_new_games=1, minimum_new_appearances=10,
                                nightly_targets=("regression:minutes",), nightly_algorithms=("ridge",),
                                promotion={"require_shadow": True, "min_rows": 42, "min_dates": 3,
                                           "bootstrap_samples": 99})
    clock = _Clock()
    nba = _SyntheticNBA(clock)
    market = _SyntheticMarkets(root, clock)
    pipeline = Pipeline(service_config.phase1, nba, _SyntheticInjuries(clock), now=clock, bootstrap=_history)
    ledger = Ledger(root, now=clock, environment="simulation")
    models = ModelStore(root, now=clock, environment="simulation")
    predictor = AdaptivePredictor(Predictor(service_config.model_directory, training_path=repository / PROCESSED),
                                  models, now=clock)
    props = PropEngine(root, settings, environment="simulation", now=clock, market_collector=market)
    # A fixture champion exercises the paper-selection branch without promoting any model.
    fixture_version = MODEL_VERSIONS[PHASE4_METHOD]
    write_json(props.registry.root / "deployment.json", {"active": fixture_version, "fixture": True})
    workers = {}
    training_runs = []

    def spawn(command, **_):
        worker = _TrainingProcess()
        workers[command[-1]] = worker
        return worker

    def fit(dataset, target, **options):
        return fit_candidate(dataset, target, **(options | {"columns": ("home",)}))

    def tick(minutes, *, network=True):
        clock.at(minutes)
        result = service.tick(network=network)
        for slot, worker in workers.items():
            if worker.returncode is None:
                report = run_training(service_config, learning, slot, now=clock, fit=fit)
                training_runs.append({key: report.get(key) for key in ("slot", "status", "new_games", "new_appearances")})
                worker.returncode = 0
        return result

    supervisor = LearningSupervisor(service_config, learning, service_config=config_file, clock=clock, spawn=spawn)
    service = Service(service_config, pipeline, ledger, predictor, learning=supervisor, props=props,
                      report_writer=write_report)
    tick(-600)
    pregame = [{"minutes_before_tipoff": minutes, "saved": tick(-minutes)["saved"]} for minutes in PREGAME_MINUTES]
    initial_records = props.paper.records(GAME_ID)
    initial_market_count = len(market.requests)
    props = PropEngine(root, settings, environment="simulation", now=clock, market_collector=market)
    service = Service(service_config, pipeline, ledger, predictor, learning=supervisor, props=props,
                      report_writer=write_report)
    tick(-5, network=False)
    tick(0)
    nba.games[0] |= {"status": "final", "actual_tipoff_at": TIPOFF.isoformat(),
                     "game_minutes": 53, "overtime_periods": 1}
    first = tick(150)
    first_revision = props.paper.latest_evaluated_revisions().get(GAME_ID)
    tick(510)
    nba.corrected = True
    correction = tick(810)
    latest_revision = props.paper.latest_evaluated_revisions().get(GAME_ID)
    tick(1440)
    final_records = props.paper.records(GAME_ID)
    history = props.paper.records(GAME_ID, history=True)
    previous = {record["id"]: record["probability"] for record in initial_records}
    final = {record["id"]: record["probability"] for record in final_records}
    availability = {}
    for stage in props.analyses.listing(game_id=GAME_ID):
        snapshot = props.analyses.get(stage["snapshot_id"])
        player = next((row for row in snapshot["players"] if row["player_id"] == _player("ATL", 5)["player_id"]), None)
        availability[stage["stage"]] = player["availability"] if player else None
    genuine = PaperLedger(root).records()
    return {
        "environment": "simulation", "network_use": "synthetic providers only", "game_id": GAME_ID,
        "fixture_joint_version": fixture_version, "availability_by_window": availability,
        "pregame_windows": pregame, "market_calls": len(market.requests), "pregame_market_calls": initial_market_count,
        "market_snapshots": len(market.store.quotes(latest_only=False)), "selections_frozen": len(previous),
        "selections_immutable": bool(previous) and previous == final,
        "captured_before_tipoff": bool(previous) and all(
            pd.Timestamp(row["cutoff_at"]) <= pd.Timestamp(row["created_at"]) < TIPOFF for row in initial_records),
        "only_simulated_results": not genuine and all(not row["genuine_prospective"] for row in final_records),
        "first_box_revision": first_revision, "corrected_box_revision": latest_revision,
        "outcome_versions": len(history), "phase2_evaluations": first["evaluated"] + correction["evaluated"],
        "missed_game": (props.paper.games(MISSED_GAME) or [{}])[0].get("lifecycle"),
        "training_runs": training_runs, "paper": props.paper.summary(), "shadow": props.paper.summary(mode="shadow"),
    }


def simulate_phase4(root=None):
    """Replay a slate in a fresh simulation directory using no external data providers."""
    if root is None:
        with TemporaryDirectory(prefix="nba-phase4-simulation-") as temporary:
            return _run(Path(temporary))
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="phase4-simulation-", dir=root))
    return _run(directory) | {"simulation_directory": str(directory)}
