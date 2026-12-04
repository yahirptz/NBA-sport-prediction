"""Verify immutable prospective inputs, labels, revisions and scorecards."""
from datetime import datetime, timedelta, timezone
import sqlite3

import pandas as pd
import pytest

from src.phase2.evaluation import build_report, calibration, scores, training_rows, write_report
from src.phase2.ledger import Ledger
from src.phase2.targets import target_registry, target_value

HOME, AWAY = 1610612737, 1610612738
T0 = datetime(2026, 12, 4, 1, tzinfo=timezone.utc)


class Clock:
    def __init__(self):
        self.value = T0 - timedelta(hours=3)

    def __call__(self):
        return self.value


@pytest.fixture
def fixture(tmp_path):
    clock = Clock()
    game = dict(game_id="0022600642", season="2026-27", tipoff_at=T0.isoformat(), game_date="2026-12-03",
                status="scheduled", home_team_id=HOME, away_team_id=AWAY, home_team="ATL", away_team="BOS")
    ledger = Ledger(tmp_path, now=clock, environment="simulation")
    return clock, game, ledger


def player(pid=101, *, home=True, availability="missing", eligibility="eligible", buckets=20):
    feature = {"mean_pts_10": 15.5, "games_prior": 45, "nullable_value": None}
    targets = [
        dict(target="pts", threshold=buckets, model_name="boosting", model_version="stable",
             feature_schema="academic-1", feature_columns=list(feature), features=feature, probability=.82,
             predicted_class=1, classification_cutoff=.5,
             baselines={"historical_average": {"prediction": 0, "probability": None},
                        "historical_hit_rate": {"prediction": 1, "probability": .65}})
    ] if eligibility == "eligible" else []
    return dict(player_id=pid, player_name=f"Sample {pid}", team_id=HOME if home else AWAY,
                opponent_id=AWAY if home else HOME, home=home, availability=availability,
                eligibility=eligibility, predictions=targets)


def test_ledger_reuses_inputs_and_freezes_official_snapshot(fixture):
    clock, game, ledger = fixture
    players = [player(), player(102, home=False, availability="confirmed_unavailable", eligibility="excluded")]
    initial = ledger.save_snapshot(game, "initial", players)
    assert ledger.save_snapshot(game, "initial", players) == initial
    clock.value += timedelta(hours=1)
    update = ledger.save_snapshot(game, "updated", players, window="two_hours")
    assert update != initial
    assert len({snap["payload_id"] for snap in ledger.snapshots()}) == 1
    clock.value = T0 - timedelta(minutes=5)
    final = ledger.save_snapshot(game, "final", players, final_deadline=T0 - timedelta(minutes=4))
    assert ledger.games()[0]["official_snapshot_id"] == final
    assert ledger.games()[0]["lifecycle"] == "final_ready"
    assert ledger.coverage(official_only=True)[0]["unavailable"] == 1
    assert ledger.coverage(official_only=True)[0]["predicted"] == 1
    with pytest.raises(ValueError, match="official final"):
        ledger.save_snapshot(game, "updated", [player(103)])
    clock.value = T0
    recovered = Ledger(ledger.root, now=clock, environment="simulation")
    assert recovered.sync_game(game)["lifecycle"] == "locked"
    assert recovered.predictions(official_only=True)[0]["created_at"] == (T0 - timedelta(minutes=5)).isoformat()
    assert recovered.games()[0]["official_snapshot_id"] == final
    assert recovered.games()[0]["locked_at"] == T0.isoformat()
    assert recovered.predictions(official_only=True)[0]["features"]["nullable_value"] is None
    assert Ledger(ledger.root, now=clock).games() == []


def test_pregame_deadline_and_game_status_cannot_be_backdated(fixture):
    clock, game, ledger = fixture
    clock.value = T0 - timedelta(minutes=4)
    with pytest.raises(ValueError, match="deadline"):
        ledger.save_snapshot(game, "final", [player()], final_deadline=clock.value)
    assert ledger.snapshots() == []
    ledger.mark_missed(game, "machine unavailable at deadline")
    with pytest.raises(ValueError, match="closed"):
        ledger.save_snapshot(game, "final", [player()])
    clock.value = T0 + timedelta(hours=3)
    with pytest.raises(ValueError, match="deadline"):
        ledger.save_snapshot(game, "initial", [player()], freshness={"data_cutoff_at": (T0 - timedelta(minutes=5)).isoformat()})
    assert ledger.sync_game(game)["lifecycle"] == "missed"
    assert "machine unavailable" in ledger.games()[0]["reason"]


def test_a_confirmed_new_tipoff_can_reopen_a_missed_unplayed_game(fixture):
    clock, game, ledger = fixture
    clock.value = T0 - timedelta(minutes=2)
    ledger.mark_missed(game)
    postponed = ledger.sync_game(game | {"status": "postponed"})
    assert postponed["lifecycle"] == "postponed"
    delayed = game | {"tipoff_at": (T0 + timedelta(hours=2)).isoformat()}
    assert ledger.sync_game(delayed)["lifecycle"] == "upcoming"
    clock.value = T0 + timedelta(hours=1, minutes=55)
    assert ledger.save_snapshot(delayed, "final", [player()]) > 0


def test_lock_is_transactional_when_clock_crosses_deadline(fixture):
    clock, game, ledger = fixture
    deadline = T0 - timedelta(minutes=4)
    clock_hits = iter((deadline - timedelta(seconds=1), deadline + timedelta(seconds=1)))
    ledger.now = lambda: next(clock_hits)
    with pytest.raises(ValueError, match="deadline"):
        ledger.save_snapshot(game, "final", [player()], final_deadline=deadline)
    assert ledger.predictions() == []
    assert ledger.snapshots() == []
    with sqlite3.connect(ledger.path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM payloads").fetchone()[0] == 0


def test_calibrated_evaluation_baselines_voids_and_corrections(fixture):
    clock, game, ledger = fixture
    players = [player(), player(102), player(103, home=False), player(104, home=False)]
    clock.value = T0 - timedelta(minutes=5)
    ledger.save_snapshot(game, "final", players)
    clock.value = T0 + timedelta(hours=3)
    end = game | {"status": "final", "actual_tipoff_at": T0.isoformat()}
    box = [dict(player_id=101, team_id=HOME, played=True, pts=24, reb=4, ast=5, stl=0, blk=0),
           dict(player_id=102, team_id=HOME, played=False, pts=None, participation_reason="Late scratch"),
           dict(player_id=103, team_id=AWAY, played=True, pts=19, reb=2, ast=3)]
    assert ledger.evaluate_game(end, box, "revision-1") == 12
    assert ledger.evaluate_game(end, box, "revision-1") == 0
    records = [row for row in ledger.evaluations(official_only=True) if row["kind"] == "model"]
    hit, void, miss, unknown = sorted(records, key=lambda row: row["player_id"])
    assert hit["outcome"] == 1 and hit["correct"] == 1
    assert hit["brier"] == pytest.approx(.0324)
    assert void["evaluation_status"] == "void_nonparticipation" and void["outcome"] is None
    assert miss["outcome"] == 0 and miss["brier"] == pytest.approx(.6724)
    assert unknown["evaluation_status"] == "unresolved"
    report = write_report(ledger)
    path = report["training_dataset"]["dataset"]
    assert report["daily"]["new_training_examples"] == 2
    assert report["training_readiness"]["labeled_examples"] == 2
    assert pd.read_parquet(path).outcome.tolist() == [1, 0]
    groups = [row for row in report["metrics"] if row["period"] == "all"]
    average = next(row for row in groups if row["model_name"] == "historical_average")
    assert average["accuracy"] == .5 and average["brier"] is None and average["roc_auc"] is None
    model = next(row for row in groups if row["kind"] == "model")
    assert model["roc_auc"] == .5 and model["brier"] == pytest.approx(.3524)
    assert report["calibration"][0]["n"] == 2

    previous_time = clock()
    clock.value += timedelta(hours=12)
    amended = [box[0] | {"pts": 17}, *box[1:]]
    assert ledger.evaluate_game(end, amended, "revision-2") == 12
    assert len(ledger.evaluations(history=True)) == 24
    latest = ledger.evaluations(official_only=True)
    assert {row["box_revision"] for row in latest} == {"revision-2"}
    assert training_rows(ledger, previous_time)[0]["outcome"] == 1
    assert training_rows(ledger)[0]["outcome"] == 0
    revised = write_report(ledger)
    assert revised["training_dataset"]["dataset"] != path
    assert pd.read_parquet(path).outcome.tolist() == [1, 0]


def test_cancelled_and_nonfinal_games_have_no_result(fixture):
    _, game, ledger = fixture
    ledger.save_snapshot(game, "initial", [player()])
    ledger.sync_game(game | {"status": "canceled"})
    assert ledger.games()[0]["lifecycle"] == "canceled"
    assert {forecast["evaluation_status"] for forecast in ledger.predictions()} == {"canceled"}
    with pytest.raises(ValueError, match="verified final"):
        ledger.evaluate_game(game, [{"player_id": 101, "played": True}], "incorrect")


def test_new_thresholds_only_activate_matching_frozen_model():
    defaults = {item.statistic: item for item in target_registry()}
    assert defaults["pts"].trained_model_available
    registry = {item.statistic: item for item in target_registry({"pts": 25, "reb": {"threshold": 5, "operator": ">"}})}
    assert not registry["pts"].trained_model_available and not registry["reb"].trained_model_available
    assert registry["pts"].evaluate({"pts": 25}) == (25, 1)
    assert target_value("pts_reb_ast", {"pts": 20, "reb": 7, "ast": 5}) == 32
    assert target_value("pts_reb_ast", {"pts": 20, "reb": 7}) is None
    assert target_value("double_double", {"pts": 20, "reb": 10}) == 1
    assert target_value("triple_double", {"pts": 20, "reb": 10}) is None


def test_one_class_calibration_and_missing_metrics():
    rows = [dict(probability=.7, predicted_class=1, outcome=1), dict(probability=1., predicted_class=1, outcome=1)]
    assert scores(rows)["roc_auc"] is None
    assert scores(rows)["accuracy"] == 1
    assert calibration(rows)["expected_calibration_error"] == pytest.approx(.15)
    assert calibration([])["expected_calibration_error"] is None
    assert build_report


def test_future_candidate_metadata_and_explicit_decision_leave_inference_store_alone(tmp_path):
    from datetime import datetime, timezone
    from src.phase2.registry import ModelRegistry

    now = datetime(2026, 12, 3, tzinfo=timezone.utc)
    fake = tmp_path / "fixture.joblib"
    fake.write_bytes(b"Candidate metadata fixture")
    registry = ModelRegistry(tmp_path, now=lambda: now)
    candidate = registry.register_candidate(
        fake, dataset_version="dataset-v1", training_cutoff="2026-10-01T00:00Z",
        feature_schema="candidate-1", feature_columns=["pts_recent"],
        training_run={"algorithm": "fixture", "configuration": {"random_seed": 1}},
    )
    comparison = registry.record_comparison(
        champion_version="academic", challenger_version=candidate["model_version"],
        validation_start="2026-10-02T00:00Z", validation_end="2026-11-02T00:00Z",
        metrics={"n": 100, "brier": .2},
    )
    decision = registry.review(comparison, decision="hold", reviewer="fixture")
    assert decision["decision"] == "hold"
    assert len(list((registry.root / "candidates").glob("*/model.joblib"))) == 1
    assert not (tmp_path / "models").exists()


def test_joint_outcomes_use_the_same_played_record(tmp_path):
    import pandas as pd
    from src.phase1.storage import ParquetStore
    from src.phase2.targets import Target, historical_joint_outcomes

    store = ParquetStore(tmp_path)
    store.append({"players": pd.DataFrame([
        {"game_id": "a", "game_date": "2026-12-01", "player_id": 7, "played": True, "pts": 22, "reb": 5},
        {"game_id": "b", "game_date": "2026-12-02", "player_id": 7, "played": True, "pts": 19, "reb": 8},
        {"game_id": "c", "game_date": "2026-12-03", "player_id": 7, "played": False},
    ])})
    result = historical_joint_outcomes(store.view(), 7, [Target("pts", 20), Target("reb", 5)])
    assert result["sample_size"] == 2
    assert result["joint_hits"] == 1
    assert result["joint_hit_rate"] == .5
