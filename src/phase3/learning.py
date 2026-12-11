"""Train and review candidates from verified snapshots without network access."""
from datetime import date, timedelta
from functools import lru_cache
from hashlib import sha256
import logging
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.phase1.pipeline import regular_history
from src.phase1.storage import ParquetStore, atomic_bytes, job_lock, latest, timestamp, utc_now
from src.phase2.evaluation import training_rows
from src.phase2.ledger import Ledger
from src.phase2.targets import SPECIALIZED_CLASSIFICATION_THRESHOLDS
from src.phase3.dataset import FEATURE_SCHEMA, build_dataset, nonregular_game_ids, select_features
from src.phase3.deployment import DriftPolicy, ModelStore, PromotionPolicy
from src.phase3.evidence import BINARY_BASELINE, RECENT_BASELINE, parse_slot, production_series, prospective_examples, shadow_pairs
from src.phase3.jobs import TrainingJournal, phase3_root, read_json, write_json
from src.upcoming import load_options

LOG = logging.getLogger(__name__)


def readiness(view, journal, settings, as_of):
    """Count complete final revisions newer than the last actual training watermark."""
    as_of = timestamp(as_of)
    versions = view.read("box_versions")
    games = regular_history(latest(view.read("games"), ["game_id"]))
    previous = journal.last_trained()
    if versions.empty or games.empty:
        return dict(ready=False, reason="No verified final box scores", games=0, new_games=0, new_appearances=0,
                    latest_observed=None, data_signature=None)
    observed = pd.to_datetime(versions.retrieved_at, utc=True, format="mixed", errors="coerce")
    final_ids = games.loc[games.status.eq("final"), "game_id"]
    selected = latest(versions.assign(observed=observed).loc[observed.le(as_of) & versions.game_id.isin(final_ids)],
                      ["game_id"])
    watermark = previous.get("latest_observed")
    changed = (selected.loc[selected.observed.gt(timestamp(watermark))] if watermark else selected)
    changed_ids = changed[["game_id", "revision"]]
    players = view.read("players")
    played = (players.loc[players.played.eq(True), ["game_id", "revision"]].merge(
        changed_ids, on=["game_id", "revision"], how="inner", validate="many_to_one") if not players.empty else players)
    available = int(len(played))
    new_games = int(played.game_id.nunique()) if not played.empty else 0
    complete = new_games >= settings.minimum_new_games and available >= settings.minimum_new_appearances
    digest = sha256(str(sorted(zip(selected.game_id, selected.revision))).encode()).hexdigest()
    latest_observed = selected.observed.max()
    return dict(ready=complete, reason=None if complete else "Insufficient new verified games or played appearances",
                games=len(selected), new_games=new_games, new_appearances=available,
                latest_observed=latest_observed.isoformat() if pd.notna(latest_observed) else None,
                data_signature=digest, previous_trained_slot=previous.get("slot"))


@lru_cache(maxsize=4)
def _reference_bundles(path):
    available, _ = load_options(path, names=("selected",))
    return available.get("selected", {})


def _comparator(store, key, task, target, threshold, directory):
    from src.phase3.training import predict_bundle

    active = store.champions().get(key)
    if active:
        bundle = store.load(active)
        return lambda frame: predict_bundle(bundle, frame), active
    if task == "regression":
        def recent(frame):
            weighted = frame.get(f"ewm_{target}_10", pd.Series(np.nan, index=frame.index))
            average = frame.get(f"mean_{target}_10", weighted)
            return average.to_numpy(dtype=float)
        return recent, RECENT_BASELINE
    if target in {"double_double", "triple_double"} and threshold == 1:
        return lambda frame: frame[f"ewm_{target}_10"].to_numpy(dtype=float), BINARY_BASELINE
    if SPECIALIZED_CLASSIFICATION_THRESHOLDS.get(target) == threshold:
        return lambda frame: frame[f"hit_{target}_10"].to_numpy(dtype=float), BINARY_BASELINE
    academic = _reference_bundles(Path(directory)).get(target)
    original_thresholds = {"pts": 20, "reb": 5, "ast": 3}
    if academic is None or original_thresholds.get(target) != threshold:
        return None, None

    def compare(frame):
        valid = pd.to_datetime(frame.game_date).dt.tz_localize(None).gt(pd.Timestamp(academic["selected_through"]))
        result = np.full(len(frame), np.nan)
        columns = academic["columns"]
        if valid.any() and set(columns) <= set(frame):
            result[valid.to_numpy()] = academic["model"].predict_proba(frame.loc[valid, columns])[:, 1]
        return result

    return compare, academic["version"]


def _pair_path(store, version):
    return store.root / "comparisons" / f"{version}.parquet"


def _save_pairs(path, frame):
    from io import BytesIO

    if path.exists():
        return
    output = BytesIO()
    frame.to_parquet(output, index=False)
    atomic_bytes(path, output.getvalue())


def _promotion_policy(settings, seconds):
    return PromotionPolicy(**({"supported_schemas": (FEATURE_SCHEMA,), "max_fit_seconds": seconds} | settings.promotion))


def _compare(store, manifest, paired, examples, policy, compared):
    evidence = shadow_pairs(examples, manifest, compared) if compared else pd.DataFrame()
    decision = store.evaluate_candidate(manifest["version"], paired, policy, evidence, champion_version=compared)
    promotion = store.promote(manifest["version"], decision) if decision["qualified"] else None
    return {"version": manifest["version"], "target_key": manifest["target_key"], "algorithm": manifest["algorithm"],
            "decision": decision, "promotion": promotion}


def _review_existing(store, examples, policy):
    decisions = {}
    for row in store.decisions():
        decisions.setdefault(row["version"], row)
    active = store.champions()
    result, reviewed = [], set()
    for row in sorted(decisions.values(), key=lambda row: (row["recorded_at"], row["version"])):
        key, version = row["target_key"], row["version"]
        if (not row["historical_qualified"] or version == active.get(key)
                or row["active_version"] != active.get(key) or key in reviewed):
            continue
        path = _pair_path(store, version)
        if not path.is_file():
            continue
        manifest = store.manifest(version)
        shadow = shadow_pairs(examples, manifest, row["champion_version"])
        if len(shadow) <= row["shadow"].get("n", 0) and (not row["qualified"] or row["shadow_required"]):
            continue
        result.append(_compare(store, manifest, pd.read_parquet(path), examples, policy, row["champion_version"]))
        reviewed.add(key)
    return result


def monitor(store, examples, settings, as_of):
    """Compare disjoint seven-day windows on the same production version."""
    values = settings.drift
    policy = DriftPolicy(min_rows=values.get("minimum_rows", 200), min_dates=values.get("minimum_dates", 7),
                         brier_increase=values.get("brier_increase", .02), mae_increase=values.get("mae_increase", .75),
                         bad_windows=values.get("consecutive_windows", 2))
    boundary = timestamp(as_of).tz_convert("America/Chicago").date()
    result = []
    for key, version in store.champions().items():
        manifest = store.manifest(version)
        frame = production_series(examples, manifest)
        if frame.empty:
            result.append({"target_key": key, "version": version, "status": "insufficient prospective observations"})
            continue
        dates = pd.to_datetime(frame.date).dt.date
        recent = frame.loc[dates.ge(boundary - timedelta(days=7)) & dates.lt(boundary)]
        reference = frame.loc[dates.ge(boundary - timedelta(days=28)) & dates.lt(boundary - timedelta(days=7))]
        features = tuple(name for name in manifest["feature_columns"] if name in frame and frame[name].notna().any())
        result.append(store.monitor_drift(key, reference, recent, policy=policy, features=features))
    return result


def _dataset_manifest(root, dataset, view, journal_slot):
    location = root / "datasets" / f"{dataset.version}.json"
    if not location.exists():
        contributing = [path.name for path in view.commits if any(
            (path / (name + ".parquet")).exists() for name in ("players", "box_versions", "games", "injuries", "rosters", "lineups"))]
        write_json(location, {"version": dataset.version, "dataset_cutoff": dataset.cutoff,
                              "feature_schema": FEATURE_SCHEMA, "feature_columns": list(dataset.features),
                              "rows": len(dataset.frame), "historical_games": dataset.historical_games,
                              "prospective_games": dataset.prospective_games, "source_commits": contributing,
                              "training_slot": journal_slot})
    return str(location)


def recurring_experiments(root, *, minimum_games=10):
    """Turn well-supported prospective error cohorts into bounded validation experiments."""
    fields = {"availability": "injury", "teammate_availability": "teammate", "teammate_unavailable": "teammate",
              "recent_roster_change": "workload", "recent_trade": "workload", "rest": "workload", "rest_days": "workload",
              "workload": "workload", "back_to_back": "workload", "starting_role": "advanced",
              "recent_start_rate": "advanced", "lineup_status": "lineup", "minutes": "projected_minutes",
              "recent_minutes": "projected_minutes"}
    report = read_json(Path(root) / "daily_report.json")
    plans = {}
    if report.get("environment") not in {"production", "simulation"}:
        return plans
    for error in report.get("errors", ()):
        group = fields.get(error.get("dimension"))
        if not group or not error.get("direction") or error.get("games", 0) < minimum_games:
            continue
        target = error.get("target")
        threshold = error.get("threshold")
        if target and isinstance(threshold, (int, float)):
            key = f"classification:{target}:{threshold:g}"
            plans.setdefault(key, {"features": group, "finding": error})
    return plans


def _target_slate(cadence, settings, explicit):
    if explicit:
        return explicit
    night = [(key, algorithm) for key in settings.nightly_targets for algorithm in
             ([settings.nightly_overrides[key]] if key in settings.nightly_overrides else settings.nightly_algorithms)]
    if cadence == "nightly":
        return night
    weekly = [(key, algorithm) for algorithm in settings.weekly_algorithms
              for key in dict.fromkeys([*settings.nightly_targets, *settings.weekly_targets])]
    return list(dict.fromkeys([*night, *weekly]))


def run_training(service_settings, settings, slot, *, now=utc_now, force=False, requests=None,
                 fit=None, factory=build_dataset, wall=monotonic):
    """Fit candidate parameters, validate evidence, and persist the actual outcome of the run."""
    from src.phase3.training import TrainingConfig, benchmark, fit_candidate, model_registry

    fit = fit_candidate if fit is None else fit
    root = service_settings.phase1.root
    store = ModelStore(root, now=now, environment=service_settings.environment)
    journal = TrainingJournal(phase3_root(root, service_settings.environment), now=now)
    cadence = slot.split("-")[-1]
    if cadence not in {"nightly", "weekly", "monthly"}:
        raise ValueError(f"Unsupported training cadence {cadence!r}")
    seconds = settings.seconds(cadence)
    deadline = wall() + seconds
    with job_lock(journal.lock_root):
        old = journal.get(slot)
        if old.get("status") in {"completed", "skipped"}:
            return old
        if old.get("status") == "running":
            journal.record(slot, "interrupted", reason="previous worker did not finish")
        start = timestamp(now())
        journal.record(slot, "running", started_at=start.isoformat(), reason=None, pid=os.getpid())
        try:
            view = ParquetStore(root).view()
            ledger = Ledger(root, now=now, environment=service_settings.environment)
            proof = readiness(view, journal, settings, start)
            policy = _promotion_policy(settings, seconds)
            excluded = nonregular_game_ids(view)
            examples = list(prospective_examples(ledger, exclude_games=excluded))
            reviews = _review_existing(store, examples, policy)
            drift = monitor(store, examples, settings, start)
            if (not proof["ready"] and not force and cadence == "nightly") or not proof["games"]:
                return journal.record(slot, "skipped", **proof, reviews=reviews, drift=drift,
                                      training_elapsed=seconds - max(0, deadline - wall()))
            was_trained = journal.last_trained()
            if (not force and cadence == "nightly" and proof.get("data_signature") == was_trained.get("data_signature")):
                return journal.record(slot, "skipped", **(proof | {"reason": "Dataset already used"}),
                                      reviews=reviews, drift=drift)
            config_context = {}
            if service_settings.environment == "production":
                # The original 2025–26 test season remains a benchmark only.
                selection = max(date(2026, 10, 20), start.date() - timedelta(days=settings.recent_selection_days))
                config_context = {"selection_from": selection.isoformat(), "calibration_dates": settings.calibration_dates}
            with threadpool_limits(limits=settings.threads):
                options = {"feature_cache": store.root / "dataset-cache"} if factory is build_dataset else {}
                captures = [row for row in training_rows(ledger, start) if row["game_id"] not in excluded]
                dataset = factory(view, start, prospective=captures, **options)
                dataset_path = _dataset_manifest(store.root, dataset, view, slot)
                candidates, rejected = [], []
                team_candidate = None
                if requests is None and factory is build_dataset and deadline - wall() >= 5:
                    from src.phase42.config import IntelligenceSettings
                    from src.phase42.models import train_team_candidate

                    try:
                        if IntelligenceSettings.load(service_settings.intelligence_config).enabled:
                            team_candidate = train_team_candidate(view, start, store.root / "team-candidates")
                    except (ValueError, OSError) as error:
                        team_candidate = {"status": "unavailable", "reason": str(error)}
                tasks = _target_slate(cadence, settings, requests)
                hypotheses = recurring_experiments(root) if cadence != "nightly" and requests is None else {}
                families = {row["algorithm"]: row for row in model_registry()}
                reserve = seconds * .33 if cadence != "nightly" and requests is None else 0
                planned = [(key, "hist_gradient", plan) for key, plan in hypotheses.items()]
                planned.extend((key, algorithm, None) for key, algorithm in tasks)
                for key, algorithm, hypothesis in planned:
                    remaining = deadline - reserve - wall()
                    if remaining < 1:
                        rejected.append({"target_key": key, "algorithm": algorithm, "reason": "training time budget"})
                        break
                    task, target, threshold = parse_slot(key)
                    try:
                        if algorithm not in families or task not in families[algorithm]["tasks"]:
                            raise ValueError("Algorithm is incompatible with this task")
                        if not families[algorithm]["available"]:
                            raise ValueError(families[algorithm]["reason"])
                        comparator, compared = _comparator(store, key, task, target, threshold,
                                                           service_settings.model_directory)
                        profiles = {"nightly": 1, "weekly": 2, "monthly": 3}
                        config = TrainingConfig(threads=settings.threads, search_trials=profiles[cadence],
                                                train_fraction=.65, calibration_fraction=.15, validation_fraction=.10,
                                                max_seconds=max(1, int(remaining)), **config_context)
                        columns = select_features(hypothesis["features"], target=target) if hypothesis else None
                        fit_options = {"columns": columns} if columns is not None else {}
                        result = fit(dataset, target, task=task, algorithm=algorithm, threshold=threshold,
                                     comparator=comparator, config=config, **fit_options)
                        manifest = result.manifest | {"target_key": key, "trained_at": timestamp(now()).isoformat(),
                                                      "recurring_error_hypothesis": hypothesis}
                        registered = store.register(result.bundle, manifest, result.sample)
                        if registered.get("dataset_version") != manifest.get("dataset_version"):
                            raise ValueError("Identical model parameters were already registered on another dataset version")
                        _save_pairs(_pair_path(store, registered["version"]), result.validation)
                        candidates.append(_compare(store, registered, result.validation, examples, policy, compared))
                        journal.record(slot, "running", dataset_version=dataset.version, dataset_manifest=dataset_path,
                                       candidates=candidates, rejected=rejected)
                    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as error:
                        LOG.warning("Candidate %s %s failed: %s", key, algorithm, error)
                        rejected.append({"target_key": key, "algorithm": algorithm, "reason": str(error)})
                research = None
                if reserve and deadline - wall() >= 5:
                    research_config = TrainingConfig(threads=settings.threads, max_train_rows=12000,
                                                     max_seconds=max(1, deadline - wall()), **config_context)
                    research = store.root / "benchmarks" / f"{slot}.json"
                    write_json(research, benchmark(dataset, config=research_config,
                                                    models=service_settings.model_directory,
                                                    extensive=cadence == "monthly"))
            status = "completed" if candidates else "failed"
            return journal.record(slot, status, **(proof | {"reason": None if candidates else "No candidate fit and validated"}),
                                  dataset_version=dataset.version, dataset_manifest=dataset_path, candidates=candidates,
                                  team_candidate=team_candidate,
                                  rejected=rejected, reviews=reviews, drift=drift,
                                  hypotheses=list(hypotheses.values()), benchmark=str(research) if research else None,
                                  training_elapsed=seconds - max(0, deadline - wall()))
        except Exception as error:
            journal.record(slot, "failed", reason=str(error), training_elapsed=seconds - max(0, deadline - wall()))
            raise
