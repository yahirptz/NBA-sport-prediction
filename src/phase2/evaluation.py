"""Prospective scorecards, calibration, and daily training-readiness reports."""
from collections import Counter, defaultdict
from datetime import timedelta
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.phase1.storage import atomic_bytes, timestamp
from src.phase2.ledger import _json
from src.phase2.targets import STATS, registry_rows, target_value

CENTRAL = "America/Chicago"
REPORT_FILE = "daily_report.json"


def scores(items):
    """Return undefined metrics as null, including AUC for a one-class sample."""
    if not items:
        return dict(n=0, probability_n=0, accuracy=None, precision=None, recall=None, f1=None,
                    roc_auc=None, brier=None, log_loss=None, prevalence=None, predicted_positive_rate=None,
                    tp=0, fp=0, tn=0, fn=0)
    actual = np.asarray([row["outcome"] for row in items], dtype=int)
    expected = np.asarray([row["predicted_class"] for row in items], dtype=int)
    tp = int(np.sum((actual == 1) & (expected == 1)))
    tn = int(np.sum((actual == 0) & (expected == 0)))
    fp = int(np.sum((actual == 0) & (expected == 1)))
    fn = int(np.sum((actual == 1) & (expected == 0)))
    probabilities = [(row["probability"], row["outcome"]) for row in items if row["probability"] is not None]
    auc = brier = loss = None
    if probabilities:
        p, y = np.asarray(probabilities, dtype=float).T
        brier = float(np.mean((p - y) ** 2))
        bounded = np.clip(p, 1e-15, 1 - 1e-15)
        loss = float(np.mean(-y * np.log(bounded) - (1 - y) * np.log1p(-bounded)))
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    return dict(n=len(items), probability_n=len(probabilities), accuracy=float(np.mean(actual == expected)),
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                roc_auc=auc, brier=brier, log_loss=loss, prevalence=float(actual.mean()),
                predicted_positive_rate=float(expected.mean()), tp=tp, fp=fp, tn=tn, fn=fn)


def calibration(items, bins=10):
    if bins < 1:
        raise ValueError("Calibration needs at least one bin")
    groups = defaultdict(list)
    for row in items:
        probability = row.get("probability")
        if probability is not None:
            groups[min(int(probability * bins), bins - 1)].append(row)
    points = []
    for index, entries in sorted(groups.items()):
        predicted = sum(row["probability"] for row in entries) / len(entries)
        observed = sum(row["outcome"] for row in entries) / len(entries)
        points.append(dict(bin_start=index / bins, bin_end=(index + 1) / bins, n=len(entries),
                           mean_probability=predicted, observed_frequency=observed))
    count = sum(row["n"] for row in points)
    return dict(bins=points, n=count, expected_calibration_error=(
        sum(row["n"] * abs(row["mean_probability"] - row["observed_frequency"]) for row in points) / count
        if count else None))


def _central_day(value):
    return timestamp(value).tz_convert(CENTRAL).date().isoformat()


def _game_day(row):
    return _central_day(row["scheduled_tipoff_at"]) if row.get("scheduled_tipoff_at") else row["game_date"]


def _periods(day, windows, season, custom):
    periods = [
        ("today", day.isoformat(), day.isoformat(), None),
        ("yesterday", (day - timedelta(days=1)).isoformat(), (day - timedelta(days=1)).isoformat(), None),
    ]
    periods.extend((f"{days}_days", (day - timedelta(days=days - 1)).isoformat(), day.isoformat(), None)
                   for days in windows)
    periods.extend([("current_season", None, day.isoformat(), season), ("all", None, None, None)])
    if custom is not None:
        start, end = custom
        if str(start) > str(end):
            raise ValueError("The custom evaluation range is reversed")
        periods.append(("custom", str(start), str(end), None))
    return periods


def _groups(rows):
    grouped = defaultdict(list)
    for row in rows:
        combined = (row["target"], row["threshold"], row["operator"], row["model_name"],
                    row["model_version"], row["kind"], row["stage"])
        grouped[combined].append(row)
    return grouped


def _market(key):
    target, threshold, comparison, model, version, kind, stage = key
    return dict(target=target, threshold=threshold, operator=comparison, model_name=model,
                model_version=version, kind=kind, stage=stage)


def _usable(rows):
    """Keep one actual per player, target, stage and model in aggregated metrics."""
    return list({
        (row["game_id"], row["player_id"], row["target"], row["threshold"], row["operator"],
         row["model_name"], row["model_version"], row["stage"], row["kind"]): row for row in rows
        if row["evaluation_status"] == "evaluated"
    }.values())


def _official_or_latest(rows):
    choices = {}
    for row in rows:
        if row["kind"] != "model":
            continue
        key = (row["game_id"], row["player_id"], row["target"], row["threshold"], row["operator"])
        ranking = (bool(row["official"]), row["snapshot_id"])
        if key not in choices or ranking > (bool(choices[key]["official"]), choices[key]["snapshot_id"]):
            choices[key] = row
    return list(choices.values())


def _bin(value, thresholds, names):
    if value is None:
        return "unknown"
    try:
        return names[sum(value >= boundary for boundary in thresholds)]
    except TypeError:
        return "unknown"


def _conditions(row):
    features = row.get("features") or {}
    context = row.get("context_features") or row.get("context") or {}
    rest = features.get("days_rest", context.get("player_rest_days"))
    minutes = features.get("mean_minutes_10", context.get("recent_average_minutes"))
    workload = context.get("player_minutes_last_7_days", context.get("prior_7_days_minutes"))
    recent_start = context.get("recent_start_fraction")
    teammates = context.get("confirmed_unavailable_teammate_ids")
    observed_games = row.get("historical_appearances", features.get("games_prior"))
    current_team_games = context.get("appearances_with_current_team", context.get("games_since_joining_team"))
    probability = row["probability"]
    return {
        "player": row.get("player_name") or str(row["player_id"]),
        "team": row.get("team") or str(row["team_id"]),
        "opponent": row.get("opponent") or str(row["opponent_id"]),
        "venue": "home" if row.get("home") is True else "away" if row.get("home") is False else "unknown",
        "rest_days": _bin(rest, [1, 3, 7], ["back-to-back", "1–2", "3–6", "7+"]),
        "back_to_back": "yes" if rest == 0 else "no" if rest is not None else "unknown",
        "workload_minutes_7_days": _bin(workload, [45, 100, 180], ["<45", "45–99", "100–179", "180+"]),
        "historical_minutes": _bin(minutes, [15, 28], ["<15", "15–27", "28+"]),
        "starter_history": _bin(recent_start, [.5], ["started less than half", "started at least half"]),
        "availability": row.get("availability", "missing"),
        "unavailable_teammates": _bin(len(teammates) if isinstance(teammates, list) else None, [1, 3],
                                      ["none confirmed", "1–2 confirmed", "3+ confirmed"]),
        "team_tenure": _bin(current_team_games, [5, 15], ["first 5 appearances", "5–14 appearances", "15+"]),
        "prior_player_games": _bin(observed_games, [5, 10], ["<5", "5–9", "10+"]),
        "probability": _bin(probability, [.2, .4, .6, .8], ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]),
        "missing_inputs": "yes" if row.get("missing_inputs") or row.get("missing_features") else "no",
        "source_freshness": "stale" if any("stale" in item for item in row.get("data_warnings", ())) else "no stale flag",
    }


def error_analysis(items, min_group=5):
    """Describe signed errors and Brier score by observed condition."""
    groups = defaultdict(list)
    for key, predictions in _groups(items).items():
        for row in predictions:
            if row.get("probability") is not None:
                for dimension, group in _conditions(row).items():
                    groups[key, dimension, str(group)].append(row)
    output = []
    for (market, dimension, group), rows in groups.items():
        n = len(rows)
        errors = np.asarray([row["probability"] - row["outcome"] for row in rows])
        mean = float(errors.mean())
        # Cluster by game as multiple players and forecasts can share one game outcome context.
        clusters = defaultdict(list)
        for row, error in zip(rows, errors, strict=True):
            clusters[row["game_id"]].append(error)
        interval = None
        if len(clusters) >= min_group:
            cluster_means = np.asarray([np.mean(values) for values in clusters.values()])
            half = 1.96 * float(cluster_means.std(ddof=1) / np.sqrt(len(cluster_means)))
            center = float(cluster_means.mean())
            interval = [max(-1., center - half), min(1., center + half)]
        signal = None
        if interval is not None and interval[0] > 0:
            signal = "overestimated"
        elif interval is not None and interval[1] < 0:
            signal = "underestimated"
        output.append(_market(market) | dict(dimension=dimension, group=group, n=n, games=len(clusters),
                      signed_error=mean, brier=float(np.mean(errors ** 2)), accuracy=sum(row["correct"] for row in rows) / n,
                      game_mean_error_interval=interval, direction=signal))
    return sorted(output, key=lambda row: (row["dimension"], -row["n"], row["group"]))


def _rolling(items, *, days=7, limit=60):
    rows = []
    for market, group in _groups(items).items():
        begin = pd.Timestamp(max(row["local_game_date"] for row in group)).date() - timedelta(days=limit - 1)
        active_days = sorted({row["local_game_date"] for row in group if row["local_game_date"] >= begin.isoformat()})
        indexed = defaultdict(list)
        for row in group:
            indexed[row["local_game_date"]].append(row)
        for day in active_days:
            right = pd.Timestamp(day).date()
            sample = [row for offset in range(days) for row in indexed[(right - timedelta(days=offset)).isoformat()]]
            summary = scores(sample)
            rows.append(_market(market) | dict(date=day, window_days=days,
                        missing_input_frequency=sum(bool(row.get("missing_inputs") or row.get("missing_features"))
                                                    for row in sample) / len(sample), **summary))
    return rows


@lru_cache(maxsize=32)
def _hash_file(path, mtime):
    return sha256(path.read_bytes()).hexdigest()


def model_versions(directory):
    directory = Path(directory)
    path = directory / "metadata.json"
    if not path.is_file():
        return []
    manifest = json.loads(path.read_text(encoding="utf-8"))
    versions = []
    for target, entry in manifest.get("selected", {}).items():
        bundle = directory / f"{target}_selected.joblib"
        if bundle.is_file():
            versions.append(dict(target=target, model_name=entry["model"], artifact=bundle.name,
                                 model_version=_hash_file(bundle, bundle.stat().st_mtime_ns),
                                 feature_schema="academic-1", role="frozen_reference",
                                 trained_at=manifest.get("trained_at"),
                                 selected_parameters=entry.get("params"), validation_auc=entry.get("roc_auc")))
    return versions


def _phase1_daily(view, day):
    result = dict(collected_games=0, player_rows_collected=0, box_corrections=0,
                  injury_snapshots_collected=0, pregame_lineup_rows_collected=0, data_quality_issues=0)
    if view is None:
        return result
    versions = view.read("box_versions")
    if not versions.empty:
        stamps = pd.to_datetime(versions.retrieved_at, utc=True, errors="coerce", format="mixed").dt.tz_convert(CENTRAL)
        today = versions.loc[stamps.dt.strftime("%Y-%m-%d").eq(day)]
        reasons = today.get("reason", pd.Series(index=today.index, dtype="string"))
        new = reasons.eq("new").fillna(False)
        result["collected_games"] = int(today.loc[new, "game_id"].nunique())
        result["box_corrections"] = int(reasons.eq("correction").sum())
        if "player_count" in today:
            result["player_rows_collected"] = int(today.loc[new, "player_count"].sum())
    for table, key in (("injuries", "injury_snapshots_collected"), ("lineups", "pregame_lineup_rows_collected"),
                       ("issues", "data_quality_issues")):
        records = view.read(table)
        if not records.empty and "retrieved_at" in records:
            stamps = pd.to_datetime(records.retrieved_at, utc=True, errors="coerce", format="mixed").dt.tz_convert(CENTRAL)
            recent = records.loc[stamps.dt.strftime("%Y-%m-%d").eq(day)]
            if table == "injuries" and "report_id" in recent:
                result[key] = int(recent["report_id"].nunique())
            elif table == "lineups":
                result[key] = int(recent.status.isin({"confirmed", "projected"}).sum())
            else:
                result[key] = len(recent)
    return result


def _readiness(labels, phase1_view):
    days = sorted({row["local_game_date"] for row in labels})
    missing = sum(bool(row.get("missing_features")) for row in labels)
    availability = sum(row.get("availability") not in {None, "missing", "unknown"} for row in labels)
    pregame = sum((row.get("context_features") or {}).get("lineup_status") in {"projected", "confirmed"} for row in labels)
    history = dict(injury_publications=0, pregame_lineups=0)
    if phase1_view is not None:
        injuries = phase1_view.read("injuries")
        lineups = phase1_view.read("lineups")
        if not injuries.empty:
            history["injury_publications"] = int(injuries.report_id.nunique())
        if not lineups.empty:
            history["pregame_lineups"] = int(lineups.loc[lineups.status.isin({"projected", "confirmed"}), "game_id"].nunique())
    drift = []
    for key, rows in _groups(labels).items():
        dated = sorted(rows, key=lambda row: row["local_game_date"])
        middle = len(dated) // 2
        older, newer = dated[:middle], dated[middle:]
        if len(older) >= 10 and len(newer) >= 10 and older[-1]["local_game_date"] != newer[0]["local_game_date"]:
            old = scores(older)
            new = scores(newer)
            drift.append(_market(key) | dict(earlier_n=old["n"], recent_n=new["n"],
                       earlier_prevalence=old["prevalence"], recent_prevalence=new["prevalence"],
                       earlier_brier=old["brier"], recent_brier=new["brier"]))
    return dict(labeled_examples=len(labels), first_date=days[0] if days else None,
                last_date=days[-1] if days else None, missing_features=missing,
                labeled_with_availability=availability, labeled_with_pregame_lineup=pregame,
                historical_coverage=history, drift_comparisons=drift,
                model_parameters_updated=False, recommendations=[
                    "Compare frozen and candidate models using chronological splits and prospectively captured snapshots.",
                    "Measure injury and lineup feature coverage before including them in model promotion decisions.",
                ])


def build_report(ledger, phase1_view=None, as_of=None, *, model_directory=Path("models"),
                 windows=(7, 14, 30, 60), date_range=None, targets=None):
    """Summarize genuine pregame predictions by market, model, stage and period."""
    cutoff = timestamp(ledger.now() if as_of is None else as_of)
    day = cutoff.tz_convert(CENTRAL).date()
    recorded = ledger.evaluations(history=as_of is not None and cutoff < timestamp(ledger.now()))
    selected = {}
    for row in recorded:
        if timestamp(row["evaluated_at"]) <= cutoff:
            selected[(row["snapshot_id"], row["prediction_id"])] = row | {"local_game_date": _game_day(row)}
    records = list(selected.values())
    eligible = _usable(records)
    labels = _official_or_latest(eligible)
    season = f"{day.year - int(day.month < 7)}-{(day.year - int(day.month < 7) + 1) % 100:02d}"
    metrics, bins = [], []
    for period, start, end, restrict in _periods(day, windows, season, date_range):
        group = [row for row in eligible if (not start or start <= row["local_game_date"])
                 and (not end or row["local_game_date"] <= end) and (not restrict or row["season"] == restrict)]
        for key, rows in _groups(group).items():
            metrics.append(_market(key) | dict(period=period, **scores(rows)))
            if period == "all":
                bins.append(_market(key) | calibration(rows))
    coverage = [row for row in ledger.coverage() if timestamp(row["created_at"]) <= cutoff]
    today_evaluations = [row for row in labels if _central_day(row["evaluated_at"]) == day.isoformat()]
    first_labels = ledger.first_labeled_at()
    newly_labeled = sum(_central_day(first_labels.get(
        (row["game_id"], row["player_id"], row["target"], row["threshold"], row["operator"]), row["evaluated_at"]))
        == day.isoformat() for row in today_evaluations)
    today_summary = [{"target": key[0], "threshold": key[1], "model_name": key[3],
                      "model_version": key[4], **scores(rows)} for key, rows in _groups(today_evaluations).items()]
    errors = error_analysis([row for row in eligible if row["kind"] == "model"])
    summary = _phase1_daily(phase1_view, day.isoformat()) | {
        "date": day.isoformat(), "predictions_evaluated": len(today_evaluations),
        "new_training_examples": newly_labeled, "metrics": today_summary,
        "observed_error_patterns": [row for row in errors if row["direction"] is not None][:20],
    }
    manifest = model_versions(model_directory)
    readiness = _readiness(labels, phase1_view)
    return dict(generated_at=cutoff.isoformat(), environment=ledger.environment, date=day.isoformat(),
                coverage=coverage, metrics=metrics, calibration=bins, rolling=_rolling(eligible),
                errors=errors, daily=summary, training_readiness=readiness,
                evaluation_status_counts=dict(Counter(row["evaluation_status"] for row in records)),
                model_versions=manifest, targets=registry_rows(targets))


def training_rows(ledger, as_of=None):
    """Reconstruct versioned labels with only the already-captured prospective inputs."""
    cutoff = timestamp(ledger.now() if as_of is None else as_of)
    selected = {}
    for row in ledger.evaluations(history=cutoff < timestamp(ledger.now()), model_only=True):
        if timestamp(row["evaluated_at"]) <= cutoff:
            selected[row["snapshot_id"], row["prediction_id"]] = row
    labeled = _official_or_latest([row for row in selected.values() if row["evaluation_status"] == "evaluated"])
    return [
        {key: row[key] for key in ("game_id", "player_id", "team_id", "opponent_id", "season", "game_date",
                                   "snapshot_id", "prediction_id", "created_at", "cutoff_at", "evaluated_at",
                                   "target", "threshold", "operator", "outcome", "actual_value", "box_revision",
                                   "model_version", "feature_schema", "official", "availability")}
        | {"features": _json(row.get("features") or {}), "feature_columns": _json(row.get("feature_columns") or []),
           "context_features": _json(row.get("context_features") or {}), "freshness": _json(row.get("freshness") or {}),
           "joint_actuals": _json({stat: target_value(stat, row["actual"]) for stat in STATS}),
           "conditional_on_participation": True, "environment": ledger.environment}
        for row in labeled
    ]


def _training_dataset(ledger, cutoff, model_directory):
    records = training_rows(ledger, cutoff)
    digest = sha256(_json(records, canonical=True).encode()).hexdigest()
    folder = ledger.root / "training"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{digest}.parquet"
    manifest = folder / f"{digest}.json"
    if records and not file.exists():
        with NamedTemporaryFile(dir=folder, suffix=".parquet", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            pd.DataFrame(records).to_parquet(temporary, index=False)
            temporary.replace(file)
        finally:
            temporary.unlink(missing_ok=True)
    if not manifest.exists():
        atomic_bytes(manifest, _json({
            "dataset_version": digest, "training_cutoff_at": cutoff.isoformat(), "environment": ledger.environment,
            "labeled_examples": len(records), "dataset": file.name if records else None,
            "dataset_schema": "prospective-1", "model_references": model_versions(model_directory),
            "candidate_artifacts": "model-registry/candidates", "training_runs": "model-registry/candidates",
            "model_comparisons": "model-registry/comparisons", "model_role_events": "model-registry/reviews", "promotion_policy": "requires chronological validation",
        }).encode())
    return dict(version=digest, labeled_examples=len(records), manifest=str(manifest),
                dataset=str(file) if records else None)


def write_report(ledger, phase1_view=None, as_of=None, *, model_directory=Path("models"), **options):
    cutoff = timestamp(ledger.now() if as_of is None else as_of)
    report = build_report(ledger, phase1_view, cutoff, model_directory=model_directory, **options)
    report["training_dataset"] = _training_dataset(ledger, cutoff, model_directory)
    payload = _json(report).encode()
    atomic_bytes(ledger.root / "reports" / f"{report['date']}.json", payload)
    atomic_bytes(ledger.root / REPORT_FILE, payload)
    return report
