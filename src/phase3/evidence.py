"""Match genuine final-window forecasts to their verified actual outcomes."""
from collections import defaultdict

import pandas as pd

from src.phase1.storage import timestamp
from src.phase2.targets import target_value

RECENT_BASELINE = "historical_recent_mean_v1"
BINARY_BASELINE = "weighted_historical_binary_rate_v1"


def slot(task, target, threshold=None):
    return f"{task}:{target}:{threshold:g}" if task == "classification" else f"{task}:{target}"


def parse_slot(value):
    fields = value.split(":")
    if len(fields) == 2 and fields[0] == "regression":
        return fields[0], fields[1], None
    if len(fields) == 3 and fields[0] == "classification":
        level = float(fields[2])
        if level < 0 or level == float("inf") or level != level:
            raise ValueError(f"Invalid classification threshold {fields[2]!r}")
        return fields[0], fields[1], level
    raise ValueError(f"Invalid target slot {value!r}")


def prospective_examples(ledger, *, exclude_games=()):
    """Keep probabilities, forecast times and regression projections on one matched appearance."""
    games = {}
    for row in ledger.evaluations(official_only=True):
        if row["evaluation_status"] != "evaluated" or row["game_id"] in exclude_games:
            continue
        key = row["game_id"], row["player_id"]
        if key not in games:
            games[key] = {"row": row, "classifications": defaultdict(list)}
        if row["kind"] in {"model", "shadow", "baseline"}:
            market = slot("classification", row["target"], row["threshold"])
            games[key]["classifications"][market].append(row)
    return games.values()


def _timing(row):
    return dict(date=row["game_date"], game_id=row["game_id"], player_id=row["player_id"],
                created_at=row["created_at"], tipoff_at=row.get("actual_tipoff_at") or row["scheduled_tipoff_at"],
                evaluated_at=row["evaluated_at"], environment=row["environment"])


def _projections(row, target_key):
    context = row.get("context_features") or {}
    return (context.get("phase3_projections") or {}).get(target_key, [])


def _classification_rows(item, manifest):
    operator = manifest.get("operator", ">=")
    return [row for row in item["classifications"].get(manifest["target_key"], ())
            if row.get("operator", ">=") == operator]


def _matched_condition(candidate, champion):
    fields = ("snapshot_id", "game_id", "player_id", "target", "operator", "threshold", "box_revision", "outcome")
    return (all(candidate.get(field) == champion.get(field) for field in fields)
            and timestamp(candidate["cutoff_at"]) == timestamp(champion["cutoff_at"])
            and timestamp(candidate["created_at"]) == timestamp(champion["created_at"]))


def shadow_pairs(examples, manifest, champion_version):
    records = []
    task, target, key, version = (manifest[name] for name in ("task", "target", "target_key", "version"))
    for item in examples:
        if task == "classification":
            group = _classification_rows(item, manifest)
            candidate = next((row for row in group if row["kind"] == "shadow" and row["model_version"] == version), None)
            champion = next((row for row in group if candidate is not None and row["kind"] in {"model", "baseline"}
                             and row["model_version"] == champion_version and _matched_condition(candidate, row)), None)
            if champion is not None:
                records.append(_timing(candidate) | dict(actual=candidate["outcome"], candidate=candidate["probability"],
                               champion=champion["probability"], champion_created_at=champion["created_at"],
                               candidate_version=version, champion_version=champion_version))
            continue
        row = item["row"]
        estimates = _projections(row, key)
        candidate = next((entry for entry in estimates if entry["role"] == "shadow" and entry["version"] == version), None)
        champion = next((entry for entry in estimates if entry["role"] in {"champion", "baseline"}
                         and entry["version"] == champion_version), None)
        actual = target_value(target, row["actual"] or {})
        if candidate is not None and champion is not None and actual is not None:
            records.append(_timing(row) | dict(actual=actual, candidate=candidate["expected"],
                           champion=champion["expected"], champion_created_at=row["created_at"],
                           candidate_version=version, champion_version=champion_version))
    return pd.DataFrame(records)


def production_series(examples, manifest):
    rows = []
    key, version = manifest["target_key"], manifest["version"]
    for item in examples:
        if manifest["task"] == "classification":
            record = next((row for row in _classification_rows(item, manifest) if
                           row["kind"] == "model" and row["model_version"] == version), None)
            if record is not None:
                rows.append(_timing(record) | {"prediction": record["probability"], "actual": record["outcome"]}
                            | {key: val for key, val in (record.get("features") or {}).items() if isinstance(val, (int, float))})
        else:
            record = item["row"]
            projection = next((row for row in _projections(record, key) if row["role"] == "champion"
                               and row["version"] == version), None)
            actual = target_value(manifest["target"], record["actual"] or {})
            if projection is not None and actual is not None:
                rows.append(_timing(record) | {"prediction": projection["expected"], "actual": actual,
                            "lower": projection["lower"], "upper": projection["upper"]}
                            | {name: value for name, value in projection.get("features", {}).items()
                               if isinstance(value, (int, float))})
    return pd.DataFrame(rows)


def regression_scorecards(examples):
    """Score saved projection intervals and means on the same verified appearances."""
    from src.phase3.training import regression_metrics

    groups = defaultdict(list)
    for item in examples:
        row = item["row"]
        projections = (row.get("context_features") or {}).get("phase3_projections") or {}
        for target_key, estimates in projections.items():
            _, target, _ = parse_slot(target_key)
            actual = target_value(target, row["actual"] or {})
            if actual is None:
                continue
            for estimate in estimates:
                groups[target_key, estimate["version"], estimate["role"]].append({
                    "actual": actual, "expected": estimate["expected"], "lower": estimate.get("lower"),
                    "upper": estimate.get("upper"), "date": row["game_date"],
                })
    result = []
    for (target, version, role), observed in sorted(groups.items()):
        frame = pd.DataFrame(observed)
        intervals = frame[["lower", "upper"]].notna().all(axis=1).all()
        metrics = regression_metrics(frame.actual, frame.expected, lower=frame.lower if intervals else None,
                                     upper=frame.upper if intervals else None)
        result.append({"target_key": target, "version": version, "role": role,
                       "first_date": frame.date.min(), "last_date": frame.date.max(), "dates": frame.date.nunique()} | metrics)
    return result
