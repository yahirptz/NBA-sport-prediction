"""Audit immutable NBA forecasts, paired baselines, and verified outcomes from local records."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
import json
from math import isfinite
from numbers import Real
from pathlib import Path
import sqlite3

import numpy as np
from sklearn.metrics import auc, precision_recall_curve

from src.phase1.storage import ParquetStore, latest_box, timestamp, utc_now
from src.phase2.config import ServiceSettings, current_api_mode
from src.phase2.ledger import Ledger
from src.phase2.targets import OPERATORS, STATS, target_value
from src.phase2.usage import USAGE_FILE
from src.phase3.config import LearningSettings
from src.phase3.deployment import ModelStore
from src.phase3.jobs import TrainingJournal, phase3_root, read_json, write_json
from src.phase3.training import probability_metrics, regression_metrics
from src.phase4.analysis import AnalysisStore
from src.phase42.advanced import advanced_coverage
from src.phase42.ledger import SlateLedger, _metrics as _slate_metrics
from src.phase42.service import IntelligenceStore


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def classification_metrics(rows):
    """Score valid binary outcomes with saved decisions and proper probability metrics."""
    graded = [row for row in rows if row.get("outcome") in (0, 1)]
    with_odds = [row for row in graded if _finite(row.get("probability"))]
    y = [row["outcome"] for row in with_odds]
    p = [row["probability"] for row in with_odds]
    scoring = probability_metrics(y, p) if p else {}
    observed = {(row["lower"], row["upper"]): row for row in scoring.pop("reliability", [])}
    reliability = []
    for index in range(10):
        low, high = index / 10, (index + 1) / 10
        reliability.append(observed.get((low, high), {"lower": low, "upper": high, "n": 0,
                                                      "forecast": None, "actual": None}))
    outcomes = Counter()
    for row in graded:
        decision = row.get("predicted_class")
        if decision is None and _finite(row.get("probability")):
            decision = int(row["probability"] >= .5)
        if decision in (0, 1):
            outcomes[(row["outcome"], decision)] += 1
    tp, tn, fp, fn = (outcomes[key] for key in ((1, 1), (0, 0), (0, 1), (1, 0)))
    sensitivity, specificity = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    pr_auc = None
    if len(set(y)) == 2:
        precision, recall, _ = precision_recall_curve(y, p)
        pr_auc = float(auc(recall, precision))
    return scoring | {
        "n": len(graded), "n_probabilities": len(p), "n_classified": sum(outcomes.values()),
        "correct": tp + tn, "incorrect": fp + fn, "positives": tp + fn, "negatives": tn + fp,
        "accuracy": _ratio(tp + tn, sum(outcomes.values())), "precision": _ratio(tp, tp + fp),
        "recall": sensitivity, "specificity": specificity, "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None,
        "positive_prediction_success": _ratio(tp, tp + fp), "negative_prediction_success": _ratio(tn, tn + fn),
        "pr_auc": pr_auc, "mean_probability": float(np.mean(p)) if p else None,
        "observed_probability_sample_rate": float(np.mean(y)) if y else None, "reliability": reliability,
    }


def _regression(rows):
    results = regression_metrics([row["actual"] for row in rows], [row["expected"] for row in rows])
    bounded = [row for row in rows if _finite(row.get("lower")) and _finite(row.get("upper"))
               and row["lower"] <= row["upper"]]
    return results | {"interval_n": len(bounded), "interval_coverage": _ratio(
        sum(row["lower"] <= row["actual"] <= row["upper"] for row in bounded), len(bounded))}


def _role(row):
    context = row.get("context_features") or {}
    starts = context.get("recent_start_fraction")
    if context.get("expected_starter") is True:
        return "reported_starter"
    if context.get("expected_starter") is False:
        return "reported_reserve"
    if _finite(starts) and context.get("recent_start_observations", 0) >= 3:
        return "frequent_recent_starter" if starts >= .5 else "recent_reserve"
    return "insufficient_pregame_role_evidence"


def _threshold(row):
    return f'{row["target"]} {row["operator"]} {row["threshold"]:g}'


def _group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def _pregame(row):
    if not row.get("scheduled_tipoff_at") or not row.get("created_at") or not row.get("cutoff_at"):
        return False
    known_tips = [timestamp(value) for value in (row["scheduled_tipoff_at"], row.get("actual_tipoff_at")) if value]
    return timestamp(row["cutoff_at"]) <= timestamp(row["created_at"]) < min(known_tips)


def _event(row):
    return row["game_id"], row["player_id"], row["target"], row["operator"], row["threshold"]


def _unique(rows, key):
    return list({key(row): row for row in rows}.values())


def _scored(rows):
    return [row for row in rows if row["evaluation_status"] == "evaluated" and row.get("outcome") in (0, 1)]


def _paired_brier(pairs, *, replicates=1000, seed=44):
    blocks = defaultdict(list)
    for reference, candidate in pairs:
        if _finite(reference.get("probability")) and _finite(candidate.get("probability")):
            y = reference["outcome"]
            blocks[reference["game_date"]].append((candidate["probability"] - y)**2 - (reference["probability"] - y)**2)
    if not blocks:
        return {"n": 0, "dates": 0, "delta": None, "day_block_95_interval": None}
    totals = np.array([sum(values) for values in blocks.values()])
    counts = np.array([len(values) for values in blocks.values()])
    interval = None
    if len(blocks) >= 3:
        sample = np.random.default_rng(seed).integers(0, len(blocks), (replicates, len(blocks)))
        distribution = totals[sample].sum(axis=1) / counts[sample].sum(axis=1)
        interval = list(np.quantile(distribution, [.025, .975]))
    return {"n": int(counts.sum()), "dates": len(blocks), "delta": float(totals.sum() / counts.sum()),
            "day_block_95_interval": interval}


def _pair_rows(reference, comparators):
    return [(reference[_event(row)], row) for row in _unique(comparators, _event)
            if _event(row) in reference and reference[_event(row)]["outcome"] == row["outcome"]]


def _comparisons(models, alternatives):
    events = {_event(row): row for row in _scored(models)}
    scored = _scored(alternatives)
    groups = _group(scored, lambda row: (row["kind"], row["model_name"]))
    supplemental_baselines = {_event(row): row for row in scored if row["kind"] == "baseline"
                              and row["model_name"] == "weighted historical hit rate"}
    result = {}
    for (kind, name), candidates in groups.items():
        models_for_family = {}
        versions = _group(candidates, lambda row: row["model_version"]) if kind == "shadow" else {"recorded": candidates}
        for version, rows in versions.items():
            paired = _pair_rows(events, rows)
            models_for_family[version] = {
                "available": classification_metrics(_unique(rows, _event)),
                "paired_production": classification_metrics([model for model, _ in paired]),
                "paired_comparator": classification_metrics([candidate for _, candidate in paired]),
                "paired_comparator_minus_production_brier": _paired_brier(paired),
                "matched_conditions": sorted({_threshold(model) for model, _ in paired}),
                "available_conditions": sorted({_threshold(row) for row in rows}),
            }
            if kind == "shadow" and (extra := _pair_rows(supplemental_baselines, rows)):
                models_for_family[version]["paired_supplemental_baseline"] = {
                    "metrics": classification_metrics([baseline for baseline, _ in extra]),
                    "challenger_metrics": classification_metrics([candidate for _, candidate in extra]),
                    "challenger_minus_baseline_brier": _paired_brier(extra),
                }
        result[f"{kind}:{name}"] = models_for_family
    return result


def _players(ledger, start, end):
    candidates = [row for row in ledger.predictions(official_only=True, since=start) if row["game_date"] <= end]
    accepted = [row for row in candidates if _pregame(row)]
    all_production = [row for row in accepted if row["kind"] == "model"]
    production = _unique(all_production, _event)
    graded = _scored(production)
    breakdowns = {}
    for field, key in (("day", lambda row: row["game_date"]), ("target", lambda row: row["target"]),
                       ("model", lambda row: f'{row["model_name"]}:{row["model_version"]}'),
                       ("threshold", _threshold), ("direction", lambda row: row["operator"]),
                       ("availability", lambda row: row["availability"]), ("role", _role)):
        breakdowns[field] = {name: classification_metrics(rows) for name, rows in _group(graded, key).items()}
    return {
        "locked": len(production), "nonprospective_rows_excluded": len(candidates) - len(accepted),
        "duplicate_production_rows_excluded": len(all_production) - len(production),
        "evaluated": len(graded), "status_counts": dict(Counter(row["evaluation_status"] for row in production)),
        "metrics": classification_metrics(graded), "breakdowns": breakdowns,
        "comparison": _comparisons(production, [row for row in accepted if row["kind"] != "model"]),
    }, production


def _saved_research(root, environment, production):
    analyses = AnalysisStore(root, environment)
    players = _unique(production, lambda row: (row["snapshot_id"], row["player_id"]))
    projections = defaultdict(list)
    selected = []
    for sid, roster in _group(players, lambda row: row["snapshot_id"]).items():
        record = analyses.get(sid)
        if not record or timestamp(record["cutoff_at"]) > timestamp(roster[0]["created_at"]):
            continue
        by_id = {row["player_id"]: row for row in roster}
        for player in record["players"]:
            forecast = by_id.get(player["player_id"], {})
            actual = forecast.get("actual") or {}
            if actual.get("played") is not True:
                continue
            for model, estimates in (("empirical", player.get("projections", {})),
                                     ("validated", player.get("validated_projections", {}))):
                for stat, projection in estimates.items():
                    y = target_value(stat, actual) if stat in STATS else actual.get(stat)
                    estimate = projection.get("expected", projection.get("mean"))
                    if _finite(y) and _finite(estimate):
                        projections[f"{model}:{stat}"].append({
                            "expected": estimate, "actual": y, "lower": projection.get("lower"),
                            "upper": projection.get("upper"), "role": _role(forecast),
                        })
            for slot, estimates in (forecast.get("context_features") or {}).get("phase3_projections", {}).items():
                _, stat = slot.split(":", 1)
                y = target_value(stat, actual) if stat in STATS else actual.get(stat)
                for candidate in estimates:
                    if _finite(y) and _finite(candidate.get("expected")):
                        projections[f'{candidate["role"]}:{stat}:{candidate["version"]}'].append(candidate | {
                            "actual": y, "role": _role(forecast),
                        })
        for candidate in record.get("recommendations", ()):
            row = by_id.get(candidate["player_id"], {})
            actual = row.get("actual") or {}
            operator, stat = candidate["operator"], candidate["stat"]
            if candidate.get("eligible", True) and actual.get("played") is True and row.get("team_id") == actual.get("team_id"):
                y = target_value(stat, actual) if stat in STATS else actual.get(stat)
                if _finite(y) and operator in OPERATORS and _finite(candidate.get("probability")):
                    selected.append(candidate | {"outcome": int(OPERATORS[operator](y, candidate["threshold"]))})
    return {
        "selected_recommendations": classification_metrics(selected),
        "selected_by_validation": {key: classification_metrics(rows) for key, rows in _group(
            selected, lambda row: row.get("validation_status", "unknown")).items()},
        "player_projections": {key: _regression(rows) | {"by_role": {
            role: _regression(items) for role, items in _group(rows, lambda row: row["role"]).items()},
        } for key, rows in projections.items()},
    }


def _joint_key(selection):
    return tuple(sorted((leg["leg_id"], leg["tipoff_at"]) for leg in selection["legs"]))


def _slate_report(rows, game_dates):
    distinct = _unique(sorted(rows, key=lambda row: row["created_at"], reverse=True), _joint_key)
    scored = [row for row in distinct if row.get("joint_hit") is not None]
    legs = [leg for row in scored for leg in row["legs"]]
    unique_legs = [leg for leg in _unique(legs, lambda leg: (leg["leg_id"], leg["tipoff_at"]))
                   if leg["status"] in {"won", "lost", "push"}]
    group = defaultdict(list)
    for row in distinct:
        for name, value in (("scope", row["scope"]), ("market", row["market_group"]), ("length", len(row["legs"]))):
            group[f"{name}:{value}"].append(row)
        for value in {leg["market_type"] for leg in row["legs"]}:
            group[f"includes:{value}"].append(row)
    by_day = _group(distinct, lambda row: min(game_dates[game] for game in row["game_ids"]))
    scored_joint, independent = [], []
    for row in scored:
        outcome = {"outcome": row["joint_hit"], "game_date": min(game_dates[game] for game in row["game_ids"])}
        scored_joint.append(outcome | {"probability": row["probability"]})
        independent.append(outcome | {"probability": row["independence"]})
    exposures = Counter(leg["leg_id"] for leg in legs)
    return _slate_metrics(distinct) | {
        "saved_records": len(rows), "duplicates_excluded": len(rows) - len(distinct),
        "scored_game_dates": len({game_dates[game] for row in scored for game in row["game_ids"]}),
        "same_cases_independence": classification_metrics(independent), "same_cases_joint": classification_metrics(scored_joint),
        "paired_independence_minus_joint_brier": _paired_brier(zip(scored_joint, independent, strict=True)),
        "distinct_scoreable_legs": len(unique_legs), "scoreable_leg_occurrences": len(legs),
        "most_reused_leg_count": max(exposures.values(), default=0),
        "scoreable_leg_outcomes": dict(Counter(leg["status"] for leg in legs)),
        "deduplicated_leg_metrics": {market: classification_metrics([
            leg | {"outcome": int(leg["status"] == "won")} for leg in picks
        ]) for market, picks in _group(unique_legs, lambda leg: leg["market_type"]).items()},
        "by_day": {day: _slate_metrics(picks) for day, picks in by_day.items()},
        "by_group": {name: _slate_metrics(picks) for name, picks in group.items()},
    }


def _slates(ledger, games):
    days = {game["game_id"]: game["game_date"] for game in games}
    actual_tips = {game["game_id"]: timestamp(game["actual_tipoff_at"]) for game in games if game["actual_tipoff_at"]}
    found = defaultdict(list)
    for selection in ledger.records():
        if set(selection["game_ids"]) <= days.keys():
            original_lock = timestamp(selection["lock_at"])
            lock = min([original_lock, *(actual_tips[gid] for gid in selection["game_ids"] if gid in actual_tips)])
            if timestamp(selection["cutoff_at"]) <= timestamp(selection["created_at"]) < lock:
                found[selection["mode"]].append(selection)
    return {mode: _slate_report(found[mode], days) for mode in ("shadow", "paper", "individual")}


def _team_scores(root, environment, games, view):
    finished = {row["game_id"]: row for row in games if row["status"] == "final" and row["official_snapshot_id"] is not None}
    if not finished:
        return {"completed_official_games": 0, "scoreable_forecasts": 0}
    store = IntelligenceStore(root, environment)
    teams = latest_box(view, "teams")
    if teams.empty:
        return {"completed_official_games": len(finished), "scoreable_forecasts": 0}
    actuals = _group(teams.loc[teams.game_id.isin(finished)].to_dict("records"), lambda row: row["game_id"])
    labels, estimates = [], defaultdict(list)
    for gid, game in finished.items():
        snapshot = store.get(game["official_snapshot_id"])
        boxes = {row["team_id"]: row for row in actuals[gid]}
        if not snapshot or not boxes or timestamp(snapshot["cutoff_at"]) >= timestamp(game["tipoff_at"]):
            continue
        home = boxes.get(snapshot["game"]["home_team_id"], {}).get("pts")
        away = boxes.get(snapshot["game"]["away_team_id"], {}).get("pts")
        if not _finite(home) or not _finite(away):
            continue
        summary = snapshot["team_summary"]
        labels.append({"outcome": int(home > away), "probability": summary["home_win"]})
        for name, actual in (("home_score", home), ("away_score", away), ("margin", home - away), ("total", home + away)):
            projection = summary["projections"].get(name, {})
            estimates[name].append({"actual": actual, "expected": summary[name],
                                    "lower": projection.get("lower"), "upper": projection.get("upper")})
    return {"completed_official_games": len(finished), "scoreable_forecasts": len(labels),
            "home_win": classification_metrics(labels), "score_metrics": {
                name: _regression(rows) for name, rows in estimates.items()},
            "reference_home_win_50pct": classification_metrics([row | {"probability": .5} for row in labels])}


def _usage(path, zone, start, end):
    if not path.is_file():
        return {}
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        requests = conn.execute("SELECT requested_at,provider,outcome,actual_credits FROM usage WHERE kind='request'").fetchall()
    grouped = defaultdict(lambda: {"requests": 0, "successful": 0, "actual_credits": 0, "credit_rows": 0})
    for at, provider, outcome, credits in requests:
        day = timestamp(at).tz_convert(zone).date().isoformat()
        if start <= day <= end:
            stats = grouped[day, provider]
            stats["requests"] += 1
            stats["successful"] += int(outcome == "success")
            if credits is not None:
                stats["actual_credits"] += credits
                stats["credit_rows"] += 1
    return {day: {p: values | {"actual_credits": values["actual_credits"] if values["credit_rows"] else None}
                  for (d, p), values in grouped.items() if d == day} for day in sorted({day for day, _ in grouped})}


def _operations(settings, start, end, view):
    root, env = settings.phase1.root, settings.environment
    state = read_json(root / "service.json")
    quality = read_json(root / "quality.json")
    automation = read_json(root / "automation.json")
    errors = read_json(root / "phase43" / env / "errors" / "summary.json")
    store = ModelStore(root, environment=env)
    readiness = LearningSettings.load(settings.learning_config)
    tasks = TrainingJournal(phase3_root(root, env)).history()
    runs = [{key: row.get(key) for key in ("slot", "status", "reason", "started_at", "updated_at", "new_games",
                                          "new_appearances", "training_elapsed", "dataset_version")}
            | {"candidates": len(row.get("candidates", ())), "rejections": row.get("rejected", ()),
               "team_candidate": (row.get("team_candidate") or {}).get("status")}
            for row in tasks if row.get("updated_at")
            and start <= timestamp(row["updated_at"]).tz_convert(settings.phase1.timezone).date().isoformat() <= end]
    return {
        "service": state, "quality": {key: quality.get(key) for key in (
            "generated_at", "missing_games", "incomplete_games", "latest_completed_game", "roster_teams", "lineups", "injuries")},
        "advanced": advanced_coverage(view), "api_mode": current_api_mode(settings),
        "api_transports": _usage(root / USAGE_FILE, settings.phase1.timezone, start, end),
        "automation": {key: automation.get(key) for key in ("at", "collection", "next_external_refresh_at",
                                                           "next_external_refresh_stage", "next_reconciliation")},
        "phase43_errors": {key: errors.get(key) for key in ("at", "games", "rows")},
        "training": {"minimum_new_games": readiness.minimum_new_games,
                     "minimum_new_appearances": readiness.minimum_new_appearances, "threads": readiness.threads,
                     "runs": runs, "champions": store.champions(), "challengers": len(store.challengers()),
                     "deployment_events": store.history()},
    }


def audit(settings, *, start, end=None, now=None):
    """Read immutable snapshots and latest verified revisions without altering production state."""
    at = timestamp(utc_now() if now is None else now)
    start = date.fromisoformat(start).isoformat()
    end = date.fromisoformat(end).isoformat() if end else at.tz_convert(settings.phase1.timezone).date().isoformat()
    if end < start:
        raise ValueError("The ending game date must not precede the starting date")
    root, environment = settings.phase1.root, settings.environment
    ledger = Ledger(root, environment=environment)
    games = ledger._query("""SELECT g.game_id, g.game_date, g.status, g.lifecycle, g.official_snapshot_id, g.tipoff_at,
                                   g.actual_tipoff_at, official.created_at AS official_created_at,
                                   official.cutoff_at AS official_cutoff_at, latest.evaluated_at, latest.box_revision
                              FROM games g LEFT JOIN snapshots official ON official.id=g.official_snapshot_id
                              LEFT JOIN evaluation_batches latest ON latest.id=(
                                  SELECT MAX(batch.id) FROM evaluation_batches batch WHERE batch.game_id=g.game_id)
                              WHERE g.game_date BETWEEN ? AND ? ORDER BY g.game_date, g.tipoff_at, g.game_id""",
                          (start, end))
    players, production = _players(ledger, start, end)
    view = ParquetStore(root).view()
    return {
        "schema": "court-predict-reliability-audit-1", "start": start, "end": end, "as_of": at.isoformat(),
        "environment": environment, "games": games, "players": players,
        "saved_research": _saved_research(root, environment, production),
        "slate": _slates(SlateLedger(root, environment=environment), games),
        "teams": _team_scores(root, environment, games, view),
        "operations": _operations(settings, start, end, view),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--start", required=True, help="First local game date, inclusive")
    parser.add_argument("--end", help="Last local game date, inclusive. Defaults to today.")
    parser.add_argument("--output", type=Path, help="Optional JSON report file. Defaults to standard output.")
    args = parser.parse_args(argv)
    result = audit(ServiceSettings.load(args.config, args.root), start=args.start, end=args.end)
    if args.output:
        write_json(args.output, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
