"""Store measured opportunity, conversion and participation errors by official box revision."""
import argparse
from collections import defaultdict
from itertools import groupby
from math import isfinite
from pathlib import Path
import json

import numpy as np

from src.phase1.pipeline import rows
from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase2.ledger import Ledger
from src.phase3.deployment import drift_report, paired_day_bootstrap
from src.phase3.training import regression_metrics
from src.phase4.analysis import AnalysisStore
from src.phase42.service import IntelligenceStore
from src.phase43.mistakes import error_row
from src.phase43.reports import _wire


VERSION = "reliability-1"
OPPORTUNITIES = ("minutes", "fga", "fg3a", "fta", "usage_pct", "rebound_chances", "potential_assists", "pace")
CONVERSION = {"fg_pct": ("fgm", "fga"), "fg3_pct": ("fg3m", "fg3a"), "ft_pct": ("ftm", "fta")}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _rate(box, made, attempted):
    hits, chances = box.get(made), box.get(attempted)
    if _number(hits) and _number(chances) and 0 <= hits <= chances and chances > 0:
        return hits / chances
    return None


def _compare(expected, actual, source, lower=None, upper=None):
    if not _number(expected) or not _number(actual):
        return None
    interval = [lower, upper] if _number(lower) and _number(upper) and lower <= upper else None
    state = None if interval is None else "below" if actual < lower else "above" if actual > upper else "within"
    return {"expected": expected, "actual": actual, "actual_minus_expected": actual - expected,
            "forecast_source": source, "saved_interval": interval, "interval_result": state}


def _team_comparisons(team_record, game_boxes, team_id):
    if not team_record or len(game_boxes) != 2:
        return {}
    game = team_record["game"]
    home, away = game["home_team_id"], game["away_team_id"]
    sides = {box["team_id"]: box for box in game_boxes}
    if set(sides) != {home, away} or not all(_number(box.get("pts")) for box in sides.values()):
        return {}
    home_pts, away_pts = [sides[team]["pts"] for team in (home, away)]
    summary = team_record["team_summary"]
    observed = {"home_score": home_pts, "away_score": away_pts, "margin": home_pts - away_pts,
                "total": home_pts + away_pts}
    fields = {"team_points": "home_score" if team_id == home else "away_score", "home_margin": "margin", "total": "total"}
    comparisons = {}
    for name, stat in fields.items():
        projection = summary.get("projections", {}).get(stat, {})
        if match := _compare(summary.get(stat), observed[stat], "saved experimental team score forecast",
                             projection.get("lower"), projection.get("upper")):
            comparisons[name] = match
    return comparisons


def reliability_row(row, person, team_record=None, game_boxes=()):
    actual = row.get("actual") or {}
    played = actual.get("played")
    projected = person.get("projections", {})
    validated = person.get("validated_projections", {})
    evidence = {**projected, **validated}
    if person.get("minutes_source", {}).get("expected") is not None:
        evidence["minutes"] = person["minutes_source"]
    row_error = error_row(row, projected)
    measured = {}
    if played is True:
        for stat in (*OPPORTUNITIES, row["target"]):
            forecast = evidence.get(stat) or {}
            source = forecast.get("source") or ("validated projection" if stat in validated else "saved distribution")
            value = forecast.get("expected", forecast.get("mean"))
            if match := _compare(value, actual.get(stat, row.get("actual_value") if stat == row["target"] else None),
                                 source, forecast.get("lower"), forecast.get("upper")):
                measured[stat] = match | {"kind": "opportunity" if stat in OPPORTUNITIES else "target"}
        means = {stat: item.get("expected", item.get("mean")) for stat, item in evidence.items() if isinstance(item, dict)}
        for field, (made, attempts) in CONVERSION.items():
            if match := _compare(_rate(means, made, attempts), _rate(actual, made, attempts),
                                 "ratio of saved made and attempted projections"):
                measured[field] = match | {"kind": "conversion"}
    if (team_record and team_record["game"]["game_id"] == row["game_id"]
            and timestamp(team_record["cutoff_at"]) <= timestamp(row["cutoff_at"])):
        for name, match in _team_comparisons(team_record, game_boxes, row.get("team_id")).items():
            measured[name] = match | {"kind": "game_environment"}

    context = row.get("context_features") or {}
    minute_projections = context.get("phase3_projections", {}).get("regression:minutes", ())
    minute_baseline = next((item.get("expected") for item in minute_projections if item.get("role") == "baseline"), None)
    minute_shadows = {}
    if played is True:
        for item in minute_projections:
            if item.get("role") == "shadow" and item.get("version") and (
                    match := _compare(item.get("expected"), actual.get("minutes"), item.get("algorithm", "saved shadow"),
                                      item.get("lower"), item.get("upper"))):
                minute_shadows[item["version"]] = match | {"baseline": minute_baseline}
    flags = set(row_error["pregame_flags"])
    if row.get("availability") in {"uncertain", "doubtful", "probable", "questionable"}:
        flags.add("pregame_availability_uncertain")
    if context.get("confirmed_unavailable_teammate_ids"):
        flags.add("confirmed_absent_teammate")
    if _number(recent := context.get("recent_minutes_mean_10")):
        flags.add("recent_under_15_minutes" if recent < 15 else "recent_15_to_under_25" if recent < 25 else "recent_25_plus_minutes")
    if _number(support := row.get("historical_appearances")) and support < 15:
        flags.add("under_15_prior_appearances")
    if _number(starts := context.get("recent_start_fraction")) and (context.get("recent_start_observations") or 0) >= 5:
        flags.add("usual_starter" if starts >= .8 else "usual_reserve" if starts <= .2 else "variable_starting_role")
        if context.get("expected_starter") is True and starts <= .2:
            flags.add("projected_new_starter")
    if _number((margin := measured.get("home_margin", {})).get("actual")) and abs(margin["actual"]) >= 20:
        flags.add("observed_margin_20_plus")
    return row_error | {
        "game_date": row["game_date"], "team_id": row.get("team_id"), "forecast_class": row.get("predicted_class"),
        "feature_schema": row.get("feature_schema"), "payload_id": row.get("payload_id"), "source_box": actual.get("source"),
        "actual_started": actual.get("started"), "pregame_starter": context.get("expected_starter"),
        "pregame_availability": row.get("availability"), "measured": measured, "context_groups": sorted(flags),
        "minutes_shadows": minute_shadows,
        "interpretation": "Observed discrepancies describe forecast error without assigning cause.",
    }


def _cohorts(records, min_rows=30, min_dates=5):
    matched = defaultdict(list)
    for row in records:
        if row["status"] == "evaluated" and row["outcome"] in (0, 1):
            for flag in row["context_groups"]:
                matched[(row["target"], flag)].append(row)
    groups = [(key, rows_) for key, rows_ in sorted(matched.items())
              if len(rows_) >= min_rows and len({row["game_date"] for row in rows_}) >= min_dates]
    results = []
    for (target, group), sample in groups:
        dates = [row["game_date"] for row in sample]
        bias = [row["probability"] - row["outcome"] for row in sample]
        interval = paired_day_bootstrap(dates, bias, confidence=1 - .05 / len(groups), samples=1999)
        minutes = [row["measured"]["minutes"]["actual_minus_expected"] for row in sample if "minutes" in row["measured"]]
        results.append({"target": target, "group": group, "rows": len(sample), "dates": len(set(dates)),
                        "forecast_minus_outcome": float(np.mean(bias)), "simultaneous_interval": interval,
                        "mean_minutes_error": float(np.mean(minutes)) if minutes else None, "minutes_comparisons": len(minutes)})
    return results


def _drift(records):
    ordered = sorted((row for row in records if row["status"] == "evaluated" and row["outcome"] in (0, 1)),
                     key=lambda row: (row["target"], row["model_version"]))
    reports = []
    for (target, version), group in groupby(ordered, key=lambda row: (row["target"], row["model_version"])):
        data = [{"date": row["game_date"], "actual": row["outcome"], "prediction": row["probability"],
                 "recent_minutes": (row["measured"].get("minutes") or {}).get("expected"),
                 "uncertain_availability": float("pregame_availability_uncertain" in row["context_groups"])}
                for row in group]
        days = sorted({row["date"] for row in data})
        boundary = set(days[-7:])
        reference_days = set(days[-28:-7])
        report = drift_report("classification", [row for row in data if row["date"] in reference_days],
                              [row for row in data if row["date"] in boundary],
                              features=("recent_minutes", "prediction", "uncertain_availability"))
        reports.append({"target": target, "model_version": version, **report,
                        "action": "review challenger evidence" if report["status"] == "possible_drift" else "collect observations"})
    return reports


def _shadow_minutes(records):
    unique = {}
    for row in records:
        for version, projected in row.get("minutes_shadows", {}).items():
            unique[(version, row["snapshot_id"], row["player_id"])] = (row["game_date"], projected)
    by_version = defaultdict(list)
    for (version, _, _), observation in unique.items():
        by_version[version].append(observation)
    report = {}
    for version, sample in sorted(by_version.items()):
        matched = [(day, row) for day, row in sample if _number(row.get("baseline")) and row["saved_interval"]]
        if not matched:
            continue
        days, projections = zip(*matched, strict=True)
        y = np.array([item["actual"] for item in projections])
        p = np.array([item["expected"] for item in projections])
        base = np.array([item["baseline"] for item in projections])
        lower, upper = np.asarray([item["saved_interval"] for item in projections]).T
        delta = np.abs(y - p) - np.abs(y - base)
        report[version] = {"dates": len(set(days)), "shadow": regression_metrics(y, p, lower=lower, upper=upper),
                           "baseline": regression_metrics(y, base), "paired_mae_delta": float(delta.mean()),
                           "paired_day_interval": paired_day_bootstrap(days, delta)}
    return report


def write_reliability(settings, now=None, *, view=None, destination=None):
    """Refresh the derived summary, appending evidence only for new official revisions."""
    at = timestamp(utc_now() if now is None else now)
    root, env = settings.phase1.root, settings.environment
    path = Path(destination) if destination else root / "phase44" / env / VERSION
    ledger = Ledger(root, environment=env)
    revision_list = ledger.official_evaluation_revisions()
    pending, records = [], []
    for item in revision_list:
        game, revision, sid = item["game_id"], item["box_revision"], item["snapshot_id"]
        file = path / "games" / game / f"{sid}-{revision}.json"
        if file.is_file():
            records.extend(json.loads(file.read_text(encoding="utf-8"))["records"])
        else:
            pending.append((item, file))
    if pending:
        played = AnalysisStore(root, env)
        teams = IntelligenceStore(root, env)
        view = view if view is not None else ParquetStore(root).view()
        team_boxes = defaultdict(list)
        final_revisions = {(item["game_id"], item["box_revision"]) for item, _ in pending}
        frame = view.read("teams")
        if not frame.empty:
            candidates = frame.reindex(columns=["game_id", "revision", "team_id", "pts"])
            ids = {gid for gid, _ in final_revisions}
            selected = candidates.loc[candidates.game_id.isin(ids)].drop_duplicates(["game_id", "revision", "team_id"], keep="first")
            for box in rows(selected):
                team_boxes[(box["game_id"], box["revision"])].append(box)
        for item, file in pending:
            sid, game, revision = item["snapshot_id"], item["game_id"], item["box_revision"]
            players = {p["player_id"]: p for p in (played.get(sid) or {}).get("players", [])}
            team = teams.get(sid)
            official = ledger.evaluations(game, official_only=True, model_only=True)
            latest = [row for row in official if row["box_revision"] == revision and row["snapshot_id"] == sid]
            current = [reliability_row(row, players.get(row["player_id"], {}), team, team_boxes[(game, revision)])
                       for row in latest if row["evaluation_status"] != "awaiting_result"]
            if current:
                atomic_bytes(file, _wire({"version": VERSION, **item, "records": current}))
                records.extend(current)
    result = {"version": VERSION, "generated_at": at.isoformat(), "records": len(records),
              "games": len({row["game_id"] for row in records}), "cohorts": _cohorts(records),
              "drift": _drift(records), "prospective_minutes_shadows": _shadow_minutes(records),
              "measured_coverage": {stat: sum(stat in row["measured"] for row in records)
                                    for stat in sorted({key for row in records for key in row["measured"]})}}
    atomic_bytes(path / "summary.json", _wire(result))
    return result


def main():
    from src.phase2.config import ServiceSettings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--destination", type=Path, help="Write a separate reliability evidence archive")
    args = parser.parse_args()
    settings = ServiceSettings.load(args.config, root=args.root)
    print(json.dumps(write_reliability(settings, destination=args.destination), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
