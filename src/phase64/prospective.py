"""Audit archived pregame comparisons and actual production input coverage."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from itertools import combinations
import json
from math import isfinite
from numbers import Real
from pathlib import Path
import sqlite3

import pandas as pd

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase2.ledger import Ledger
from src.phase2.targets import OPERATORS
from src.phase44.audit import _paired_brier
from src.phase44.calibration import calibration_diagnostics
from src.phase62.shadows import _Archive, _is_probability, _stamp
from src.phase63.pregame import VARIANT as OPPORTUNITY
from src.phase64.pregame import RECIPE as SPECIALIST_PAYLOAD, VARIANT as SPECIALIST


DEPLOYED = "2026-12-23T04:21:24+00:00"
EDITIONS = ("v62", "v63", "v64")
STATUSES = ("settled", "pending", "void", "invalid")


@contextmanager
def _readonly(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        yield db


def _clock(value):
    if not value:
        return None
    try:
        result = timestamp(value)
        return None if pd.isna(result) else result
    except (TypeError, ValueError):
        return None


def _valid_probability(entry):
    return isinstance(entry, dict) and _is_probability(entry.get("probability")) and bool(entry.get("version"))


def _read_archive(root, environment, cutoff):
    archive = _Archive(root, environment)
    if not archive.path.is_file():
        return [], {}
    with _readonly(archive.path) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "captures" not in tables or "grades" not in tables:
            return [], {}
        captures = [dict(row) for row in db.execute("""
            SELECT c.*, grade.results, grade.evaluated_at
              FROM captures c LEFT JOIN grades grade ON grade.id=(
                  SELECT id FROM grades WHERE capture_id=c.id AND evaluated_at<=? ORDER BY id DESC LIMIT 1
              )
             WHERE c.captured_at<=? ORDER BY c.captured_at,c.id
        """, (_stamp(cutoff), _stamp(cutoff)))]
        amendments = defaultdict(list)
        if "challenger_captures" in tables:
            for row in db.execute("SELECT * FROM challenger_captures WHERE captured_at<=?", (_stamp(cutoff),)):
                amendments[row["capture_id"]].append(dict(row))
    return captures, amendments


def _capture_rows(core, amendments, bound, deadline):
    """Join immutable same-snapshot conditions, retaining each edition's write clock."""
    core_time = _clock(core["captured_at"])
    records, variants, writes = {}, defaultdict(dict), defaultdict(dict)
    for row in json.loads(core["records"]):
        key = row["key"]
        for edition, value in row["variants"].items():
            variants[key][edition], writes[key][edition] = value, core_time
        if key not in records:
            records[key] = row
    for amendment in amendments:
        edition, saved = amendment["edition"], _clock(amendment["captured_at"])
        if not saved or not core_time <= saved <= bound or saved >= deadline:
            continue
        payload = json.loads(amendment["payload"])
        if edition == SPECIALIST and payload.get("schema") == SPECIALIST_PAYLOAD:
            for row in payload["records"]:
                key = row["key"]
                if key in records:
                    continue
                records[key] = row
                variants[key][edition], writes[key][edition] = row["variants"].get(edition), saved
            payload = payload["variants"]
        for key, value in payload.items():
            if key in records:
                variants[key][edition], writes[key][edition] = value, saved
    return ((row, variants[key], writes[key]) for key, row in records.items())


def _settlement(record, grade, graded_at, actual_start, frozen_at, observation_cutoff):
    status = grade.get("status", "pending")
    if status != "settled":
        return status if status in {"pending", "void"} else "invalid"
    observed, actual = _clock(grade.get("observed_at")), grade.get("actual")
    comparison = OPERATORS.get(record.get("operator"))
    if (not comparison or not isinstance(actual, Real) or isinstance(actual, bool) or not isfinite(actual) or not grade.get("box_revision")
            or record["period"] != "full_game" and not grade.get("event_revision")
            or not observed or not graded_at or not frozen_at < observed <= graded_at <= observation_cutoff
            or observed < actual_start or grade.get("outcome") not in (0, 1)
            or int(comparison(actual, record["threshold"])) != grade["outcome"]):
        return "invalid"
    return "settled"


def _measure(captures, amendments, snapshots, cutoff, since):
    totals = {edition: Counter() for edition in EDITIONS}
    games, dates, windows = defaultdict(set), defaultdict(set), defaultdict(list)
    grades, excluded = {}, Counter()
    for core in captures:
        snapshot = snapshots.get(core["snapshot_id"])
        captured = _clock(core["captured_at"])
        if not captured or captured < since or captured > cutoff:
            continue
        if not snapshot or snapshot["stage"] != "final" or snapshot["game_id"] != core["game_id"]:
            excluded["missing_official_source_snapshot"] += 1
            continue
        recorded_tip = _clock(json.loads(core["schedule"]).get("tipoff_at"))
        scheduled, actual = _clock(snapshot["scheduled_tipoff_at"]), _clock(snapshot["actual_tipoff_at"])
        created, source_cutoff = _clock(snapshot["created_at"]), _clock(snapshot["cutoff_at"])
        if not scheduled or recorded_tip != scheduled or not created or not source_cutoff:
            excluded["inconsistent_snapshot_clocks"] += 1
            continue
        deadline = min(scheduled, actual) if actual else scheduled
        if not source_cutoff <= created <= captured < deadline:
            excluded["late_or_inconsistent_capture"] += 1
            continue
        receipt = json.loads(core["results"] or "{}")
        graded_at = _clock(core["evaluated_at"])
        seen = set()
        for record, variants, writes in _capture_rows(core, amendments.get(core["id"], ()), cutoff, deadline):
            condition = (record["period"], record["market"], record["operator"], float(record["threshold"]),
                         record["subject_id"], record.get("team_id"))
            if condition in seen or _clock(record.get("production_cutoff")) != source_cutoff:
                excluded["duplicate_or_mismatched_record"] += 1
                continue
            seen.add(condition)
            full = record["period"] == "full_game"
            names = ("platt" if full else "period_empirical", OPPORTUNITY, SPECIALIST)
            published = {}
            result = receipt.get(record["key"], {})
            for edition, name in zip(EDITIONS, names, strict=True):
                estimate = variants.get(name)
                if not _valid_probability(estimate):
                    continue
                written = writes[name]
                ready = _clock(estimate.get("bank_ready_at"))
                if ready and ready > source_cutoff:
                    excluded["late_challenger_inputs"] += 1
                    continue
                status = _settlement(record, result, graded_at, actual or scheduled, written, cutoff)
                totals[edition][status] += 1
                games[edition].add(core["game_id"])
                dates[edition].add(core["game_date"])
                windows[edition].append(written)
                if status == "settled":
                    published[edition] = estimate["probability"]
            if published:
                # If a game is rescheduled, use the newest valid snapshot of the condition.
                key = (core["game_id"], *condition)
                if key not in grades or captured > grades[key]["frozen_at"]:
                    grades[key] = {"game_id": core["game_id"], "day": core["game_date"], "condition": condition,
                                   "outcome": result["outcome"], "probabilities": published, "frozen_at": captured}
    counts = {edition: {"games": len(games[edition]), "dates": len(dates[edition]), "captured": sum(totals[edition].values()),
                        **{status: totals[edition][status] for status in STATUSES},
                        "first_capture_at": min(windows[edition]).isoformat() if windows[edition] else None,
                        "last_capture_at": max(windows[edition]).isoformat() if windows[edition] else None}
              for edition in EDITIONS}
    return counts, list(grades.values()), dict(excluded)


def _metrics(rows, editions):
    if not rows:
        return {"rows": 0, "games": 0, "dates": 0, "scores": {}, "paired_brier": {}}
    outcomes = [row["outcome"] for row in rows]
    estimates = {edition: [row["probabilities"][edition] for row in rows] for edition in editions}
    scores = {edition: {key: value for key, value in calibration_diagnostics(outcomes, estimate).items() if key != "reliability"}
              for edition, estimate in estimates.items()}
    differences = {}
    for left, right in combinations(editions, 2):
        pairs = (({"game_date": row["day"], "outcome": row["outcome"], "probability": reference}, {"probability": challenger})
                 for row, reference, challenger in zip(rows, estimates[left], estimates[right], strict=True))
        differences[f"{right}_minus_{left}"] = _paired_brier(pairs, replicates=500, seed=64)
    return {"rows": len(rows), "games": len({row["game_id"] for row in rows}), "dates": len({row["day"] for row in rows}),
            "scores": scores, "paired_brier": differences}


def comparisons(verified):
    output = {}
    for editions in (*combinations(EDITIONS, 2), EDITIONS):
        exact = [row for row in verified if all(edition in row["probabilities"] for edition in editions)]
        by_condition = defaultdict(list)
        for row in exact:
            by_condition[row["condition"][:4]].append(row)
        output["_".join(editions)] = _metrics(exact, editions) | {
            "full_game": _metrics([row for row in exact if row["condition"][0] == "full_game"], editions),
            "periods": _metrics([row for row in exact if row["condition"][0] != "full_game"], editions),
            "markets": [{"period": key[0], "market": key[1], "operator": key[2], "threshold": key[3], **_metrics(rows, editions)}
                        for key, rows in sorted(by_condition.items())]}
    return output


def _read_snapshots(root, environment, cutoff, since):
    ledger = Ledger(root, environment=environment)
    if not ledger.path.is_file():
        return {}, []
    with _readonly(ledger.path) as db:
        snapshots = {row["id"]: dict(row) for row in db.execute("""
            SELECT s.id,s.game_id,s.stage,s.created_at,s.cutoff_at,s.scheduled_tipoff_at,g.actual_tipoff_at,g.game_date,
                   s.id=g.official_snapshot_id AS official,s.freshness
              FROM snapshots s JOIN games g USING(game_id)
             WHERE s.stage='final' AND s.created_at>=? AND s.created_at<=?
        """, (_stamp(since), _stamp(cutoff)))}
        players = [dict(row) for row in db.execute("""
            SELECT s.id,p.player_id,p.team_id,p.player,p.availability,p.eligibility
              FROM games g JOIN snapshots s ON s.id=g.official_snapshot_id JOIN players p USING(payload_id)
             WHERE s.stage='final' AND s.created_at>=? AND s.created_at<=?
        """, (_stamp(since), _stamp(cutoff)))]
    return snapshots, players


def production_coverage(snapshots, players):
    lineups, availability, reported, submissions, team_lineups = Counter(), Counter(), Counter(), Counter(), Counter()
    seen_teams, games, stale_starts = set(), set(), set()
    latest_injury, latest_lineup = [], []
    for player in players:
        saved = snapshots.get(player["id"])
        if not saved or not saved["official"]:
            continue
        known, created = _clock(saved["cutoff_at"]), _clock(saved["created_at"])
        tips = [value for key in ("scheduled_tipoff_at", "actual_tipoff_at") if (value := _clock(saved[key]))]
        if not tips or not known or not created or not known <= created < min(tips):
            continue
        data = json.loads(player["player"])
        context = data.get("context_features") or {}
        lineup = context.get("lineup_status") or "unknown"
        lineups[lineup] += 1
        availability[player["availability"] or "missing"] += 1
        if data.get("injury_status") not in {None, "unknown", "missing"}:
            reported[player["availability"] or "missing"] += 1
        key = (saved["game_id"], player["team_id"])
        games.add(key[0])
        if lineup == "stale":
            stale_starts.add(key)
        if key in seen_teams:
            continue
        seen_teams.add(key)
        freshness = json.loads(saved["freshness"]).get("teams", {}).get(str(player["team_id"]), {})
        injury_at, lineup_at = _clock(freshness.get("injury_report_at")), _clock(freshness.get("lineup_at"))
        if not injury_at or injury_at > known:
            submission = "unavailable"
        else:
            latest_injury.append(injury_at)
            submission = "stale" if freshness.get("injury_report_is_stale") else freshness.get("injury_submission_status") or "unclassified"
        submissions[submission] += 1
        if lineup_at and lineup_at <= known:
            latest_lineup.append(lineup_at)
            team_lineups["stale" if freshness.get("lineup_is_stale") else "known"] += 1
        else:
            team_lineups["unavailable"] += 1
    return {"games": len(games), "team_game_sides": len(seen_teams), "player_game_rows": sum(lineups.values()),
            "player_lineup_labels": dict(sorted(lineups.items())), "team_lineup_freshness": dict(sorted(team_lineups.items())),
            "team_sides_with_stale_starter_labels": len(stale_starts), "team_injury_submissions": dict(sorted(submissions.items())),
            "player_availability": dict(sorted(availability.items())), "explicit_player_injury_reports": dict(sorted(reported.items())),
            "latest_snapshot_injury_publication_at": max(latest_injury).isoformat() if latest_injury else None,
            "latest_snapshot_lineup_at": max(latest_lineup).isoformat() if latest_lineup else None}


def _cache_inputs(root, cutoff):
    view = ParquetStore(root).view()
    lineups, reports, injuries = view.read("lineups"), view.read("injury_reports"), view.read("injuries")
    lineup_stats = {}
    for label in ("actual", "confirmed", "projected"):
        if lineups.empty:
            count, games = 0, 0
        else:
            received = pd.to_datetime(lineups.retrieved_at, utc=True, errors="coerce", format="mixed")
            seen = lineups.status.eq(label) & received.le(cutoff)
            if label != "actual":
                tip = pd.to_datetime(lineups.event_time, utc=True, errors="coerce", format="mixed")
                published = pd.to_datetime(lineups.published_at, utc=True, errors="coerce", format="mixed")
                seen &= received.lt(tip) & (published.isna() | (published.lt(tip) & published.le(cutoff)))
                if label == "confirmed":
                    seen &= published.notna() & lineups.source.notna()
            seen = lineups.loc[seen]
            count, games = len(seen), seen.game_id.nunique()
        lineup_stats[label] = {"rows_including_revisions": count, "games": games}
    report = {"publications_including_revisions": 0, "latest_publication_at": None, "latest_retrieval_at": None}
    if not reports.empty:
        receipt = pd.to_datetime(reports.retrieved_at, utc=True, errors="coerce", format="mixed")
        seen = receipt.le(cutoff)
        if seen.any():
            report |= {"publications_including_revisions": int(seen.sum()), "latest_retrieval_at": receipt.loc[seen].max().isoformat()}
            if not injuries.empty:
                publication = pd.to_datetime(injuries.published_at, utc=True, errors="coerce", format="mixed")
                clock = publication.loc[injuries.report_id.isin(reports.loc[seen, "report_id"]) & publication.le(cutoff)].max()
                if pd.notna(clock):
                    report["latest_publication_at"] = clock.isoformat()
    return {"lineups": lineup_stats, "injury_reports": report}


def audit(root, *, cutoff=None, since=DEPLOYED, environment="production", include_cache=True):
    cutoff, since = timestamp(cutoff or utc_now()), timestamp(since)
    captures, amendments = _read_archive(root, environment, cutoff)
    snapshots, players = _read_snapshots(root, environment, cutoff, since)
    counts, verified, excluded = _measure(captures, amendments, snapshots, cutoff, since)
    return {"as_of": cutoff.isoformat(), "since": since.isoformat(), "environment": environment, "external_requests": 0,
            "arm_definitions": {"v62": "Platt full-game calibration and personalized period empirical model",
                                "v63": "Frozen opportunity simulation", "v64": "Frozen period specialist"},
            "forecast_counts": counts, "excluded": excluded, "production_coverage": production_coverage(snapshots, players),
            "matched_conditions": comparisons(verified), "cache_inputs": _cache_inputs(root, cutoff) if include_cache else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--as-of")
    parser.add_argument("--since", default=DEPLOYED)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, cutoff=args.as_of, since=args.since)
    atomic_bytes(args.output, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps({key: result[key] for key in ("as_of", "forecast_counts", "production_coverage", "cache_inputs")}))


if __name__ == "__main__":
    main()
