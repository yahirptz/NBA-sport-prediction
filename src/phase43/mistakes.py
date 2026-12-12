"""Record measured forecast errors and recurring residual patterns."""
from collections import defaultdict
import math

from src.phase1.storage import atomic_bytes, timestamp, utc_now
from src.phase2.ledger import Ledger
from src.phase4.analysis import AnalysisStore
from src.phase43.reports import _wire


def error_row(row, projected):
    """Keep saved expectations, verified outcomes and their differences together."""
    actual = row.get("actual") or {}
    player_target = row["target"]
    expectations = ("minutes", "fga", "fg3a", "fta", "pace", player_target)
    differences = {}
    for stat in dict.fromkeys(expectations):
        expected = (projected.get(stat) or {}).get("mean")
        result = row.get("actual_value") if stat == player_target else actual.get(stat)
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (expected, result)):
            differences[stat] = {"expected": expected, "actual": result, "actual_minus_expected": result - expected}
    probability, outcome = row["probability"], row.get("outcome")
    inputs = row.get("context_features") or {}
    flags = [key for key in ("recent_team_change", "back_to_back") if inputs.get(key)]
    if row.get("availability") == "uncertain":
        flags.append("pregame_availability_uncertain")
    if probability >= .9:
        flags.append("probability_at_least_90_percent")
    return {
        "snapshot_id": row["snapshot_id"], "prediction_id": row["prediction_id"], "game_id": row["game_id"],
        "player_id": row["player_id"], "target": player_target, "threshold": row["threshold"],
        "operator": row["operator"], "model_version": row["model_version"], "cutoff_at": row["cutoff_at"],
        "evaluated_at": row["evaluated_at"], "box_revision": row["box_revision"], "probability": probability,
        "actual_value": row.get("actual_value"), "actual_participation": actual.get("played"),
        "outcome": outcome, "status": row["evaluation_status"], "brier": row.get("brier"),
        "evaluation_reason": row.get("evaluation_reason"), "differences": differences, "pregame_flags": flags,
        "log_loss": -(outcome * math.log(max(1e-12, probability)) +
                      (1 - outcome) * math.log(max(1e-12, 1 - probability))) if outcome in (0, 1) else None,
    }


def recurring(records, *, min_records=30, min_games=5):
    groups = defaultdict(list)
    for row in records:
        if row["status"] == "evaluated" and row["outcome"] in (0, 1):
            for flag in row["pregame_flags"]:
                groups[(row["target"], flag)].append(row)
    return [{"target": target, "context": flag, "rows": len(items), "games": len({r["game_id"] for r in items}),
             "mean_probability": sum(r["probability"] for r in items) / len(items),
             "observed_rate": sum(r["outcome"] for r in items) / len(items),
             "brier": sum(r["brier"] for r in items) / len(items),
             "interpretation": "Observed association across recorded games"}
            for (target, flag), items in sorted(groups.items())
            if len(items) >= min_records and len({r["game_id"] for r in items}) >= min_games]


def write_errors(settings, now=None):
    root = settings.phase1.root
    env = settings.environment
    ledger = Ledger(root, environment=env)
    analyses = AnalysisStore(root, env)
    path = root / "phase43" / env / "errors"
    reports = defaultdict(list)
    projection_cache = {}
    for row in ledger.evaluations(official_only=True, model_only=True):
        if row["evaluation_status"] == "awaiting_result":
            continue
        snapshot = row["snapshot_id"]
        if snapshot not in projection_cache:
            record = analyses.get(snapshot) or {}
            projection_cache[snapshot] = {player["player_id"]: player.get("projections", {})
                                          for player in record.get("players", ())}
        projections = projection_cache[snapshot].get(row["player_id"], {})
        reports[(row["game_id"], row["box_revision"])].append(error_row(row, projections))
    for (game, revision), records in reports.items():
        file = path / "games" / game / f"{revision}.json"
        if not file.is_file():
            atomic_bytes(file, _wire({"game_id": game, "box_revision": revision, "records": records}))
    patterns = recurring([row for records in reports.values() for row in records])
    summary = {"at": timestamp(utc_now() if now is None else now).isoformat(),
               "games": len(reports), "rows": sum(map(len, reports.values())), "recurring": patterns}
    atomic_bytes(path / "summary.json", _wire(summary))
    return summary
