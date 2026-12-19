"""Chronological, overlap-aware diagnostics for AI paper combination calibration."""
from collections import defaultdict
from math import exp, log

from src.phase1.storage import timestamp
from src.phase3.deployment import paired_day_bootstrap


def _score(rows):
    if not rows:
        return {"n": 0, "brier": None, "log_loss": None, "mean_probability": None, "success_rate": None}
    n = len(rows)
    return {"n": n, "brier": sum((p - y) ** 2 for p, y in rows) / n,
            "log_loss": -sum(log(max(1e-9, p if y else 1 - p)) for p, y in rows) / n,
            "mean_probability": sum(p for p, _ in rows) / n, "success_rate": sum(y for _, y in rows) / n}


def _logit(probability):
    bounded = min(1 - 1e-6, max(1e-6, probability))
    return log(bounded / (1 - bounded))


def _shift(p, intercept):
    return 1 / (1 + exp(-(_logit(p) + intercept)))


def _smoothing(prior):
    """Fit only a strongly regularized intercept, leaving ranking fixed."""
    intercept = 0.0
    # The Newton update solves one penalized scalar score equation.
    for _ in range(10):
        expected = [_shift(p, intercept) for p, _ in prior]
        residual = sum(y - prediction for (_, y), prediction in zip(prior, expected, strict=True)) - 12 * intercept
        curvature = 12 + sum(p * (1 - p) for p in expected)
        update = residual / curvature
        intercept += update
        if abs(update) < 1e-8:
            break
    return intercept


def analyze_archive(audit):
    """Try an intercept shadow using outcomes actually available before each forecast."""
    unique = {}
    for session in audit.get("sessions", ()):
        for case in session["combinations"]:
            if case["status"] not in {"won", "lost"} or case.get("display_matches_publication") is False:
                continue
            original, grade = case.get("original") or {}, case.get("grade") or {}
            p, terms = original.get("probability"), original.get("legs") or []
            source_at = max((timestamp(row["observed_at"]) for row in grade.get("legs", ()) if row.get("observed_at")),
                            default=None)
            if (not terms or not isinstance(p, (float, int)) or not 0 <= p <= 1 or not case.get("published_at")
                    or not case.get("evaluated_at") or source_at is None):
                continue
            opened = timestamp(case["published_at"])
            known = max(source_at, timestamp(case["evaluated_at"]))
            games = frozenset(str(row["game_id"]) for row in terms)
            if not games or not case.get("game_days") or opened >= known:
                continue
            signature = tuple(sorted((str(row.get("game_id")), str(row.get("leg_id") or
                                     (row.get("market_type"), row.get("player_id"), row.get("team_id"),
                                      row.get("stat"), row.get("threshold"), row.get("operator")))) for row in terms))
            item = {"p": float(p), "y": int(case["status"] == "won"), "opened": opened, "known": known,
                    "days": set(case["game_days"]), "games": games, "id": case["id"]}
            if signature not in unique or opened < unique[signature]["opened"]:
                unique[signature] = item
    cases = sorted(unique.values(), key=lambda item: (item["opened"], item["id"]))
    bands = defaultdict(list)
    for item in cases:
        bands[min(4, int(item["p"] * 5))].append((item["p"], item["y"]))
    day_groups = []
    for item in cases:
        overlap = [group for group in day_groups if group & item["days"]]
        day_groups = [group for group in day_groups if group not in overlap] + [set().union(item["days"], *overlap)]
    by_day = {day: min(group) for group in day_groups for day in group}
    results = []
    for item in cases:
        prior = [row for row in cases if row["known"] < item["opened"] and not (row["games"] & item["games"])]
        if len(prior) < 6 or len({by_day[min(row["days"])] for row in prior}) < 2:
            continue
        intercept = _smoothing([(row["p"], row["y"]) for row in prior])
        results.append({"id": item["id"], "day_group": by_day[min(item["days"])], "fit_rows": len(prior),
                        "original": item["p"], "calibration_shadow": _shift(item["p"], intercept),
                        "actual": item["y"]})
    original = _score([(item["original"], item["actual"]) for item in results])
    calibrated = _score([(item["calibration_shadow"], item["actual"]) for item in results])
    gains = [(item["original"] - item["actual"]) ** 2 - (item["calibration_shadow"] - item["actual"]) ** 2 for item in results]
    groups = [item["day_group"] for item in results]
    interval = paired_day_bootstrap(groups, gains) if len(set(groups)) >= 2 else None
    return {"schema": "phase53-paper-calibration-v1", "as_of": audit.get("as_of"),
            "archive": _score([(item["p"], item["y"]) for item in cases]),
            "archive_overlap_groups": len(day_groups),
            "bands": {f'{band * 20}–{(band + 1) * 20}%': _score(samples) for band, samples in sorted(bands.items())},
            "matched_shadow": {"original": original, "intercept": calibrated, "game_day_groups": len(set(groups)),
                               "brier_improvement_interval": interval, "evaluations": results},
            "status": "diagnostic_only", "published_probability_changes": 0}
