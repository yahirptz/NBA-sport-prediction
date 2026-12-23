"""Compare archived joint forecasts with independence and chronological dependence shrinkage."""
import argparse
from collections import Counter, defaultdict
from math import isfinite, prod
from numbers import Real
from pathlib import Path

from src.phase1.storage import timestamp, utc_now
from src.phase2.config import ServiceSettings
from src.phase3.jobs import write_json
from src.phase42.ledger import SlateLedger
from src.phase44.audit import _paired_brier, classification_metrics
from src.phase5.comparison import _blocks
from src.phase5.store import AnalysisStore
from src.phase61.history import prediction_history


MIN_FIT = 24
MIN_DATE_GROUPS = 5


def _scope(legs):
    counts = Counter(str(leg["game_id"]) for leg in legs)
    if len(counts) > 1:
        return "cross_game" if max(counts.values()) == 1 else "mixed_same_and_cross_game"
    players = {leg["player_id"] for leg in legs if leg.get("player_id")}
    teams = {leg["team_id"] for leg in legs if leg.get("team_id")}
    if not all(leg.get("player_id") for leg in legs):
        return "shared_game_environment"
    if len(players) == 1:
        return "same_player"
    if len(teams) == 1:
        return "teammates"
    return "opponents" if len(teams) > 1 else "shared_game_environment"


def _prob(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and 0 <= value <= 1


def _case(row, zone, at, *, ai=False):
    opened = row.get("published_at" if ai else "created_at")
    legs = row.get("legs") or ()
    probability = row.get("probability")
    if len(legs) < 2 or not opened or not _prob(probability):
        return None
    if any(leg.get("status") not in {"won", "lost"} or not leg.get("observed_at") or not leg.get("tipoff_at")
           or not leg.get("leg_id") or not _prob(leg.get("probability")) for leg in legs):
        return None
    if not ai and any(leg.get("source") != "official" for leg in legs):
        return None
    if ai and not row.get("evaluated_at"):
        return None
    outcomes = {leg["status"] for leg in legs}
    outcome = int(outcomes == {"won"})
    if row.get("exact_outcome" if ai else "joint_hit") != outcome:
        return None
    opened = timestamp(opened)
    scheduled = [timestamp(leg["tipoff_at"]) for leg in legs]
    tipoffs = set(scheduled)
    verified = [timestamp(leg["observed_at"]) for leg in legs]
    known = max([*verified, timestamp(row["evaluated_at"])] if ai else verified)
    if opened >= min(tipoffs) or any(value < tip for value, tip in zip(verified, scheduled, strict=True)) or known > at:
        return None
    if row.get("cutoff_at") and timestamp(row["cutoff_at"]) > opened:
        return None
    return {"key": tuple(sorted((leg["leg_id"], timestamp(leg["tipoff_at"]).isoformat()) for leg in legs)),
            "games": {str(leg["game_id"]) for leg in legs}, "game_days": {value.tz_convert(zone).date() for value in tipoffs},
            "opened": opened, "known": known, "original": float(probability), "outcome": outcome,
            "independent": prod(leg["probability"] for leg in legs), "scope": _scope(legs)}


def _earliest(records):
    unique = {}
    for row in sorted(records, key=lambda case: case["opened"]):
        unique.setdefault(row["key"], row)
    return list(unique.values())


def _metrics(records, field):
    return classification_metrics([{"outcome": row["outcome"], "probability": row[field]} for row in records])


def _delta(records, baseline, contender):
    days = _blocks(records)
    pairs = [({"outcome": row["outcome"], "probability": row[baseline], "game_date": days[min(row["game_days"])]},
              {"probability": row[contender]}) for row in records]
    return _paired_brier(pairs)


def _prior(records, case, zone):
    anchor = case["opened"].tz_convert(zone).date()
    return [row for row in records if (row["scope"] == case["scope"] and row["known"] < case["opened"]
                                      and max(row["game_days"]) < anchor and not row["games"] & case["games"])]


def _weight(prior):
    # Fit one scalar per dependence group. Normalize overlapping dates and regularize toward the saved estimate.
    blocks = _blocks(prior)
    group_sizes = Counter(blocks[min(row["game_days"])] for row in prior)
    numerator, denominator = .025, .025
    for row in prior:
        difference = row["original"] - row["independent"]
        share = 1 / group_sizes[blocks[min(row["game_days"])]]
        numerator += share * (row["outcome"] - row["independent"]) * difference
        denominator += share * difference ** 2
    return min(1.0, max(0.0, numerator / denominator))


def compare(records, zone, *, minimum=MIN_FIT, groups=MIN_DATE_GROUPS):
    rows = _earliest(records)
    contexts = defaultdict(list)
    matched = []
    for row in rows:
        contexts[row["scope"]].append(row)
        fitting = _prior(rows, row, zone)
        days = _blocks(fitting)
        if len(fitting) >= minimum and len(set(days.values())) >= groups:
            weight = _weight(fitting)
            matched.append(row | {"shrunk": weight * row["original"] + (1 - weight) * row["independent"]})
    original = _metrics(rows, "original")
    independent = _metrics(rows, "independent")
    return {"saved_scoreable_rows": len(records), "original": original, "independence": independent,
            "independence_minus_original": _delta(rows, "original", "independent"),
            "by_scope": {scope: {"original": _metrics(items, "original"), "independence": _metrics(items, "independent"),
                                 "independence_minus_original": _delta(items, "original", "independent")}
                         for scope, items in sorted(contexts.items())},
            "chronological_shrinkage": {"original": _metrics(matched, "original"), "shrunk": _metrics(matched, "shrunk"),
                                        "independence": _metrics(matched, "independent"),
                                        "shrunk_minus_original": _delta(matched, "original", "shrunk"),
                                        "minimum_prior_cases": minimum, "minimum_prior_date_groups": groups}}


def audit(settings, *, now=None):
    at = timestamp(now or utc_now())
    root, env, zone = settings.phase1.root, settings.environment, settings.phase1.timezone
    slate = SlateLedger(root, environment=env)
    sources = {f"statistical_{mode}": slate.records(mode=mode) for mode in ("shadow", "paper")}
    ai = prediction_history(AnalysisStore(root, environment=env), zone=zone, as_of=at)["records"]
    sources["ai_published"] = ai
    return {"schema": "phase62-joint-evidence-1", "evaluated_at": at.isoformat(), "external_requests": 0,
            "candidate_publications": 0, "status": "research_only",
            "feeds": {source: compare([accepted for row in rows if (accepted := _case(row, zone, at, ai=source == "ai_published"))], zone)
                      for source, rows in sources.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit(ServiceSettings.load(args.config, args.root)))


if __name__ == "__main__":
    main()
