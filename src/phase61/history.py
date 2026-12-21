"""Read point-in-time AI choices and verified game results from their separate archive."""

from collections import Counter, defaultdict
from datetime import date
import json

from src.phase1.storage import timestamp
from src.phase5.comparison import _before_games, _grade_status, _prob, _same_contract, _scores, _verified_leg
from src.phase5.settlement import SCHEDULE_VOIDS


BINARY = {"won": 1, "lost": 0}
SETTLED = {*BINARY, "push", "void"}
STATUS_ORDER = ("won", "lost", "pending", "push", "void", "archive")


def _read(store, cutoff):
    return store._read(
        """SELECT a.id, a.created_at, a.request, a.publication,
                  json_extract(a.report, '$.model.digest') AS model_digest,
                  json_extract(a.report, '$.final_prediction.primary') AS main,
                  json_extract(a.report, '$.final_prediction.alternatives') AS alternatives,
                  (SELECT payload FROM research_grades
                   WHERE run_id=a.id AND evaluated_at<=?
                   ORDER BY sequence DESC LIMIT 1) AS grade
           FROM analyses a
           WHERE a.status='completed' AND a.updated_at<=?
             AND (a.publication IS NOT NULL OR json_type(a.report, '$.final_prediction')='object')
           ORDER BY a.created_at DESC,a.id DESC""", (cutoff, cutoff))


def _decode(raw, fallback):
    return json.loads(raw) if raw is not None else fallback


def _category(leg):
    return leg.get("stat") if leg.get("market_type") == "player_prop" else leg.get("market_type")


def _leg_result(leg, outcome, published):
    status = outcome.get("status")
    if status == "void" and outcome.get("reason") in SCHEDULE_VOIDS:
        return leg | {"status": status, "reason": outcome["reason"]}
    if status in SETTLED and _verified_leg(outcome, published):
        evidence = ("actual_value", "actual", "observed_at", "box_revision", "reason")
        return leg | {key: outcome[key] for key in evidence if key in outcome} | {"status": status}
    return leg | {"status": "pending", "reason": outcome.get("reason")}


def _verified_result(original, grade, published):
    reason = _grade_status(original, grade, published)
    raw_legs = grade["legs"] if grade and _same_contract(original, grade) else [{}] * len(original["legs"])
    legs = [_leg_result(leg, outcome, published) for leg, outcome in zip(original["legs"], raw_legs, strict=True)]
    states = {leg["status"] for leg in legs}
    status = "pending"
    if states <= SETTLED:
        proposed = next(value for value in ("void", "lost", "push", "won") if value in states)
        if proposed == (grade or {}).get("status") and (reason == proposed or proposed == "lost" and "push" in states):
            status = proposed
    return status, reason, legs, BINARY.get(reason)


def _record(row, request, publication, saved_grade, original, card, role, zone, *, published_at):
    identity = original["id"]
    grades = saved_grade.get("forecasts", ())
    key = original.get("key")
    match = next((value for value in grades if value.get("id") == identity and (not key or value.get("key") == key)), None)
    if published_at:
        status, status_detail, legs, exact = _verified_result(original, match, published_at)
    else:
        status, status_detail, exact = "archive", "archive", None
        legs = [leg | {"status": "pending"} for leg in original["legs"]]
    card = card or {}
    # A card can supply visual details. The registered contract supplies the probability and terms.
    comparison = card | original | {"legs": original["legs"]}
    if published_at and card and _same_contract(original, card):
        comparison["legs"] = [detail | leg for detail, leg in zip(card["legs"], original["legs"], strict=True)]
        legs = [detail | leg for detail, leg in zip(comparison["legs"], legs, strict=True)]
    game_ids = sorted({str(leg["game_id"]) for leg in legs if leg.get("game_id") is not None})
    source_games = publication.get("games") or {}
    context = {gid: value for gid, value in (saved_grade.get("game_context") or {}).items()
               if gid in game_ids and published_at and value.get("status") == "final"
               and _verified_leg(value, published_at)}
    detail = {"status": status, "legs": legs, "outcome": exact} if published_at else None
    return {
        "id": identity, "run_id": row["id"], "created_at": row["created_at"], "published_at": published_at,
        "day": timestamp(row["created_at"]).tz_convert(zone).date().isoformat(),
        "role": role, "kind": role, "mode": request.get("mode") or "unknown", "request": request,
        "model_digest": row["model_digest"], "model": request.get("model"),
        "title": comparison.get("title") or f"{len(legs)} conditions", "probability": original.get("probability"),
        "status": status, "status_detail": status_detail, "exact_outcome": exact, "legs": legs, "leg_count": len(legs),
        "categories": sorted({value for leg in legs if (value := _category(leg))}),
        "original": original, "combination": comparison, "grade": detail,
        "evaluated_at": saved_grade.get("evaluated_at") if match and published_at else None,
        "cutoff_at": original.get("cutoff_at"), "reasoning": comparison.get("summary"),
        "game_ids": game_ids, "games": {gid: source_games[gid] for gid in game_ids if gid in source_games},
        "game_context": context,
    }


def _records(store, cutoff, zone):
    for row in _read(store, cutoff):
        request = _decode(row["request"], {})
        publication = _decode(row["publication"], {}) or {}
        grade = _decode(row["grade"], {}) or {}
        main = _decode(row["main"], None)
        alternatives = _decode(row["alternatives"], []) or []
        displayed = {card["id"]: (role, card) for role, cards in (
            ("alternative", alternatives), ("primary", [main] if main else ())) for card in cards if card.get("id")}
        seen = set()
        for original in publication.get("forecasts", ()) if request.get("register") is not False else ():
            if len(original.get("legs") or ()) < 2:
                continue
            identity = original["id"]
            role, report_card = displayed.get(identity, (None, None))
            archived_role = original.get("selection_role")
            frozen_card = original.get("consolidated_prediction")
            if archived_role in {"primary", "alternative"}:
                role = archived_role
            elif not role and frozen_card and _same_contract(original, frozen_card):
                role = ("primary" if frozen_card.get("validated_combination") and not frozen_card.get("research_only")
                        else "alternative")
            # Other pregame candidates are retained in the existing comparison archive.
            if not role:
                continue
            published = publication["published_at"]
            if not _before_games(original, publication) or timestamp(published) > timestamp(cutoff):
                continue
            if not frozen_card and report_card and archived_role is None and not _same_contract(original, report_card):
                continue
            seen.add(identity)
            yield _record(row, request, publication, grade, original, frozen_card or report_card, role, zone,
                          published_at=published)
        # Preserve old displayed drafts and replayed reports separately from prospective outcomes.
        for identity, (role, card) in displayed.items():
            if identity not in seen and len(card.get("legs") or ()) > 1:
                yield _record(row, request, publication, {}, card, card, role, zone, published_at=None)


def _metric(rows):
    published = [row for row in rows if row["published_at"]]
    states = Counter(row["status"] for row in published)
    values = [(row["probability"], row["exact_outcome"]) for row in published
              if row["exact_outcome"] is not None and _prob(row["probability"])]
    original = [row["probability"] for row in published if _prob(row["probability"])]
    overall = _scores(values)
    used, independent = set(), []
    for row in sorted(published, key=lambda item: (item["published_at"], item["role"] != "primary", item["run_id"], item["id"])):
        if row["exact_outcome"] is not None and _prob(row["probability"]) and row["game_ids"] and not used.intersection(row["game_ids"]):
            used.update(row["game_ids"])
            independent.append((row["probability"], row["exact_outcome"]))
    all_probability = sum(original) / len(original) if original else None
    return overall | {
        "published": len(published), "settled": sum(states[state] for state in SETTLED),
        "won": states["won"], "lost": states["lost"], "pending": states["pending"],
        "push": states["push"], "void": states["void"], "archive": len(rows) - len(published),
        "wins": states["won"], "losses": states["lost"], "scored": overall["n"], "success_rate": overall["rate"],
        "mean_published_probability": all_probability, "average_probability": all_probability,
        "independent": _scores(independent),
    }


def _leg_metrics(rows):
    events = {}
    for row in sorted(rows, key=lambda item: (item["published_at"] or "", item["role"] != "primary", item["run_id"], item["id"])):
        if not row["published_at"]:
            continue
        for leg in row["legs"]:
            if leg["status"] in BINARY and leg.get("leg_id"):
                events.setdefault(leg["leg_id"], leg)
    grouped = defaultdict(list)
    for leg in events.values():
        grouped[_category(leg)].append(leg)

    def report(legs):
        count = len(legs)
        wins = sum(leg["status"] == "won" for leg in legs)
        probabilities = [(leg["probability"], BINARY[leg["status"]]) for leg in legs if _prob(leg.get("probability"))]
        return {"n": count, "won": wins, "lost": count - wins, "rate": wins / count if count else None,
                "calibration": _scores(probabilities)}

    return report(events.values()), {key: report(legs) for key, legs in sorted(grouped.items()) if key}


def summarize_records(rows):
    """Summarize an already-read collection, including filtered or per-role cohorts."""
    rows = list(rows)
    days, by_mode, by_role = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        days[row["day"]].append(row)
        by_mode[row["mode"]].append(row)
        by_role[row["role"]].append(row)
    legs, standings = _leg_metrics(rows)
    return {"summary": _metric(rows) | {"leg_accuracy": legs},
            "timeline": [{"date": day} | _metric(items) for day, items in sorted(days.items())],
            "categories": standings, "modes": {key: _metric(items) for key, items in sorted(by_mode.items())},
            "roles": {key: _metric(items) for key, items in sorted(by_role.items())}}


def prediction_history(store, *, zone="America/Chicago", as_of=None, start=None, end=None, statuses=(),
                       leg_counts=(), categories=(), modes=(), roles=(), models=()):
    """List all saved cards and read their scores as known by the selected clock."""
    cutoff = timestamp(store.now() if as_of is None else as_of).isoformat(timespec="microseconds")
    since = date.fromisoformat(str(start)).isoformat() if start else None
    until = date.fromisoformat(str(end)).isoformat() if end else None
    rows = sorted(_records(store, cutoff, zone), key=lambda row: (row["day"], row["published_at"] or row["created_at"],
                                                                  row["role"] == "primary", row["id"]), reverse=True)
    filters = {
        "statuses": STATUS_ORDER,
        "leg_counts": sorted({row["leg_count"] for row in rows}),
        "categories": sorted({category for row in rows for category in row["categories"]}),
        "modes": sorted({row["mode"] for row in rows}),
        "roles": ("primary", "alternative"),
        "models": sorted({row["model"] for row in rows if row["model"]}),
    }
    rows = [row for row in rows if (not since or row["day"] >= since) and (not until or row["day"] <= until)
            and (not statuses or row["status"] in statuses) and (not leg_counts or row["leg_count"] in leg_counts)
            and (not categories or any(group in categories for group in row["categories"]))
            and (not modes or row["mode"] in modes) and (not roles or row["role"] in roles)
            and (not models or row["model"] in models)]
    return {"as_of": cutoff, "records": rows, "filters": filters} | summarize_records(rows)
