"""Audit saved combinations against original conditions and their verified box revisions."""

import argparse
from collections import Counter, defaultdict
from datetime import date
import json
from math import ceil, floor, isclose, prod
from pathlib import Path
import sqlite3

from src.phase1.pipeline import rows
from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase2.config import ServiceSettings
from src.phase2.ledger import Ledger
from src.phase2.targets import OPERATORS
from src.phase4.analysis import AnalysisStore
from src.phase42.ledger import SlateLedger
from src.phase42.slate import SlateLeg, player_value
from src.phase44.audit import _finite, _paired_brier, _pregame, audit, classification_metrics
from src.phase45.shadow import ALGORITHM as OPPORTUNITY_ALGORITHM


SCORED_LEGS = {"won", "lost", "push"}


class ReadOnlySlate(SlateLedger):
    def _connect(self):
        connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection


def _identity(leg):
    return leg["leg_id"], timestamp(leg["tipoff_at"]).isoformat()


def _valid_capture(record, games):
    members = {raw["game_id"] for raw in record["legs"]}
    if not members or members != set(record["game_ids"]) or not members <= games.keys():
        return False
    created = timestamp(record["created_at"])
    last = timestamp(record["cutoff_at"])
    caps = [timestamp(record["lock_at"])]
    for raw in record["legs"]:
        game = games[raw["game_id"]]
        caps.append(timestamp(raw["tipoff_at"]))
        if game.get("actual_tipoff_at"):
            caps.append(timestamp(game["actual_tipoff_at"]))
        if timestamp(raw.get("data_cutoff") or last) > last or timestamp(raw.get("prediction_timestamp") or last) > created:
            return False
    return last <= created < min(caps)


def _group(records, key):
    result = defaultdict(list)
    for item in records:
        result[key(item)].append(item)
    return result


def grade_original_leg(raw, *, player=None, points=None, membership=None):
    """Use the saved result revision and line rather than the latest box or paper payout."""
    if raw.get("status") == "void" and (raw.get("source") == "schedule"
            or raw.get("reason") in {"canceled", "postponed", "rescheduled_to_another_game_day", "actual_tipoff_preceded_capture"}):
        return {"reference": "schedule_void", "expected_status": None, "verified": None}
    if not raw.get("revision"):
        return {"reference": "no_saved_revision", "expected_status": None, "verified": None}
    leg = SlateLeg.parse(raw)
    if leg.market_type == "player_prop":
        if not player or leg.team_id is not None and player.get("team_id") != leg.team_id:
            return {"reference": "box_unavailable", "expected_status": None, "verified": None}
        if player.get("played") is False:
            return {"reference": "verified_nonparticipation", "expected_status": "void", "verified": raw["status"] == "void"}
        if player.get("played") is not True and (player.get("minutes") or 0) <= 0:
            return {"reference": "participation_unavailable", "expected_status": None, "verified": None}
        value = player_value(leg.stat, player)
    else:
        if not membership or not points or set(points) != set(membership) or not all(_finite(v) for v in points.values()):
            return {"reference": "box_unavailable", "expected_status": None, "verified": None}
        if leg.market_type == "game_total":
            value = sum(points.values())
        else:
            selected = points.get(leg.team_id)
            if selected is None:
                return {"reference": "team_mismatch", "expected_status": None, "verified": False}
            value = selected if leg.market_type == "team_total" else selected - (sum(points.values()) - selected)
    if not _finite(value):
        return {"reference": "statistic_unavailable", "expected_status": None, "verified": None}
    line = -leg.threshold if leg.market_type == "spread" else leg.threshold
    push = leg.operator in {">", "<"} and leg.market_type != "moneyline" and value == line
    status = "won" if OPERATORS[leg.operator](value, line) else "push" if push else "lost"
    return {"reference": "verified_box_revision", "expected_status": status, "expected_value": float(value),
            "verified": raw["status"] == status and _finite(raw.get("actual_value")) and isclose(raw["actual_value"], value)}


def _official_boxes(view, combinations):
    keys = {(leg["game_id"], leg["revision"]) for rec in combinations for leg in rec["legs"]
            if leg.get("revision") and leg.get("source") == "official"}
    if not keys:
        return {}, {}, {}
    ids = {gid for gid, _ in keys}
    schedule = view.read("games")
    games = {game["game_id"]: (game["home_team_id"], game["away_team_id"])
             for game in rows(schedule.loc[schedule.game_id.isin(ids)])} if not schedule.empty else {}
    players, teams = {}, defaultdict(dict)
    for table, output in (("players", players), ("teams", teams)):
        frame = view.read(table)
        if frame.empty:
            continue
        for item in rows(frame.loc[frame.game_id.isin(ids)]):
            key = (item["game_id"], item["revision"])
            if key not in keys:
                continue
            if table == "players":
                output[(*key, item["player_id"])] = item
            else:
                output[key][item["team_id"]] = item["pts"]
    return players, teams, games


def _minutes(raw, player):
    expected = player.get("minutes_source") or player.get("projections", {}).get("minutes") or {}
    estimate = expected.get("expected", expected.get("mean"))
    return {"expected": estimate, "lower": expected.get("lower"), "upper": expected.get("upper"),
            "source": expected.get("source", "saved_empirical_distribution") if expected else None,
            "actual": raw.get("minutes"), "played": raw.get("played")}


def _expected_joint(grades):
    statuses = {grade["expected_status"] for grade in grades}
    if not statuses or None in statuses:
        return None, None
    if "lost" in statuses:
        return "lost", None if "void" in statuses else 0
    if "void" in statuses:
        return "void", None
    if "push" in statuses:
        return "push", 0
    return "won", 1


def _breakdown(combinations, view, analyses, games):
    players, teams, membership = _official_boxes(view, combinations)
    snapshots = {}
    result = []
    for record in combinations:
        audited = []
        for leg in record["legs"]:
            gid = leg["game_id"]
            key = gid, leg.get("revision")
            pid = leg.get("player_id")
            box = players.get((*key, pid), {})
            item = {name: leg.get(name) for name in (
                "leg_id", "game_id", "tipoff_at", "market_type", "player_id", "team_id", "stat", "threshold",
                "operator", "direction", "probability", "push_probability", "validation_status", "model_version",
                "availability", "availability_evidence", "data_cutoff", "prediction_timestamp", "historical_support",
                "status", "reason", "actual_value", "revision", "observed_at", "source")}
            item["grade"] = grade_original_leg(leg, player=box, points=teams.get(key), membership=membership.get(gid))
            if pid:
                snapshot = (record.get("input_snapshots") or {}).get(gid, {}).get("player_snapshot")
                if snapshot is not None and snapshot not in snapshots:
                    saved = analyses.get(snapshot)
                    snapshots[snapshot] = {row["player_id"]: row for row in saved["players"]} if saved else {}
                item["minutes"] = _minutes(box, snapshots.get(snapshot, {}).get(pid, {})) | {"snapshot": snapshot}
            audited.append(item)
        assessments = [item["grade"]["verified"] for item in audited]
        expected_state, expected_hit = _expected_joint([item["grade"] for item in audited])
        mismatch = expected_state is not None and (record["status"], record["joint_hit"]) != (expected_state, expected_hit)
        fixed = {"id": record["id"], "mode": record["mode"], "legs": audited,
                 "date": min(games[gid]["game_date"] for gid in record["game_ids"]),
                 "grade_assessment": "disagreement" if False in assessments or mismatch else
                 "all_legs_verified" if all(v is True for v in assessments) else "partly_unverified",
                 "recomputed_joint_status": expected_state, "recomputed_joint_hit": expected_hit}
        for field in ("game_ids", "scope", "market_group", "per_game", "input_snapshots", "created_at",
                      "cutoff_at", "lock_at", "status", "joint_hit", "probability", "independence", "model_version",
                      "validation_status", "simulation_samples"):
            fixed[field] = record.get(field)
        result.append(fixed)
    return result


def _marginal_metrics(legs):
    score = [leg | {"outcome": int(leg["status"] == "won")} for leg in legs if leg["status"] in SCORED_LEGS]
    return {"saved_conditions": len(legs), "status_counts": dict(Counter(leg["status"] for leg in legs)),
            "metrics": classification_metrics(score)}


def _region(leg):
    return (leg["market_type"], leg["stat"], leg["operator"], leg["threshold"],
            min(9, int(10 * leg["probability"])))


def _regional_comparison(selected, alternatives):
    """Balance the forecast pool on the chosen categories, lines and probability bands."""
    selected_groups = _group((leg for leg in selected if leg["status"] in SCORED_LEGS), _region)
    other_groups = _group((leg for leg in alternatives if leg["status"] in SCORED_LEGS), _region)
    sums = defaultdict(float)
    n = total = 0
    for key, items in selected_groups.items():
        total += len(items)
        if key not in other_groups:
            continue
        reference = _marginal_metrics(other_groups[key])["metrics"]
        chosen = _marginal_metrics(items)["metrics"]
        for field in ("brier", "mean_probability", "observed_probability_sample_rate"):
            sums[f"selected_{field}"] += len(items) * chosen[field]
            sums[f"comparator_{field}"] += len(items) * reference[field]
        n += len(items)
    return {"selected_covered": n, "selected_total": total, "effective_comparator_weight": n,
            "method": "weighted descriptive comparison by market, statistic, line, operator and 10-point probability band",
            "metrics": {name: amount / n for name, amount in sums.items()} if n else {}}


def _integer_event(game_id, player_id, stat, line, operator):
    if stat not in {"pts", "reb", "ast"} or operator not in {">", "<", ">=", "<="}:
        return None
    lower = floor(line) + 1 if operator in {">", "<="} else ceil(line)
    return (game_id, player_id, stat, lower), operator in {">", ">="}


def _same_events_production(combinations, officials):
    """Match integer-equivalent or complementary conditions to frozen probabilities."""
    available = {}
    for row in officials:
        if row["kind"] == "model" and row["evaluation_status"] == "evaluated" and _pregame(row):
            event = _integer_event(row["game_id"], row["player_id"], row["target"], row["threshold"], row["operator"])
            if event:
                key, upper = event
                available[key] = row, upper
    paired = {}
    for combination in combinations:
        for leg in combination["legs"]:
            if leg["market_type"] != "player_prop" or leg["status"] not in SCORED_LEGS:
                continue
            event = _integer_event(leg["game_id"], leg["player_id"], leg["stat"], leg["threshold"], leg["operator"])
            if event:
                key, upper = event
                if key in available:
                    row, reference_upper = available[key]
                    y = int(leg["status"] == "won")
                    reverse = upper != reference_upper
                    actual = 1 - row["outcome"] if reverse else row["outcome"]
                    if y == actual:
                        probability = 1 - row["probability"] if reverse else row["probability"]
                        target = {"outcome": y, "game_date": row["game_date"]}
                        paired.setdefault(_identity(leg), (target | {"probability": probability},
                                          target | {"probability": leg["probability"]},
                                          timestamp(leg["data_cutoff"]) == timestamp(row["cutoff_at"])))
    cases = list(paired.values())
    return {"matched_conditions": len(cases), "matched_identical_data_cutoffs": sum(same for _, _, same in cases),
            "source": "Exact integer event or its complement; scoring conditional on verified participation",
            "production": classification_metrics([row for row, _, _ in cases]),
            "shadow": classification_metrics([row for _, row, _ in cases]),
            "paired_shadow_minus_production_brier": _paired_brier((prod_, shadow) for prod_, shadow, _ in cases)}


def _marginal_selection(combos, individual):
    # Separate repeated occurrences from unique condition identities and retain the first lock.
    occurrences = [leg for record in combos for leg in record["legs"]]
    exposure = Counter(_identity(leg) for leg in occurrences)
    unique = {}
    for leg in occurrences:
        unique.setdefault(_identity(leg), leg)
    available = {}
    by_input = {}
    for rec in individual:
        if len(rec["legs"]) != 1:
            continue
        leg = rec["legs"][0]
        key = _identity(leg)
        available.setdefault(key, leg)
        by_input.setdefault((key, leg.get("data_cutoff"), leg.get("model_version")), leg)
    pair = []
    for key, leg in unique.items():
        match = by_input.get((key, leg.get("data_cutoff"), leg.get("model_version")))
        if match and match["status"] in SCORED_LEGS and leg["status"] == match["status"]:
            pair.append((match, leg))
    comparable = [available[key] for key in unique if key in available]
    absent = [row for key, row in available.items() if key not in unique]
    selected_groups = _group(unique.values(), lambda m: f'{m["market_type"]}:{m["stat"]}')
    available_groups = _group(available.values(), lambda m: f'{m["market_type"]}:{m["stat"]}')
    minute_conditions = [m for m in unique.values() if "minutes" in m and m["minutes"]["played"] is True
                         and _finite(m["minutes"]["actual"]) and _finite(m["minutes"]["expected"])]
    matched_minutes = list({(m["game_id"], m["player_id"], m["minutes"]["snapshot"]): m["minutes"]
                            for m in minute_conditions}.values())
    return {"selected_occurrences": _marginal_metrics(occurrences),
            "selected_unique_conditions": _marginal_metrics(list(unique.values())),
            "available_individual_conditions": _marginal_metrics(list(available.values())),
            "available_conditions_not_selected": _marginal_metrics(absent),
            "eligible_region_matched_selection_diagnostic": _regional_comparison(unique.values(), absent),
            "frequently_selected_unique_conditions": _marginal_metrics([unique[key] for key, n in exposure.items() if n >= 3]),
            "matched_condition_another_capture_allowed": len(comparable), "same_cutoff_and_model_scored_matches": len(pair),
            "different_probabilities_on_same_cutoff_matches": sum(
                not isclose(ref["probability"], observed["probability"], abs_tol=1e-12) for ref, observed in pair),
            "max_condition_reuse": max(exposure.values(), default=0),
            "category": {key: {"selected": _marginal_metrics(selected_groups.get(key, [])),
                              "all_available": _marginal_metrics(available_groups.get(key, []))}
                         for key in sorted(selected_groups.keys() | available_groups.keys())},
            "selected_minutes": {"unique_condition_pairs": len(minute_conditions), "unique_player_snapshots": len(matched_minutes),
                                 "mean_actual_minus_projected": sum(v["actual"] - v["expected"] for v in matched_minutes)
                                 / len(matched_minutes) if matched_minutes else None,
                                 "outside_saved_interval": sum(not v["lower"] <= v["actual"] <= v["upper"] for v in matched_minutes
                                                               if _finite(v["lower"]) and _finite(v["upper"]))}}


def _weight_equivalent(sizes):
    return sum(sizes) ** 2 / sum(n * n for n in sizes) if sizes else 0.0


def _overlap(records):
    # Merge connected selections using shared games. A common game is enough to
    # invalidate an independent-row interval even when player identities differ.
    groups = []
    for row in records:
        seen = set(row["game_ids"])
        existing = [(keys, n) for keys, n in groups if keys & seen]
        groups = [(keys, n) for keys, n in groups if not keys & seen]
        groups.append((seen.union(*(keys for keys, _ in existing)), 1 + sum(n for _, n in existing)))
    by_date = list(Counter(row["date"] for row in records).values())
    by_games = sorted((n for _, n in groups), reverse=True)
    return {"raw_count": len(records), "date_block_sizes": sorted(by_date, reverse=True),
            "connected_game_block_sizes": by_games, "date_size_effective_blocks": _weight_equivalent(by_date),
            "game_size_effective_blocks": _weight_equivalent(by_games),
            "estimator": "Kish weighting diagnostic under perfect within-block dependence; not measured effective sample size"}


def _comparative(records):
    score = [row for row in records if row["joint_hit"] in (0, 1)]
    model = [{"game_date": row["date"], "outcome": row["joint_hit"], "probability": row["probability"]} for row in score]
    products = [{"game_date": row["date"], "outcome": row["joint_hit"],
                 "probability": prod(leg["probability"] for leg in row["legs"])} for row in score]
    return {"selected": len(records), "scoreable": len(score), "outcomes": dict(Counter(row["status"] for row in records)),
            "matched_joint": classification_metrics(model), "matched_marginal_product": classification_metrics(products),
            "paired_product_minus_joint_brier": _paired_brier(zip(model, products, strict=True)),
            "saved_independence_disagreements": sum(not isclose(s["independence"], p["probability"], abs_tol=1e-10)
                                                     for s, p in zip(score, products, strict=True)
                                                     if _finite(s.get("independence"))),
            "overlap": _overlap(score)}


def _minutes_capture(ledger, start, end):
    snapshots = {}
    original = (row for row in ledger.predictions(since=start) if row["game_date"] <= end and row["kind"] == "model" and _pregame(row))
    for row in original:
        key = row["snapshot_id"], row["player_id"]
        if key not in snapshots:
            estimates = (row.get("context_features") or {}).get("phase3_projections", {}).get("regression:minutes", ())
            if minutes := next((candidate for candidate in estimates if candidate["role"] == "shadow"
                                and candidate.get("algorithm", "").startswith("phase44_")), None):
                snapshots[key] = row, minutes
    phases = {}
    for phase, entries in _group(snapshots.values(), lambda pair: "official" if pair[0]["official"] else pair[0]["stage"]).items():
        completed = [pair for pair in entries if pair[0]["evaluation_status"] == "evaluated"
                     and _finite((pair[0].get("actual") or {}).get("minutes"))]
        phases[phase] = {"player_snapshot_pairs": len(entries), "games": len({row["game_id"] for row, _ in entries}),
                         "snapshots": len({row["snapshot_id"] for row, _ in entries}), "scored": len(completed),
                         "versions": sorted({predict["version"] for _, predict in entries}),
                         "mean_absolute_error": sum(abs(row["actual"]["minutes"] - estimate["expected"])
                                                    for row, estimate in completed) / len(completed) if completed else None}
    return phases


def _snapshot_condition(row):
    return (row["snapshot_id"], row["game_id"], row["player_id"], row["target"], row["operator"],
            row["threshold"], timestamp(row["cutoff_at"]))


def _played_score(row):
    return (row["evaluation_status"] == "evaluated" and row.get("outcome") in (0, 1)
            and (row.get("actual") or {}).get("played") is True and _finite(row.get("probability")))


def _opportunity_capture(ledger, start, end):
    """Count each saved shadow version and compare exact same-snapshot official labels."""
    reference, candidates = defaultdict(list), {}
    for row in ledger.predictions(since=start):
        if row["game_date"] > end or not _pregame(row):
            continue
        if row["kind"] == "model":
            reference[_snapshot_condition(row)].append(row)
        elif row["kind"] == "shadow" and row.get("model_name") == OPPORTUNITY_ALGORITHM:
            candidates[(*_snapshot_condition(row), row["model_version"])] = row

    def measure(sample):
        matches, scored = 0, []
        for candidate in sample:
            variants = reference[_snapshot_condition(candidate)]
            if len(variants) != 1:
                continue
            matches += 1
            official = variants[0]
            if (_played_score(candidate) and _played_score(official) and candidate["outcome"] == official["outcome"]
                    and candidate.get("box_revision") == official.get("box_revision")):
                scored.append((official, candidate))
        return {"captured_conditions": len(sample), "games": len({row["game_id"] for row in sample}),
                "snapshots": len({row["snapshot_id"] for row in sample}),
                "played_scored": sum(_played_score(row) for row in sample),
                "status_counts": dict(Counter(row["evaluation_status"] for row in sample)),
                "matched_production_conditions": matches, "matched_played_scored": len(scored),
                "production_on_matched_rows": classification_metrics([before for before, _ in scored]),
                "opportunity_on_matched_rows": classification_metrics([after for _, after in scored]),
                "paired_opportunity_minus_production_brier": _paired_brier(scored)}

    stages = _group(candidates.values(), lambda row: "official" if row["official"] else row["stage"])
    return {stage: measure(sample) | {"by_version": {
                version: measure(group) | {"by_target": {target: measure(items) for target, items in _group(
                    group, lambda row: row["target"]).items()}}
                for version, group in _group(sample, lambda row: row["model_version"]).items()}}
            for stage, sample in stages.items()}


def report(settings, *, start, end=None):
    """Reproduce Phase 4.4 and add original-revision audit details without writing ledgers."""
    at = timestamp(utc_now())
    late = end or at.tz_convert(settings.phase1.timezone).date().isoformat()
    start, end = date.fromisoformat(start).isoformat(), date.fromisoformat(late).isoformat()
    baseline = audit(settings, start=start, end=end, now=at)
    root, env = settings.phase1.root, settings.environment
    games = {game["game_id"]: game for game in baseline["games"]}
    ledger = ReadOnlySlate(root, environment=env)
    forecasts = Ledger(root, environment=env)
    modes = defaultdict(dict)
    excluded = Counter()
    for record in sorted(ledger.records(), key=lambda item: (item["created_at"], item["id"])):
        if not set(record["game_ids"]) <= games.keys():
            continue
        if not _valid_capture(record, games):
            excluded["invalid_capture"] += 1
            continue
        identity = tuple(sorted(_identity(leg) for leg in record["legs"]))
        mode = modes[record["mode"]]
        if identity in mode:
            excluded["duplicate_expression"] += 1
        mode.setdefault(identity, record)
    combos = [*modes["shadow"].values(), *modes["paper"].values()]
    details = _breakdown(combos, ParquetStore(root).view(), AnalysisStore(root, env), games)
    groups = {}
    for label, field in (("length", lambda row: len(row["legs"])), ("scope", lambda row: row["scope"]),
                         ("market", lambda row: row["market_group"]), ("day", lambda row: row["date"])):
        groups[label] = {str(key): _comparative(sample) for key, sample in _group(details, field).items()}
    dependence = defaultdict(list)
    for row in details:
        tags = {game.get("dependence") for game in row.get("per_game") or ()} - {None}
        for tag in tags:
            dependence[tag].append(row)
    groups["dependence"] = {key: _comparative(sample) for key, sample in sorted(dependence.items())}
    return {"schema": "court-predict-phase45-operational-audit-1", "as_of": at.isoformat(), "start": start, "end": end,
            "phase44_matched_audit": baseline, "excluded": dict(excluded),
            "combined": _comparative(details), "breakdowns": groups,
            "marginal_selection": _marginal_selection(details, modes["individual"].values()),
            "matched_production_legs": _same_events_production(
                details, [row for row in forecasts.predictions(official_only=True, since=start) if row["game_date"] <= end]),
            "grade_checks": dict(Counter(item["grade_assessment"] for item in details)),
            "leg_grade_checks": dict(Counter(str(leg["grade"]["verified"]) for item in details for leg in item["legs"])),
            "gradient_minutes_capture": _minutes_capture(forecasts, start, end),
            "opportunity_capture": _opportunity_capture(forecasts, start, end),
            "combination_records": details}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--config", default="phase1.toml")
    parser.add_argument("--start", default="2026-12-10")
    parser.add_argument("--end")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = report(ServiceSettings.load(args.config, args.root), start=args.start, end=args.end)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        atomic_bytes(args.output, payload.encode())
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
