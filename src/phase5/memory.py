"""Scoped, revisioned analyst memory built from verified research receipts."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite

from src.phase1.storage import timestamp
from src.phase2.ledger import _json

ROLE_IDS = ("statistical", "offensive", "defensive", "injury_rotation", "matchup", "correlation", "memory", "skeptic", "head")
MEMORY_KINDS = {"individual_memory", "collective_memory"}
MAX_CANDIDATE_MEMORIES = 5
SEARCH_LIMIT = 96
SUMMARY_LIMIT = 2400
MEMORY_MODES = {"none", "individual", "shared", "combined", "counterexamples"}
RELIABILITY_LEVELS = (
    "unverified_hypothesis", "single_observed_example", "repeated_descriptive_pattern",
    "historically_supported_predictive_finding", "prospectively_supported_predictive_finding",
    "contradicted_or_outdated_finding",
)
_RELIABILITY_WEIGHT = dict(zip(RELIABILITY_LEVELS, (0, 1, 4, 6, 8, 0), strict=True))
TOPIC_ROLES = {
    "minutes": {"statistical", "offensive", "injury_rotation"},
    "pts": {"statistical", "offensive", "defensive", "matchup"},
    "reb": {"statistical", "offensive", "defensive", "matchup"},
    "ast": {"statistical", "offensive", "defensive", "matchup"},
    "total": {"statistical", "offensive", "defensive", "correlation"},
    "margin": {"statistical", "defensive", "matchup", "correlation"},
}
SHARED_SOURCE_KINDS = {"reviewed_historical_pattern", "observed_review", "verified_prior_evaluation"}
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS analyst_memory (
           id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES analyses(id),
           created_at TEXT NOT NULL, agent_id TEXT NOT NULL, kind TEXT NOT NULL,
           locator TEXT, payload TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS analyst_memory_run ON analyst_memory(run_id, id)",
    """CREATE TABLE IF NOT EXISTS analyst_memory_tags (
           memory_id TEXT NOT NULL REFERENCES analyst_memory(id), tag TEXT NOT NULL,
           created_at TEXT NOT NULL, PRIMARY KEY(memory_id, tag))""",
    "CREATE INDEX IF NOT EXISTS analyst_memory_tag ON analyst_memory_tags(tag, created_at DESC)",
    """CREATE TABLE IF NOT EXISTS analyst_memory_reviews (
           sequence INTEGER PRIMARY KEY, memory_id TEXT NOT NULL REFERENCES analyst_memory(id),
           revision TEXT NOT NULL, reviewed_at TEXT NOT NULL, payload TEXT NOT NULL,
           UNIQUE(memory_id, revision))""",
    """CREATE INDEX IF NOT EXISTS analyst_memory_review
       ON analyst_memory_reviews(memory_id, reviewed_at DESC, sequence DESC)""",
    """CREATE TABLE IF NOT EXISTS analyst_memory_index (
           run_id TEXT PRIMARY KEY REFERENCES analyses(id), indexed_at TEXT NOT NULL,
           latest_grade_sequence INTEGER NOT NULL DEFAULT 0)""",
)
LATEST_REVIEW = """(SELECT r.payload FROM analyst_memory_reviews r
                     WHERE r.memory_id=m.id AND r.reviewed_at <= ?
                     ORDER BY r.reviewed_at DESC,r.sequence DESC LIMIT 1)"""


def _stamp(value):
    return timestamp(value).isoformat(timespec="microseconds")


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _objects(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, (list, tuple)) else []


def _identifier(*parts):
    return sha256(_json(parts, canonical=True).encode()).hexdigest()[:32]


def _exists(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='analyst_memory'").fetchone() is not None


def _initialize(db):
    for statement in SCHEMA:
        db.execute(statement)


def _mark_indexed(db, run_id, at):
    db.execute("INSERT OR IGNORE INTO analyst_memory_index(run_id,indexed_at) VALUES(?,?)", (run_id, at))


def _tags(legs, games, *, stat=None):
    tags = {f"stat:{stat}"} if stat else set()
    for leg in legs:
        game = _mapping(games.get(str(leg.get("game_id"))))
        if leg.get("player_id") is not None:
            tags.add(f"player:{leg['player_id']}")
        if leg.get("team_id") is not None:
            tags.add(f"team:{leg['team_id']}")
            teams = {game.get("home_team_id"), game.get("away_team_id")} - {None, leg["team_id"]}
            tags.update(f"opponent:{team}" for team in teams)
        if leg.get("stat"):
            tags.add(f"stat:{leg['stat']}")
            line = leg.get("threshold")
            if isinstance(line, (int, float)) and not isinstance(line, bool) and isfinite(line) and leg.get("operator"):
                tags.add(f"threshold:{leg['stat']}:{leg['operator']}:{line:g}")
        for key in ("role", "availability", "coach_id", "season"):
            if leg.get(key):
                tags.add(f"{key}:{leg[key]}")
    return tags | ({"kind:joint"} if len(legs) > 1 else set())


def _context(candidate, legs, games):
    details = {(str(row.get("game_id")), row.get("player_id"), row.get("stat")): row
               for row in _objects(candidate.get("condition_details"))}
    conditions = []
    for leg in legs:
        game_id = str(leg.get("game_id"))
        game = _mapping(games.get(game_id))
        detail = details.get((game_id, leg.get("player_id"), leg.get("stat")), {})
        team = leg.get("team_id")
        side = next((side for side in ("away", "home") if team and team == game.get(f"{side}_team_id")), None)
        opponent = "home" if side == "away" else "away" if side else None
        pregame = _mapping(game.get("pregame"))
        player = leg.get("player_id")
        lineup = next((row for row in _objects(pregame.get("pregame_lineup"))
                       if player is not None and row.get("player_id") == player), {})
        injuries = [row for row in _objects(pregame.get("injuries")) if team and row.get("team_id") == team]
        absence = sorted({row["player_id"] for row in injuries if row.get("player_id") is not None
                          and row["player_id"] != player and row.get("availability") in {"out", "confirmed_unavailable"}})
        own_status = next((row.get("availability") for row in injuries if player is not None and row.get("player_id") == player), None)
        projected = _mapping(detail.get("minutes")).get("expected")
        condition = {key: value for key in ("game_id", "player_id", "team_id", "stat", "threshold", "operator", "model_version")
                     if (value := leg.get(key)) is not None}
        condition.update({key: value for key, value in {
            "role": detail.get("role") or leg.get("role") or lineup.get("role"),
            "availability": detail.get("availability") or leg.get("availability") or own_status,
            "teammates_out": absence if injuries else None,
            "coach_id": game.get(f"{side}_coach_id") if side else None,
            "opponent_id": game.get(f"{opponent}_team_id") if opponent else None,
            "season": game.get("season"), "projected_minutes": projected,
            "model_version": detail.get("model_version") or leg.get("model_version"),
        }.items() if value is not None})
        conditions.append(condition)
    return conditions


def _samples(refs):
    for ref in refs:
        data = _mapping(ref.get("value"))
        for key in ("sample_size", "scored", "rows", "n", "games"):
            count = data.get(key)
            if type(count) is int and count > 0:
                return count
    return None


def _game_dates(legs, games, timezone):
    dates = {}
    for game_id in {str(leg.get("game_id")) for leg in legs}:
        game = _mapping(games.get(game_id))
        if game.get("tipoff_at"):
            try:
                dates[game_id] = timestamp(game["tipoff_at"]).tz_convert(timezone).date().isoformat()
            except (TypeError, ValueError, KeyError):
                continue
    return dates


def _measurement_scope(row):
    return tuple(row.get(key) for key in ("game_id", "subject", "player_id", "team_id",
                                         "metric", "evidence_kind", "expected")) + (tuple(row.get("interval") or ()),)


def _evidence_key(ref):
    proof = _mapping(ref.get("provenance"))
    return next((proof[key] for key in ("pattern_id", "prediction_id", "original_claim_id", "report_id")
                 if proof.get(key)), (ref.get("label"), ref.get("text")))


def _registered(publication):
    forecasts = {row["id"]: row for row in _objects(publication.get("forecasts")) if row.get("id") and row.get("key")}
    expectations = [row for row in _objects(publication.get("expectations")) if row.get("key")]
    by_scope = {_measurement_scope(row): row for row in expectations}
    evidence = {evidence_id: row for row in expectations
                for evidence_id in row.get("evidence_refs", ()) if isinstance(evidence_id, str)}
    for receipt in _objects(publication.get("excluded")):
        if receipt.get("section") == "expectations" and receipt.get("reason") == "duplicate_scope":
            original = _mapping(receipt.get("original"))
            # Reuse a receipt only when its original value, interval, subject and scope match exactly.
            retained = by_scope.get(_measurement_scope(original))
            if retained:
                evidence.update({ref: retained for ref in original.get("evidence_refs", ()) if isinstance(ref, str)})
    return forecasts, evidence


def _origin(candidate, role, row, at, run_id, model, dates, source, context=()):
    refs = [{key: ref.get(key) for key in ("id", "label", "tool", "text", "value", "kind", "provenance", "source")}
            for ref in source]
    return {
        "source_run_id": run_id, "analysis_at": at, "agent_id": role, "candidate_id": candidate["id"],
        "condition": candidate.get("title") or candidate["id"], "claim": row,
        "supporting_evidence": refs, "evidence_ids": [ref["id"] for ref in refs],
        "model_version": next((item["provenance"].get("model_version") for item in reversed(refs)
                               if _mapping(item.get("provenance")).get("model_version")),
                              candidate.get("model_version") or _mapping(candidate.get("provenance")).get("model_version")),
        "language_model": model.get("name") or model.get("model"), "language_model_digest": model.get("digest"),
        "game_dates": dates, "context": list(context), "sample_size": _samples(refs),
        "observed": None, "counterexamples": [], "last_reviewed_at": at,
    }


def _entry(db, unit, *, kind, locator=None, tags=()):
    identity = _identifier(unit["source_run_id"], unit["agent_id"], unit["candidate_id"], kind, unit["evidence_ids"],
                           unit.get("assessment"), unit.get("discussion", {}).get("id"))
    unit = unit | {"memory_id": identity, "kind": kind}
    inserted = db.execute("""INSERT OR IGNORE INTO analyst_memory(id,run_id,created_at,agent_id,kind,locator,payload)
                              VALUES(?,?,?,?,?,?,?)""",
                          (identity, unit["source_run_id"], unit["analysis_at"], unit["agent_id"], kind, locator,
                           _json(unit, canonical=True))).rowcount
    if inserted:
        db.executemany("INSERT INTO analyst_memory_tags VALUES(?,?,?)",
                       ((identity, tag, unit["analysis_at"]) for tag in sorted(tags)))
    return inserted


def archive_memory(db, run_id, at, report, publication):
    """Archive scoped findings in the same transaction as the research report."""
    report = _mapping(report)
    analysis = _mapping(report.get("analysis"))
    snapshot = _mapping(report.get("snapshot"))
    evidence = _mapping(snapshot.get("evidence"))
    games = {str(game["game_id"]): game for game in _objects(snapshot.get("games")) if game.get("game_id")}
    candidates = {item["id"]: item for item in _objects(snapshot.get("candidates")) if isinstance(item.get("id"), str)}
    if not candidates or not evidence:
        return 0
    analysts = _mapping(analysis.get("analysts"))
    if not analysts:
        return 0
    _initialize(db)
    _mark_indexed(db, run_id, at)
    model = _mapping(report.get("model"))
    forecast_lookup, measured = _registered(_mapping(publication))
    zone = snapshot.get("timezone", "America/Chicago")
    saved = 0

    def sources(candidate, identifiers):
        allowed = set(candidate.get("evidence_ids", ()))
        return [item for ref in dict.fromkeys(identifiers)
                if ref in allowed and (item := _mapping(evidence.get(ref))) and item.get("id") == ref
                and item.get("candidate_id") == candidate["id"] and item.get("kind") not in MEMORY_KINDS]

    for role in ROLE_IDS:
        result = _mapping(analysts.get(role))
        per_condition = defaultdict(set)
        for claim in _objects(result.get("verified_claims")):
            if claim.get("position") not in {"supporting", "contradicting"}:
                continue
            cid, eid = claim.get("candidate_id"), claim.get("evidence_id")
            candidate = candidates.get(cid)
            if candidate is None or not (refs := sources(candidate, (eid,))):
                continue
            ref = refs[0]
            if ref.get("roles") and role not in ref["roles"] and role != "head":
                continue
            per_condition[cid].add(eid)
            case = _mapping(_mapping(candidate.get("settlement")).get("forecast"))
            legs = _context(candidate, _objects(case.get("legs") or candidate.get("legs")), games)
            dates = _game_dates(legs, games, zone)
            original = _origin(candidate, role, ref.get("text") or ref.get("label"), at, run_id, model, dates, refs, legs)
            measurement = measured.get(eid)
            if measurement:
                game_id = measurement["game_id"]
                item = original | {"position": claim["position"], "metric": measurement.get("metric"),
                                   "measurement": {key: measurement.get(key) for key in ("subject", "game_id", "player_id", "team_id",
                                                                                         "expected", "interval", "metric")},
                                   "evaluation_status": "pending", "reliability": "awaiting_verified_measurement"}
                exact_legs = [leg for leg in legs if leg.get("game_id") == game_id and
                              (measurement.get("player_id") is None or leg.get("player_id") == measurement["player_id"])]
                item["game_dates"] = _game_dates(exact_legs, games, zone)
                item["context"] = exact_legs
                saved += _entry(db, item, kind="measurable_projection", locator=measurement["key"],
                                tags=_tags(exact_legs, games, stat=measurement.get("metric")))
            elif ((ref.get("tool") in {"joint_simulation", "model_forecasts"} and
                   ref.get("label") == "Saved statistical probability") and
                  (forecast := forecast_lookup.get(case.get("id")) or forecast_lookup.get(cid))):
                item = original | {"position": claim["position"], "estimated_probability": forecast.get("probability"),
                                   "evaluation_status": "pending", "reliability": "awaiting_verified_forecast_result"}
                saved += _entry(db, item, kind="forecast_outcome_context", locator=forecast["key"],
                                tags=_tags(legs, games))
            elif ref.get("kind") in SHARED_SOURCE_KINDS or ref.get("label") == "Exact model calibration":
                item = original | {"position": claim["position"], "evaluation_status": "source_verified",
                                   "reliability": "source_archive_evaluation", "observed": ref.get("value")}
                saved += _entry(db, item, kind="shared_source_evidence", tags=_tags(legs, games))
            else:
                descriptive = (ref.get("label") != "Saved statistical probability" and
                               ref.get("kind") not in {"statistical_projection", "experimental", "shadow", "model_estimate"})
                item = original | {"position": claim["position"], "evaluation_status": "context_only",
                                   "reliability": "source_verified_context" if descriptive else "untested_projection"}
                saved += _entry(db, item, kind="historical_context", tags=_tags(legs, games))
        for condition in _objects(result.get("conditions")):
            cid = condition.get("candidate_id")
            candidate = candidates.get(cid)
            conclusion = condition.get("conclusion")
            if candidate is None or not isinstance(conclusion, str) or not conclusion.strip():
                continue
            ids = (*condition.get("supporting", ()), *condition.get("contradicting", ()))
            if not (refs := sources(candidate, [ref for ref in ids if ref in per_condition[cid]])):
                continue
            legs = _context(candidate, _objects(candidate.get("legs")), games)
            item = _origin(candidate, role, conclusion, at, run_id, model, _game_dates(legs, games, zone), refs, legs)
            item |= {"assessment": condition.get("assessment"), "evaluation_status": "hypothesis",
                     "reliability": "conclusion_not_independently_measured"}
            saved += _entry(db, item, kind="qualitative_hypothesis", tags=_tags(legs, games))

    messages = {row["id"]: row for row in _objects(analysis.get("discussion")) if row.get("id")}
    for disagreement in _objects(analysis.get("disagreements")):
        if disagreement.get("status") != "resolved":
            continue
        resolution = messages.get(disagreement.get("resolution_id"), {})
        candidate = candidates.get(disagreement.get("candidate_id"))
        role = resolution.get("agent_id")
        finding = resolution.get("finding")
        if candidate is None or role not in ROLE_IDS or resolution.get("verified") is not True or not finding:
            continue
        if not (refs := sources(candidate, resolution.get("evidence_ids", ()))):
            continue
        legs = _context(candidate, _objects(candidate.get("legs")), games)
        item = _origin(candidate, role, finding, at, run_id, model, _game_dates(legs, games, zone), refs, legs)
        item |= {"discussion": disagreement, "evaluation_status": "discussion_resolved",
                 "reliability": "verified_resolution_not_independent_outcome"}
        saved += _entry(db, item, kind="resolved_discussion", tags=_tags(legs, games))
    return saved


def _measure_review(row):
    review = {key: row.get(key) for key in ("expected", "actual", "actual_minus_expected", "interval",
                                           "within_saved_interval", "metric", "game_id", "player_id", "team_id",
                                           "box_revision", "observed_at", "opportunity_batch", "reason")}
    return review, row.get("status") == "verified" and row.get("within_saved_interval") is False


def _outcome_review(row):
    fields = ("game_id", "player_id", "team_id", "stat", "threshold", "operator", "status", "actual_value",
              "box_revision", "observed_at", "reason")
    return {key: row.get(key) for key in ("status", "probability", "outcome")} | {
        "legs": [{key: item[key] for key in fields if key in item} for item in _objects(row.get("legs"))],
    }


def review_memory(db, run_id, grade):
    """Append an independent observed outcome only for its exact registered scope."""
    if not _exists(db) or not grade.get("version") or not grade.get("evaluated_at"):
        return 0
    _initialize(db)
    measured = {row.get("key"): row for row in _objects(grade.get("expectations")) if row.get("key")}
    settled = {row.get("key"): row for row in _objects(grade.get("forecasts")) if row.get("key")}
    revised = 0
    for entry in db.execute("SELECT id,kind,locator FROM analyst_memory WHERE run_id=? AND locator IS NOT NULL", (run_id,)):
        direct = entry["kind"] == "measurable_projection"
        result = (measured if direct else settled).get(entry["locator"])
        if not result:
            continue
        review, error = _measure_review(result) if direct else (_outcome_review(result), False)
        review_status = result.get("status", "pending")
        record = {
            "observed": review, "evaluation_status": review_status,
            "last_reviewed_at": grade["evaluated_at"], "grade_revision": grade["version"],
            "reliability": ("single_verified_measurement" if direct and review_status == "verified" else
                            "single_forecast_observation" if not direct and review_status in {"won", "lost", "push"} else
                            "observed_status_only"),
            "counterexamples": [{"reason": "actual_outside_saved_interval", "actual": review.get("actual"),
                                 "interval": review.get("interval"), "box_revision": review.get("box_revision")}]
                               if error else [],
        }
        revised += db.execute("""INSERT OR IGNORE INTO analyst_memory_reviews(memory_id,revision,reviewed_at,payload)
                                 VALUES(?,?,?,?)""", (entry["id"], grade["version"], grade["evaluated_at"],
                                                      _json(record, canonical=True))).rowcount
    db.execute("""UPDATE analyst_memory_index SET latest_grade_sequence=MAX(latest_grade_sequence,COALESCE(
                    (SELECT sequence FROM research_grades WHERE run_id=? AND revision=?),0))
                  WHERE run_id=?""", (run_id, grade["version"], run_id))
    return revised


def backfill_memory(store, cutoff, *, limit=6):
    """Index a bounded set of immutable reports and existing box receipts visible by the cutoff."""
    if type(limit) is not int or not 1 <= limit <= 12:
        raise ValueError("Backfill between 1 and 12 archived analyses")
    at = _stamp(cutoff)
    if store._read("SELECT 1 FROM sqlite_master WHERE type='table' AND name='analyst_memory_index'"):
        rows = store._read("""SELECT a.id,a.updated_at,i.run_id AS indexed
                              FROM analyses a LEFT JOIN analyst_memory_index i ON a.id=i.run_id
                              WHERE a.report IS NOT NULL AND a.updated_at < ? AND
                              (i.run_id IS NULL OR EXISTS(
                                SELECT 1 FROM research_grades g WHERE g.run_id=a.id
                                AND g.sequence>i.latest_grade_sequence AND g.evaluated_at <= ?))
                              ORDER BY a.updated_at DESC,a.id LIMIT ?""", (at, at, limit))
    else:
        rows = store._read("""SELECT id,updated_at,NULL AS indexed FROM analyses
                              WHERE report IS NOT NULL AND updated_at < ?
                              ORDER BY updated_at DESC,id LIMIT ?""", (at, limit))
    totals = {"considered": len(rows), "reports": 0, "findings": 0, "reviews": 0}
    for entry in rows:
        run_id = entry["id"]
        archived = []
        if not entry["indexed"]:
            archived = store._read("SELECT report,publication FROM analyses WHERE id=?", (run_id,))
        report, publication = (json.loads(raw) if raw else None for raw in
                               (tuple(archived[0]) if archived else (None, None)))
        with store._write() as db:
            _initialize(db)
            indexed = db.execute("SELECT latest_grade_sequence FROM analyst_memory_index WHERE run_id=?",
                                 (run_id,)).fetchone()
            if indexed is None:
                totals["findings"] += archive_memory(db, run_id, entry["updated_at"], report, publication)
                _mark_indexed(db, run_id, at)
                totals["reports"] += 1
            for grade in db.execute("""SELECT payload FROM research_grades WHERE run_id=? AND sequence>?
                                       AND evaluated_at <= ? ORDER BY sequence""",
                                    (run_id, indexed[0] if indexed else 0, at)).fetchall():
                totals["reviews"] += review_memory(db, run_id, json.loads(grade["payload"]))
    return totals


def _record(row):
    receipt = json.loads(row["review"]) if row["review"] else {}
    record = json.loads(row["payload"]) | receipt
    if "tags" in row.keys():
        record["tags"] = json.loads(row["tags"])
    return record


def _read(store, query, args=()):
    # The archive may be from Phase 5 with no memory migration yet.
    if not store._read("SELECT 1 FROM sqlite_master WHERE type='table' AND name='analyst_memory'"):
        return []
    return [_record(row) for row in store._read(query, args)]


def run_memory(store, run_id, *, at=None, limit=100):
    """Reopen the newest review for findings from one archived report, as of the requested time."""
    at = timestamp(store.now() if at is None else at)
    clock = _stamp(at)
    if not 1 <= limit <= 400:
        raise ValueError("Request between 1 and 400 analyst memory records")
    rows = _read(store, f"""SELECT m.payload,{LATEST_REVIEW} AS review
                            FROM analyst_memory m WHERE m.run_id=? AND m.created_at <= ?
                            ORDER BY CASE m.kind WHEN 'measurable_projection' THEN 0 WHEN 'resolved_discussion' THEN 1
                                                    WHEN 'forecast_outcome_context' THEN 2 ELSE 3 END, m.id LIMIT ?""",
                 (clock, run_id, clock, limit))
    return [row | {"reliability_level": _reliability_level(row, outdated=_active_scope(row, (), at)["outdated"])}
            for row in rows]


def _matched_history(store, tags, at):
    options = ",".join("?" for _ in tags)
    return _read(store, f"""WITH scoped AS (
                             SELECT t.memory_id, SUM(CASE WHEN tag LIKE 'player:%' THEN 12
                                                       WHEN tag LIKE 'threshold:%' THEN 8
                                                       WHEN tag LIKE 'stat:%' THEN 6
                                                       WHEN tag LIKE 'team:%' THEN 4 ELSE 2 END) AS relevance
                             FROM analyst_memory_tags t JOIN analyst_memory available ON available.id=t.memory_id
                             WHERE tag IN ({options}) AND t.created_at < ?
                               AND available.kind IN ('measurable_projection','forecast_outcome_context',
                                                       'resolved_discussion','shared_source_evidence')
                             GROUP BY t.memory_id ORDER BY relevance DESC,MAX(t.created_at) DESC LIMIT ?)
                           SELECT m.payload,{LATEST_REVIEW} AS review,
                                  (SELECT json_group_array(tag) FROM analyst_memory_tags WHERE memory_id=m.id) AS tags
                           FROM scoped
                           JOIN analyst_memory m ON m.id=scoped.memory_id
                           ORDER BY scoped.relevance DESC,m.created_at DESC,m.id""",
                 (*sorted(tags), at, SEARCH_LIMIT, at))


def _measurement_key(record):
    observed = _mapping(record.get("observed"))
    return record.get("metric"), record.get("model_version"), observed.get("player_id"), observed.get("game_id")


def _legacy_tag(record, prefix):
    values = {tag.removeprefix(prefix) for tag in record.get("tags", ()) if tag.startswith(prefix)}
    if len(values) == 1:
        value = next(iter(values))
        return int(value) if value.isascii() and value.isdecimal() else value
    return None


def _family(record):
    metric, model, player, game = _measurement_key(record)
    if not all((metric, model, game)):
        return None
    team = record["observed"].get("team_id") or _mapping(record.get("measurement")).get("team_id")
    if team is None:
        teams = {row.get("team_id") for row in _objects(record.get("context"))} - {None}
        if len(teams) == 1:
            team = next(iter(teams))
    if team is None:
        team = _legacy_tag(record, "team:")
    return metric, model, player, team


def _observation(record):
    observed = record["observed"]
    return {key: observed.get(key) for key in ("game_id", "expected", "actual", "actual_minus_expected",
                                               "within_saved_interval", "box_revision")} | {
               "source_run_id": record["source_run_id"], "last_reviewed_at": record["last_reviewed_at"],
           }


def _patterns(records):
    families = defaultdict(dict)
    for record in sorted(records, key=lambda row: (row["analysis_at"], row["memory_id"])):
        if record.get("evaluation_status") == "verified":
            if family := _family(record):
                families[family].setdefault(record["observed"]["game_id"], record)
    summaries, examples = {}, {}
    for family, entries in families.items():
        misses = [row for row in entries.values() if row.get("counterexamples")]
        dates = {row.get("game_dates", {}).get(row["observed"]["game_id"]) for row in misses} - {None}
        if len(dates) >= 3:
            directions = Counter(_miss_direction(row) for row in misses)
            summaries[family] = {"distinct_games": len(entries), "counterexample_games": len(misses),
                                 "counterexample_dates": len(dates), "directions": dict(directions)}
            direction = directions.most_common(1)[0][0]
            opposing = [row for row in entries.values()
                        if row["observed"].get("within_saved_interval") is True or
                        (direction and row in misses and _miss_direction(row) != direction)]
            examples[family] = {
                "supporting": [_observation(row) for row in reversed(misses) if _miss_direction(row) == direction][:3],
                "opposing": [_observation(row) for row in reversed(opposing)][:3],
                "mixed_directions": len(directions) > 1,
                "newer_counterexample": bool(opposing and opposing[-1]["analysis_at"] > misses[0]["analysis_at"]),
            }
    return summaries, examples


def _miss_direction(row):
    if (row["observed"].get("actual_minus_expected") or 0) > 0:
        return "underestimated"
    return "overestimated"


def _count(value):
    return value if type(value) is int and value >= 0 else 0


def _reliability_level(record, *, pattern=None, outdated=False):
    """Classify the claim's evidence, with explicit room for a measured miss."""
    if outdated:
        return "contradicted_or_outdated_finding"
    if pattern:
        return "repeated_descriptive_pattern"
    if record.get("counterexamples"):
        return "contradicted_or_outdated_finding"
    status = record.get("evaluation_status")
    if status == "source_verified":
        sources = _objects(record.get("supporting_evidence"))
        for source in sources:
            scope = _mapping(source.get("value"))
            # Evidence retained from a saved validation registry can support this designation.
            # A citation, role vote or isolated good result cannot create it.
            explicit = scope.get("validation_status") or source.get("kind")
            if source.get("label") == "Exact model calibration":
                if (explicit in {"validated_production", "prospectively_validated"} and
                        _count(scope.get("scored")) >= 20 and _count(scope.get("dates")) >= 5):
                    return "prospectively_supported_predictive_finding"
                if explicit in {"historically_validated_challenger", "historically_validated"}:
                    return "historically_supported_predictive_finding"
            if source.get("kind") == "reviewed_historical_pattern" and _count(scope.get("dates")) >= 3:
                return "repeated_descriptive_pattern"
    if status in {"verified", "won", "lost", "push", "source_verified", "context_only"}:
        return "single_observed_example"
    return "unverified_hypothesis"


def _useful(record):
    status = record.get("evaluation_status")
    if status != "verified":
        return status in {"won", "lost", "push", "discussion_resolved", "source_verified"}
    value = _mapping(record.get("observed")).get("actual")
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _active_scope(record, current, at):
    age = max(0, (at - timestamp(record["analysis_at"])).days)
    archived = _objects(record.get("context"))
    if not archived and (player := _legacy_tag(record, "player:")):
        archived = [{"player_id": player, "team_id": _legacy_tag(record, "team:"),
                     "opponent_id": _legacy_tag(record, "opponent:"),
                     "stat": _legacy_tag(record, "stat:"), "model_version": record.get("model_version")}]
    changed, similarity = set(), 0.0
    for new in current:
        related = [past for past in archived if
                   (new.get("player_id") and new["player_id"] == past.get("player_id"))
                   or (not new.get("player_id") and new.get("team_id") and new["team_id"] == past.get("team_id"))]
        if not related:
            continue
        past = max(related, key=lambda row: (row.get("stat") == new.get("stat"),
                                             row.get("team_id") == new.get("team_id")))
        for key, weight in (("team_id", 4), ("opponent_id", 3), ("role", 3), ("coach_id", 2),
                            ("availability", 2), ("season", 2), ("model_version", 2), ("teammates_out", 2)):
            if new.get(key) is None or past.get(key) is None:
                continue
            if new[key] == past[key]:
                similarity += weight
            else:
                changed.add(key)
        old_minutes, new_minutes = past.get("projected_minutes"), new.get("projected_minutes")
        if isinstance(old_minutes, (float, int)) and isinstance(new_minutes, (float, int)):
            if abs(old_minutes - new_minutes) >= 6:
                changed.add("projected_minutes")
            else:
                similarity += 3
    stale = age > 240 or "team_id" in changed
    # Historical box scores remain useful for inspection when today's role or team differs.
    # The age of their original context is not reset by later grading or a re-index.
    return {"age_days": age, "changed_context": sorted(changed), "outdated": stale,
            "score": similarity - 3 * len(changed) + max(-9, 6 - age / 21)}


def _candidate_records(history, scope, tags, at, mode):
    contexts = [(item, _active_scope(item, scope, at)) for item in history if _useful(item)]
    patterns, examples = _patterns(item for item, current in contexts if not current["outdated"])
    markets = {(row.get("player_id"), row.get("stat")) for row in scope if row.get("player_id") and row.get("stat")}
    records = []
    for item, current in contexts:
        exact = set(item.get("tags", ())) & tags
        if not any(value.startswith(("player:", "team:", "opponent:", "stat:", "threshold:")) or value == "kind:joint"
                   for value in exact):
            continue
        if current["outdated"]:
            continue
        family = _family(item)
        pattern = patterns.get(family)
        source = item["kind"] in {"resolved_discussion", "shared_source_evidence"}
        shared = bool(pattern or source)
        if (mode == "individual" and shared) or (mode == "shared" and not shared):
            continue
        level = _reliability_level(item, pattern=pattern)
        exact_score = sum(10 if key.startswith("player:") else 7 if key.startswith("threshold:")
                          else 4 if key.startswith("stat:") else 2 for key in exact)
        counterexample = bool(item.get("counterexamples") or examples.get(family, {}).get("newer_counterexample"))
        priority = _RELIABILITY_WEIGHT[level] + current["score"] + exact_score
        if counterexample:
            priority += 7 if mode == "counterexamples" else 2
            past_markets = {(row.get("player_id"), row.get("stat")) for row in _objects(item.get("context"))}
            if mode == "combined" and markets & past_markets:
                priority += 5
        records.append(item | {"pattern": pattern, "pattern_examples": examples.get(family),
                               "reliability_level": level, "relevance": current, "is_shared": shared,
                               "_priority": priority})
    records.sort(key=lambda row: (row["_priority"], row["analysis_at"]), reverse=True)
    selected, seen = [], set()
    for item in records:
        metric, version, player, game = _measurement_key(item)
        key = (item["kind"], metric, version, player, game, item["condition"])
        if item["kind"] == "shared_source_evidence" and item.get("supporting_evidence"):
            key = (item["kind"], _evidence_key(item["supporting_evidence"][0]))
        if key in seen:
            continue
        seen.add(key)
        selected.append(item)
        if len(selected) == MAX_CANDIDATE_MEMORIES:
            break
    return selected


def attach_memory(store, snapshot, *, mode="combined"):
    """Attach a few as-of observations per current candidate without touching persistent state."""
    if mode not in MEMORY_MODES:
        raise ValueError("Unknown analyst memory treatment")
    at = timestamp(snapshot["cutoff_at"])
    games = {str(game["game_id"]): game for game in _objects(snapshot.get("games")) if game.get("game_id")}
    evidence = {ref: row for ref, row in _mapping(snapshot.get("evidence")).items() if row.get("kind") not in MEMORY_KINDS}
    by_role, opened, candidates = defaultdict(dict), [], []
    histories = {}
    zone = snapshot.get("timezone", "America/Chicago")
    for candidate in _objects(snapshot.get("candidates")):
        cid = candidate["id"]
        legs = _objects(_mapping(_mapping(candidate.get("settlement")).get("forecast")).get("legs") or candidate.get("legs"))
        scope = _context(candidate, legs, games)
        tags = frozenset(_tags(scope, games))
        if tags and mode != "none" and tags not in histories:
            histories[tags] = _matched_history(store, tags, _stamp(at))
        records = _candidate_records(histories.get(tags, ()), scope, tags, at, mode)
        refs = []
        for item in records:
            identity = _identifier("research_memory", cid, item["memory_id"])
            owner, status = item["agent_id"], item["evaluation_status"]
            observed = _mapping(item.get("observed"))
            published = timestamp(item["analysis_at"]).tz_convert(zone).date().isoformat()
            if status == "verified":
                detail = f"Observed {observed['actual']:g} vs expected {observed['expected']:g}"
                if item["counterexamples"]:
                    detail += " outside the saved interval"
            elif status == "discussion_resolved":
                detail = "Prior grounded disagreement resolved in its original research context"
            elif status == "source_verified":
                detail = item["claim"]
            else:
                detail = f"The earlier condition was graded {status} on one observation"
            recurrence = item["pattern"]
            if recurrence:
                detail += f". The archive has interval misses on {recurrence['counterexample_dates']} dates"
            if mode == "counterexamples" and (examples := _mapping(item["pattern_examples"]).get("opposing")):
                detail += f". The archive retains {len(examples)} opposing examples"
            if item["relevance"]["changed_context"]:
                labels = ", ".join(key.replace("_", " ") for key in item["relevance"]["changed_context"])
                detail += f". Present-day context differs for {labels}"
            topics = TOPIC_ROLES.get(item.get("metric"), set())
            if item["kind"] == "measurable_projection" and not topics:
                topics = {"offensive", "statistical"} if item.get("metric", "").startswith(("team_", "opponent_")) else set()
            if item["kind"] == "forecast_outcome_context":
                topics = {"statistical", "correlation"}
            if item["kind"] == "shared_source_evidence":
                topics = {"statistical", "offensive", "defensive", "injury_rotation", "matchup", "correlation"}
            agents = ((owner,) if mode == "individual" else
                      tuple(role for role in ROLE_IDS if role in {owner, "memory", "skeptic", "head"} | topics))
            kind = "collective_memory" if item["is_shared"] else "individual_memory"
            raw = {key: item.get(key) for key in ("memory_id", "source_run_id", "claim", "agent_id", "evaluation_status",
                                                  "observed", "reliability", "counterexamples", "last_reviewed_at", "pattern",
                                                  "pattern_examples", "reliability_level", "relevance", "context",
                                                  "sample_size")}
            raw |= {"id": identity, "candidate_id": cid}
            for agent in agents:
                by_role[agent].setdefault(cid, []).append(raw)
            opened.append(raw)
            evidence[identity] = {
                "id": identity, "candidate_id": cid, "label": f"Prior research · {item['condition']}",
                "text": f"{published}. {detail}.", "tool": "research_memory", "roles": agents, "kind": kind,
                "value": raw, "stance": "contradicting" if item["counterexamples"] or
                (status == "source_verified" and item.get("position") == "contradicting") else None,
                "provenance": {key: item.get(key) for key in ("memory_id", "source_run_id", "agent_id", "grade_revision",
                                                             "evidence_ids", "last_reviewed_at", "model_version")},
            }
            refs.append(identity)
        original_refs = [ref for ref in candidate.get("evidence_ids", ()) if ref in evidence]
        candidates.append(candidate | {"evidence_ids": list(dict.fromkeys([*original_refs, *refs]))})
    return snapshot | {"candidates": candidates, "evidence": evidence,
                       "analyst_memory": {"mode": mode, "records": opened, "by_role": dict(by_role)}}


def _published_summary(store, at):
    """Count registered scopes only, using the latest grade visible at the review cutoff."""
    queries = store._read("""
        WITH source AS (
            SELECT a.publication AS publication, COALESCE((
                SELECT g.payload FROM research_grades g
                WHERE g.run_id=a.id AND g.evaluated_at <= ?
                ORDER BY g.evaluated_at DESC,g.sequence DESC LIMIT 1
            ), '{}') AS grade
            FROM analyses a WHERE a.publication IS NOT NULL
               AND json_extract(a.publication,'$.published_at') <= ?
        ), combinations AS (
            SELECT f.value AS prediction, o.value AS outcome
            FROM source s JOIN json_each(s.publication,'$.forecasts') f
            LEFT JOIN json_each(s.grade,'$.forecasts') o ON json_extract(o.value,'$.id')=json_extract(f.value,'$.id')
            WHERE json_array_length(f.value,'$.legs') > 1
        ), expectations AS (
            SELECT COALESCE(json_extract(o.value,'$.status'),'pending') AS status
            FROM source s JOIN json_each(s.publication,'$.expectations') e
            LEFT JOIN json_each(s.grade,'$.expectations') o ON json_extract(o.value,'$.key')=json_extract(e.value,'$.key')
        ), status_rows AS (
            SELECT 'combination_outcomes' AS category, COALESCE(json_extract(outcome,'$.status'),'pending') AS status
            FROM combinations
            UNION ALL
            SELECT 'condition_outcomes', COALESCE(json_extract(legs.value,'$.status'),'pending')
            FROM combinations JOIN json_each(COALESCE(outcome,prediction),'$.legs') legs
            UNION ALL
            SELECT 'expectations', status FROM expectations
        ) SELECT category,status,COUNT(*) AS count FROM status_rows GROUP BY category,status
    """, (at, at))
    result = {key: {} for key in ("combination_outcomes", "condition_outcomes", "expectations")}
    for row in queries:
        result[row["category"]][row["status"]] = row["count"]
    return result


def _source_patterns(rows):
    patterns = {}
    for row in rows:
        for evidence in _objects(row.get("supporting_evidence")):
            values = _mapping(evidence.get("value"))
            proof = _mapping(evidence.get("provenance"))
            if (row.get("evaluation_status") != "source_verified" or evidence.get("kind") != "reviewed_historical_pattern"
                    or _count(values.get("dates")) < 3 or not proof.get("pattern_id")):
                continue
            pattern_id = proof["pattern_id"]
            patterns.setdefault(pattern_id, {
                "pattern_id": pattern_id, "claim": evidence.get("text") or row["claim"],
                "sample_size": _samples([evidence]), "dates": values["dates"],
                "source_run_id": row["source_run_id"], "supporting": proof.get("supporting") or [],
                "counterexamples": proof.get("counterexamples") or [], "generated_at": proof.get("generated_at"),
            })
    return sorted(patterns.values(), key=lambda row: (row["dates"], row["sample_size"] or 0), reverse=True)


def collective_learning(store, *, at=None, limit=12):
    """Summarize dated archive evidence and derived learning without running an analyst."""
    if type(limit) is not int or not 1 <= limit <= 30:
        raise ValueError("Request between 1 and 30 recent research findings")
    at = timestamp(store.now() if at is None else at)
    clock = _stamp(at)
    stats = _published_summary(store, clock)
    sessions = store._read("""SELECT COUNT(*) AS n FROM analyses WHERE updated_at <= ?
                              AND report IS NOT NULL""", (clock,))
    counts = {}
    if store._read("SELECT 1 FROM sqlite_master WHERE type='table' AND name='analyst_memory'"):
        counts = {row["kind"]: row["n"] for row in store._read(
            "SELECT kind,COUNT(*) AS n FROM analyst_memory WHERE created_at <= ? GROUP BY kind", (clock,))}
    rows = _read(store, f"""SELECT m.payload,{LATEST_REVIEW} AS review FROM analyst_memory m
                            WHERE m.created_at <= ? ORDER BY m.created_at DESC,m.id LIMIT ?""",
                 (clock, clock, SUMMARY_LIMIT))
    patterns, examples = _patterns(rows)
    summarized = []
    for family, pattern in patterns.items():
        metric, model, player, team = family
        proof = examples[family]
        summarized.append({"metric": metric, "model_version": model, "player_id": player, "team_id": team,
                           "reliability_level": "repeated_descriptive_pattern", **pattern, "examples": proof})
    summarized.sort(key=lambda row: (row["counterexample_dates"], row["distinct_games"]), reverse=True)
    levels = Counter()
    lessons = []
    active = 0
    seen = set()
    for row in rows:
        scope = _active_scope(row, (), at)
        level = _reliability_level(row, pattern=patterns.get(_family(row)), outdated=scope["outdated"])
        levels[level] += 1
        useful = _useful(row)
        active += useful and not scope["outdated"]
        if useful and row["evaluation_status"] in {"verified", "won", "lost", "push"}:
            metric, version, player, game = _measurement_key(row)
            scope_key = tuple(sorted(row.get("game_dates", {}))) if game is None else game
            key = (row["kind"], metric, version, player, scope_key, row.get("condition"))
            if key not in seen:
                seen.add(key)
                lesson = {key: row.get(key) for key in ("agent_id", "kind", "claim", "condition", "observed", "source_run_id",
                                                       "counterexamples", "last_reviewed_at", "grade_revision", "memory_id")}
                lessons.append(lesson | {"reliability_level": level, "sample_size": row.get("sample_size") or 1})
    lessons.sort(key=lambda row: (row["last_reviewed_at"], row["memory_id"]), reverse=True)
    retrieved = store._read("""SELECT json_extract(a.report,'$.snapshot.analyst_memory.records') AS memories
                               FROM analyses a WHERE a.updated_at <= ? AND json_type(a.report,'$.snapshot.analyst_memory.records')='array'
                               AND json_array_length(a.report,'$.snapshot.analyst_memory.records') > 0
                               ORDER BY a.updated_at DESC,a.id LIMIT 1""", (clock,))
    record_count = sum(counts.values())
    by_combination = stats["combination_outcomes"]
    sources = _source_patterns(rows)
    return stats | {
        "sessions": sessions[0]["n"] if sessions else 0, "official_combinations": sum(by_combination.values()),
        "evaluated_combinations": sum(by_combination.get(status, 0) for status in ("won", "lost", "push", "void")),
        "records": record_count, "individual_records": record_count - counts.get("shared_source_evidence", 0)
        - counts.get("resolved_discussion", 0),
        "shared_records": counts.get("shared_source_evidence", 0) + counts.get("resolved_discussion", 0),
        "levels": dict(levels), "active_records": active, "records_scanned": len(rows), "as_of": clock,
        "recurring_findings": summarized[:limit], "recent_lessons": lessons[:limit],
        "supported_source_patterns": sources[:limit], "supported_source_pattern_count": len(sources),
        "recently_retrieved": json.loads(retrieved[0]["memories"])[:limit] if retrieved else [],
        "uncertainties": {
            "unevaluated_combinations": sum(by_combination.get(status, 0) for status in ("pending", "partial", "unavailable")),
            "unresolved_expectations": sum(count for status, count in stats["expectations"].items() if status != "verified"),
            "retained_hypotheses": counts.get("qualitative_hypothesis", 0),
            "archive_rows_outside_summary_limit": max(0, record_count - len(rows)),
        },
    }
