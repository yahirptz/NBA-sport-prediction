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
    return tags | ({"kind:joint"} if len(legs) > 1 else set())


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


def _origin(candidate, role, row, at, run_id, model, dates, source):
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
        "game_dates": dates, "observed": None, "counterexamples": [], "last_reviewed_at": at,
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
            legs = _objects(case.get("legs") or candidate.get("legs"))
            dates = _game_dates(legs, games, zone)
            original = _origin(candidate, role, ref.get("text") or ref.get("label"), at, run_id, model, dates, refs)
            measurement = measured.get(eid)
            if measurement:
                game_id = measurement["game_id"]
                item = original | {"position": claim["position"], "metric": measurement.get("metric"),
                                   "measurement": {key: measurement.get(key) for key in ("subject", "game_id", "player_id",
                                                                                         "expected", "interval", "metric")},
                                   "evaluation_status": "pending", "reliability": "awaiting_verified_measurement"}
                exact_legs = [leg for leg in legs if leg.get("game_id") == game_id and
                              (measurement.get("player_id") is None or leg.get("player_id") == measurement["player_id"])]
                item["game_dates"] = _game_dates(exact_legs, games, zone)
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
            legs = _objects(candidate.get("legs"))
            item = _origin(candidate, role, conclusion, at, run_id, model, _game_dates(legs, games, zone), refs)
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
        legs = _objects(candidate.get("legs"))
        item = _origin(candidate, role, finding, at, run_id, model, _game_dates(legs, games, zone), refs)
        item |= {"discussion": disagreement, "evaluation_status": "discussion_resolved",
                 "reliability": "verified_resolution_not_independent_outcome"}
        saved += _entry(db, item, kind="resolved_discussion", tags=_tags(legs, games))
    return saved


def _measure_review(row):
    review = {key: row.get(key) for key in ("expected", "actual", "actual_minus_expected", "interval",
                                           "within_saved_interval", "metric", "game_id", "player_id",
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
    return json.loads(row["payload"]) | receipt


def _read(store, query, args=()):
    # The archive may be from Phase 5 with no memory migration yet.
    if not store._read("SELECT 1 FROM sqlite_master WHERE type='table' AND name='analyst_memory'"):
        return []
    return [_record(row) for row in store._read(query, args)]


def run_memory(store, run_id, *, at=None, limit=100):
    """Reopen the newest review for findings from one archived report, as of the requested time."""
    at = _stamp(store.now() if at is None else at)
    if not 1 <= limit <= 400:
        raise ValueError("Request between 1 and 400 analyst memory records")
    return _read(store, f"""SELECT m.payload,{LATEST_REVIEW} AS review
                            FROM analyst_memory m WHERE m.run_id=? AND m.created_at <= ?
                            ORDER BY CASE m.kind WHEN 'measurable_projection' THEN 0 WHEN 'resolved_discussion' THEN 1
                                                    WHEN 'forecast_outcome_context' THEN 2 ELSE 3 END, m.id LIMIT ?""",
                 (at, run_id, at, limit))


def _matched_history(store, tags, at):
    options = ",".join("?" for _ in tags)
    return _read(store, f"""WITH scoped AS (
                             SELECT t.memory_id, SUM(CASE WHEN tag LIKE 'player:%' THEN 8
                                                       WHEN tag LIKE 'stat:%' THEN 4 ELSE 2 END) AS relevance
                             FROM analyst_memory_tags t JOIN analyst_memory available ON available.id=t.memory_id
                             WHERE tag IN ({options}) AND t.created_at < ?
                               AND available.kind IN ('measurable_projection','forecast_outcome_context',
                                                       'resolved_discussion','shared_source_evidence')
                             GROUP BY t.memory_id ORDER BY relevance DESC,MAX(t.created_at) DESC LIMIT ?)
                           SELECT m.payload,{LATEST_REVIEW} AS review FROM scoped
                           JOIN analyst_memory m ON m.id=scoped.memory_id
                           ORDER BY scoped.relevance DESC,m.created_at DESC,m.id""",
                 (*sorted(tags), at, SEARCH_LIMIT, at))


def _measurement_key(record):
    observed = _mapping(record.get("observed"))
    return record.get("metric"), record.get("model_version"), observed.get("player_id"), observed.get("game_id")


def _patterns(records):
    families = defaultdict(dict)
    for record in records:
        if record.get("evaluation_status") == "verified":
            metric, version, player, game = _measurement_key(record)
            if metric and version and game:
                families[metric, version, player].setdefault(game, record)
    summaries = {}
    for family, entries in families.items():
        mistakes = [row for row in entries.values() if row.get("counterexamples")]
        dates = {row.get("game_dates", {}).get(game) for game, row in entries.items() if row in mistakes} - {None}
        if len(dates) >= 3:
            directions = Counter("underestimated" if (row["observed"].get("actual_minus_expected") or 0) > 0
                                 else "overestimated" for row in mistakes)
            summaries[family] = {"distinct_games": len(entries), "counterexample_games": len(mistakes),
                                 "counterexample_dates": len(dates), "directions": dict(directions)}
    return summaries


def _useful(record):
    status = record.get("evaluation_status")
    if status != "verified":
        return status in {"won", "lost", "push", "discussion_resolved", "source_verified"}
    value = _mapping(record.get("observed")).get("actual")
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def attach_memory(store, snapshot):
    """Attach a few as-of observations per current candidate without touching persistent state."""
    at = _stamp(snapshot["cutoff_at"])
    games = {str(game["game_id"]): game for game in _objects(snapshot.get("games")) if game.get("game_id")}
    evidence = dict(_mapping(snapshot.get("evidence")))
    by_role, opened, candidates = defaultdict(dict), [], []
    zone = snapshot.get("timezone", "America/Chicago")
    for candidate in _objects(snapshot.get("candidates")):
        cid = candidate["id"]
        legs = _objects(candidate.get("legs") or _mapping(_mapping(candidate.get("settlement")).get("forecast")).get("legs"))
        tags = _tags(legs, games)
        history = _matched_history(store, tags, at) if tags else []
        patterns = _patterns(history)
        records, seen, refs = [], set(), []
        for item in history:
            if not _useful(item):
                continue
            metric, version, player, game = _measurement_key(item)
            dedup = (item["kind"], metric, player, game, item["condition"])
            if item["kind"] == "shared_source_evidence":
                dedup = (item["kind"], _evidence_key(item["supporting_evidence"][0]))
            if dedup in seen:
                continue
            seen.add(dedup)
            records.append(item | {"pattern": patterns.get((metric, version, player))})
            if len(records) >= MAX_CANDIDATE_MEMORIES:
                break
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
                detail = f"Prior condition graded {status}; a single result does not validate probability or explanation"
            recurrence = item["pattern"]
            if recurrence:
                detail += f"; interval misses on {recurrence['counterexample_dates']} dates"
            topics = TOPIC_ROLES.get(item.get("metric"), set())
            if item["kind"] == "measurable_projection" and not topics:
                topics = {"offensive", "statistical"} if item.get("metric", "").startswith(("team_", "opponent_")) else set()
            if item["kind"] == "forecast_outcome_context":
                topics = {"statistical", "correlation"}
            if item["kind"] == "shared_source_evidence":
                topics = {"statistical", "offensive", "defensive", "injury_rotation", "matchup", "correlation"}
            agents = tuple(role for role in ROLE_IDS if role in {owner, "memory", "skeptic", "head"} | topics)
            kind = ("collective_memory" if recurrence or item["kind"] in {"resolved_discussion", "shared_source_evidence"}
                    else "individual_memory")
            raw = {key: item.get(key) for key in ("memory_id", "source_run_id", "claim", "agent_id", "evaluation_status",
                                                  "observed", "reliability", "counterexamples", "last_reviewed_at", "pattern")}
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
        candidates.append(candidate | {"evidence_ids": [*candidate.get("evidence_ids", ()), *refs]})
    return snapshot | {"candidates": candidates, "evidence": evidence,
                       "analyst_memory": {"mode": "enabled", "records": opened, "by_role": dict(by_role)}}
