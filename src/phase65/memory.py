"""Retain verified daily research receipts in the existing analyst archive."""

from itertools import zip_longest
import json

from src.phase1.storage import timestamp
from src.phase65.archive import _dump, _key, _lesson_scope, _stamp


TABLE = "daily_analyst_receipts"


def sync(archive, analysis_store, now=None, *, limit=250):
    """Copy a bounded append-only batch without creating artificial AI runs."""
    if archive.environment != analysis_store.environment:
        raise ValueError("Daily research and analyst memory must use the same environment")
    if not archive.path.is_file():
        return {"scanned": 0, "saved": 0}
    at = _stamp(analysis_store.now() if now is None else now)
    existing = analysis_store._read("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,))
    last = analysis_store._read(f"SELECT MAX(sequence) FROM {TABLE}")[0][0] if existing else 0
    receipts = archive._read("""SELECT g.sequence,g.forecast_id,g.evaluated_at,g.payload AS outcome,f.payload AS forecast
                          FROM daily_grades g JOIN daily_forecasts f ON f.id=g.forecast_id
                          WHERE g.sequence>? AND g.evaluated_at<=? ORDER BY g.sequence LIMIT ?""", (last or 0, at, limit))
    if not receipts:
        return {"scanned": 0, "saved": 0}
    rows = []
    for receipt in receipts:
        forecast, grade = json.loads(receipt["forecast"]), json.loads(receipt["outcome"])
        readings = [{"scope": _key(_lesson_scope(leg)), "forecast_id": forecast["id"], "published_at": forecast["published_at"],
                     "evaluated_at": receipt["evaluated_at"], "leg": leg, "result": result, "review": grade.get("review"),
                     "analyst": forecast["analyst"], "model_version": forecast["model_version"]}
                    for leg, result in zip(forecast["legs"], grade["legs"], strict=True)]
        rows.append((receipt["sequence"], receipt["forecast_id"], receipt["evaluated_at"], _dump(readings)))
    with analysis_store._write(initialize=not analysis_store.path.is_file()) as db:
        db.execute(f"CREATE TABLE IF NOT EXISTS {TABLE}(sequence INTEGER PRIMARY KEY, forecast_id TEXT NOT NULL, "
                   "evaluated_at TEXT NOT NULL, payload TEXT NOT NULL)")
        db.execute(f"CREATE INDEX IF NOT EXISTS daily_analyst_forecast ON {TABLE}(forecast_id,evaluated_at,sequence)")
        saved = db.executemany(f"INSERT OR IGNORE INTO {TABLE} VALUES(?,?,?,?)", rows).rowcount
    return {"scanned": len(rows), "saved": saved}


def lessons(analysis_store, legs, now=None, *, limit=5):
    if not 1 <= limit <= 30:
        raise ValueError("Request between 1 and 30 daily lessons")
    scope = {_key(_lesson_scope(leg)) for leg in legs}
    if not scope or not analysis_store._read("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)):
        return []
    at = timestamp(analysis_store.now() if now is None else now)
    marks = ",".join("?" for _ in scope)
    found = analysis_store._read(f"""SELECT item.value FROM {TABLE} r, json_each(r.payload) item
         WHERE json_extract(item.value,'$.scope') IN ({marks})
           AND r.sequence=(SELECT s.sequence FROM {TABLE} s WHERE s.forecast_id=r.forecast_id AND s.evaluated_at<=?
                           ORDER BY s.evaluated_at DESC,s.sequence DESC LIMIT 1)
         ORDER BY r.evaluated_at DESC,r.sequence DESC LIMIT 200""", (*sorted(scope), _stamp(at)))
    outcomes, seen = {"won": [], "lost": []}, set()
    for entry in found:
        item = json.loads(entry[0])
        leg, result = item["leg"], item["result"]
        key = leg["game_id"], leg["leg_id"], result.get("box_revision")
        status = result.get("status")
        if status in outcomes and key not in seen:
            outcomes[status].append(item)
            seen.add(key)
    return [item for pair in zip_longest(outcomes["lost"], outcomes["won"]) for item in pair if item][:limit]
