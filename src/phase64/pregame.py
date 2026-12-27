"""Stage specialist data beyond the final prediction job and freeze eligible rows."""

from datetime import date
import json
import logging
from pathlib import Path

from src.phase1.storage import atomic_bytes, timestamp, utc_now
from src.phase2.ledger import _json


VARIANT = "period_specialist_v64"
RECIPE = "phase64-pregame-bank-v1"
LOG = logging.getLogger(__name__)


def _path(root, environment):
    return Path(root) / "phase64" / environment / "pregame-bank.json"


def read_bank(root, environment):
    path = _path(root, environment)
    if not path.is_file():
        return {}
    try:
        bank = json.loads(path.read_bytes())
        return bank if isinstance(bank, dict) and bank.get("recipe") == RECIPE else {}
    except (OSError, ValueError):
        LOG.warning("V6.4 staged pregame evidence could not be read")
        return {}


def ready(bank, cutoff, game_day):
    if not bank.get("ready_at") or not bank.get("day") or timestamp(bank["ready_at"]) > timestamp(cutoff):
        return False
    age = (date.fromisoformat(game_day) - date.fromisoformat(bank["day"])).days
    return 0 <= age <= 2


def split_rows(existing, proposed):
    """Match the exact archived condition. A new line earns its own comparator."""
    original = {row["key"]: row for row in existing}
    variants, new = {}, []
    for row in proposed:
        estimate = row["variants"].get(VARIANT)
        if not estimate or row["key"] in variants:
            continue
        previous = original.get(row["key"])
        if previous is not None:
            identity = ("period", "market", "subject_id", "team_id", "threshold", "operator")
            if all(previous.get(field) == row.get(field) for field in identity):
                variants[row["key"]] = estimate | {"information": row.get("information", {})}
        else:
            new.append(row | {"variants": {VARIANT: estimate}})
            original[row["key"]] = row
    return {"schema": RECIPE, "variants": variants, "records": new}


class PregameLane:
    def __init__(self, settings, now=utc_now):
        self.root = settings.phase1.root
        self.zone = settings.phase1.timezone
        self.environment = settings.environment
        self.now = now
        self.bank = read_bank(self.root, self.environment)

    def prepare(self, view, *, now=None, period_outcomes=None):
        from src.phase64.minutes import build_calibration_bank
        from src.phase64.periods import build_bank

        at = timestamp(now or self.now())
        day = at.tz_convert(self.zone).date().isoformat()
        if self.bank.get("day") == day and self.bank.get("periods") and self.bank.get("minutes"):
            return
        periods = build_bank(view, at, now=self.now, period_outcomes=period_outcomes)
        minutes = build_calibration_bank(self.root, cutoff=at, environment=self.environment)
        bank = {"recipe": RECIPE, "day": day, "source_cutoff": at.isoformat(),
                "ready_at": max(at, timestamp(self.now())).isoformat(), "periods": periods, "minutes": minutes}
        atomic_bytes(_path(self.root, self.environment), (_json(bank, canonical=True) + "\n").encode())
        self.bank = bank

    def capture(self, ledger, game, snapshot_id, rows, records):
        if not rows:
            return {}
        bank = self.bank
        cutoff = timestamp(rows[0]["cutoff_at"])
        day = str(game["game_date"])[:10]
        if not ready(bank, cutoff, day) or not bank.get("periods"):
            return {}
        from src.phase64.periods import forecast_rows

        roster = ledger.snapshot_players(game["game_id"], snapshot_id=snapshot_id)
        if not roster or any(not row["official"] for row in roster):
            return {}
        subjects = {row["subject_id"] for row in records if row["period"] in {"q1", "h1"}
                    and row["market"] in {"pts", "reb", "ast"}}
        proposed = forecast_rows(bank["periods"], game, roster, cutoff=cutoff, subjects=subjects or None)
        return split_rows(records, proposed)
