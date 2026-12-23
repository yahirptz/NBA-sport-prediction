"""Stage V6.3 inputs off the pregame clock and attach exact-condition challengers."""

from datetime import date
import json
import logging
from math import isfinite
from pathlib import Path

from src.phase1.storage import atomic_bytes, timestamp, utc_now
from src.phase2.ledger import _json


VERSION = "phase63-opportunity-shadow-v1"
VARIANT = "opportunity_simulation_v63"
MARKETS = {"pts", "reb", "ast", "fg3m", "pts_reb_ast", "team_total", "game_total"}
SIMULATION_DRAWS = 768
LOG = logging.getLogger(__name__)


def _text_clock(value):
    return timestamp(value).isoformat()


def archive_path(root, environment):
    return Path(root) / "phase63" / environment / "pregame-bank.json"


def read_bank(root, environment):
    path = archive_path(root, environment)
    if not path.is_file():
        return {}
    try:
        bank = json.loads(path.read_bytes())
    except (OSError, ValueError):
        LOG.warning("Could not read the local V6.3 opportunity bank")
        return {}
    return bank if isinstance(bank, dict) else {}


def _usable(bank, cutoff, day):
    trained = (bank.get("simulation") or {}).get("known_through")
    return bool(bank.get("recipe") == VERSION and bank.get("ready_at") and timestamp(bank["ready_at"]) <= cutoff
                and bank.get("minutes") and trained and trained < day and bank.get("day")
                and 0 <= (date.fromisoformat(day) - date.fromisoformat(bank["day"])).days <= 2)


def simulation_roster(roster, context):
    output, adjustments = [], {}
    for row in roster:
        player = row["player_id"]
        evidence = context.get(player) or {}
        availability = evidence.get("availability") or row.get("availability")
        lineup = evidence.get("lineup") or {}
        features = row.get("context_features") or {}
        if availability == "stale":
            features = features | {"confirmed_unavailable_teammate_ids": []}
        if lineup:
            features = features | {"lineup_status": lineup["status"], "expected_starter": lineup["expected_starter"]}
        output.append(row | {"availability": availability, "context_features": features})
        if minutes := evidence.get("minutes"):
            adjustments[player] = minutes
    return output, adjustments


class OpportunityLane:
    def __init__(self, settings, now=utc_now):
        self.root = settings.phase1.root
        self.zone = settings.phase1.timezone
        self.environment = settings.environment
        self.now = now
        self.bank = read_bank(self.root, self.environment)

    def prepare(self, view, *, now=None, period_outcomes=None):
        """Refresh once per basketball day on the report executor."""
        from src.phase63.minutes import build_minutes_bank
        from src.phase63.opportunity import build_bank

        cutoff = timestamp(now or self.now())
        day = cutoff.tz_convert(self.zone).date().isoformat()
        if self.bank.get("day") == day and self.bank.get("minutes") and self.bank.get("simulation"):
            return
        minutes = build_minutes_bank(view, cutoff=cutoff)
        simulation = build_bank(view, cutoff, period_outcomes=period_outcomes, now=self.now)
        bank = {"recipe": VERSION, "day": day, "source_cutoff": _text_clock(cutoff),
                "ready_at": _text_clock(max(cutoff, timestamp(self.now()))),
                "minutes": minutes, "simulation": simulation}
        path = archive_path(self.root, self.environment)
        atomic_bytes(path, (_json(bank, canonical=True) + "\n").encode())
        self.bank = bank

    def attach(self, ledger, game, snapshot_id, rows, forecasts):
        """Reuse immutable bank and roster data. Never overwrite a V6.2 variant."""
        if not rows or not forecasts:
            return
        bank = self.bank
        cutoff = timestamp(rows[0]["cutoff_at"])
        day = str(game["game_date"])[:10]
        if not _usable(bank, cutoff, day):
            return
        from src.phase63.minutes import minutes_context
        from src.phase63.opportunity import simulate_game

        roster = ledger.snapshot_players(game["game_id"], snapshot_id=snapshot_id)
        if not roster or any(not row["official"] for row in roster):
            return
        minutes = minutes_context(bank["minutes"], game, roster, cutoff=cutoff)
        roster, adjustments = simulation_roster(roster, minutes)
        result = simulate_game(roster, game, bank["simulation"], samples=SIMULATION_DRAWS,
                               minute_overrides=adjustments, summarize=False)
        if result is not None:
            attach_variants(forecasts, result, bank)


def attach_variants(forecasts, result, bank):
    for row in forecasts:
        if row["market"] not in MARKETS:
            continue
        probability = result.probability(row["period"], row["market"], row["subject_id"], row["operator"], row["threshold"])
        if probability is None or not isfinite(probability) or not 0 <= probability <= 1:
            continue
        row["variants"].setdefault(VARIANT, {"probability": float(probability), "version": result.version,
            "bank_cutoff": bank["source_cutoff"], "bank_ready_at": bank["ready_at"], "samples": SIMULATION_DRAWS})
