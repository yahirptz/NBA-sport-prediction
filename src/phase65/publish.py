"""Freeze daily statistical evidence on the existing local report worker."""

from collections import Counter
import logging
from math import isfinite
from numbers import Real
from sqlite3 import Error as SQLiteError

from src.phase1.storage import timestamp, utc_now
from src.phase2.ledger import Ledger
from src.phase63.research import ResearchEvidence
from src.phase65.archive import DailyArchive
from src.phase65.slate import FULL, forecast_key, scan
from src.phase65.trends import TrendEngine


LOG = logging.getLogger(__name__)


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def portfolio(candidates):
    """Bound depth per matchup while taking one candidate from distinct markets first."""
    limits = Counter()
    for row in candidates:
        if not row["featured"]:
            continue
        legs = row["legs"]
        first = legs[0]
        group = ("parlay", len(legs)) if len(legs) > 1 else (first["game_id"], first["period"])
        if limits[group] >= (3 if len(legs) > 1 else 2 if first["period"] in {"q1", "h1"} else 5):
            continue
        limits[group] += 1
        yield row


def _reasons(evidence, context, vs, *, player):
    supports, risks = [], []
    trend = evidence or {}
    baseline = trend.get("baseline") or {}
    if baseline.get("n") and _number(baseline.get("rate")):
        wording = f'The exact condition hit in {baseline["hits"]} of {baseline["n"]} eligible recorded appearances.'
        (supports if baseline["rate"] >= .5 else risks).append(wording)
    for split in trend.get("splits", ()):
        if split.get("key") == "last_10" and split.get("n") and _number(split.get("rate")):
            wording = f'The same condition hit in {split["hits"]} of {split["n"]} recent appearances.'
            (supports if split["rate"] >= .5 else risks).append(wording)
    if trend.get("missing_games"):
        risks.append("Some exact-market logs are incomplete. Streak calculations break at those gaps.")
    if player and context.get("availability") in {None, "missing", "unknown", "uncertain", "questionable", "doubtful"}:
        risks.append("Pregame availability does not establish participation.")
    if player and context.get("lineup_status") != "confirmed":
        risks.append("The starting role lacks confirmation.")
    if minutes := vs.get("minutes"):
        if minutes.get("p10") is not None and minutes.get("p90") is not None:
            risks.append("The playing-time interval spans multiple plausible rotation outcomes.")
    if not supports:
        supports = ["The saved probability and available source inputs are archived for this exact condition."]
    return supports, risks


class DailyEvidence:
    def __init__(self, settings, view, at, slate):
        self.cutoff = timestamp(at)
        self.games = {str(game["game_id"]): game for game in slate["games"]}
        ledger = Ledger(settings.phase1.root, environment=settings.environment)
        saved = {item["game_id"]: {"players": ledger.snapshot_players(item["game_id"], snapshot_id=item["snapshot_id"])}
                 for item in slate["coverage"]["scanned"] if item.get("snapshot_id")}
        self.players = {(gid, row["player_id"]): row for gid, record in saved.items() for row in record["players"]}
        self.trends = TrendEngine(view, as_of=self.cutoff)
        self.research = ResearchEvidence(settings, view, self.cutoff, self.games, saved, {})
        self.profiles = {}

    def _details(self, leg, context):
        key = leg["game_id"], leg.get("player_id")
        player = self.players.get(key)
        if not player:
            return {}, {}, {}
        if key not in self.profiles:
            try:
                self.profiles[key] = self.research.player(key[0], player)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                LOG.warning("Local daily matchup details were unavailable for %s", key[0])
                self.profiles[key] = {}
        profile = self.profiles[key]
        inputs = leg | {"cutoff_at": self.cutoff.isoformat(), "teammate_ids": context.get("confirmed_unavailable_teammate_ids") or (),
                        "home": player.get("home"), "started": context.get("expected_starter"), "rest_days": context.get("days_rest")}
        try:
            trends = self.trends.research(inputs)
        except (OSError, ValueError, TypeError, KeyError):
            trends = {"status": "unavailable", "logs": [], "validation_note": "No verified history for this exact market."}
        minutes = (profile.get("minutes") or {}).get("minutes") or {}
        opportunity = (profile.get("opportunity") or {}).get("expected") or {}
        model = {"minutes": {key: minutes[key] for key in ("mean", "p10", "p90", "source") if key in minutes},
                 "opportunities": {metric: field for metric, field in opportunity.items() if metric in {"fga", "fg3a", "fta", "fgm"}}}
        return trends, profile.get("defense") or {}, model

    def candidate(self, row):
        research = row["research"]
        conditions = []
        for previous in research["conditions"]:
            leg, context = previous["leg"], previous["context"]
            trends, defense, expected = self._details(leg, context)
            support, risks = _reasons(trends, context, expected, player=leg.get("player_id"))
            if len(row["legs"]) > 1:
                risks.append("Joint outcomes depend on the saved correlation assumptions.")
            if leg["period"] != FULL:
                risks.append("The period forecast has experimental validation status.")
            if not row.get("market_quote"):
                risks.append("No verified exact price was available at publication.")
            conditions.append(previous | {"evidence": trends, "defense": defense, "expected": expected,
                                          "supports": support, "risks": list(dict.fromkeys(risks))})
        return row | {"research": research | {"conditions": conditions, "evidence_as_of": self.cutoff.isoformat()}}


def refresh(settings, view, now, *, clock=utc_now):
    """Publish only prepared pregame research from the existing report lane."""
    from src.phase65.archive import refresh_settlements

    at = timestamp(now)
    root, environment = settings.phase1.root, settings.environment
    archive = DailyArchive(root, environment, now=clock)
    from src.phase5.store import AnalysisStore

    analyses = AnalysisStore(root, environment, now=clock)
    for run in analyses.history(limit=24):
        if run["status"] == "completed" and (run.get("request") or {}).get("daily_research"):
            try:
                archive.import_ai_publication(analyses, run["id"])
            except (OSError, SQLiteError, ValueError, TypeError, KeyError, RuntimeError):
                LOG.warning("A saved daily AI report could not yet be mirrored")
    settlement = refresh_settlements(settings, view, at)
    if archive.path.is_file():
        from src.phase65.memory import sync

        try:
            sync(archive, analyses, now=at)
        except (OSError, SQLiteError, ValueError, TypeError, KeyError, RuntimeError):
            LOG.warning("Daily grades will be copied to analyst memory on the next report")
    day = at.tz_convert(settings.phase1.timezone).date().isoformat()
    slate = scan(settings, day, now=at, view=view)
    registered = {forecast_key(row["legs"]) for row in archive.history(start=day, end=day, now=at)
                  if row.get("publication_kind") == "statistical"}
    candidates = [row for row in portfolio(slate["candidates"]) if forecast_key(row["legs"]) not in registered]
    if not candidates:
        return {"published": 0, "settlement": settlement, "external_requests": 0}
    evidence = DailyEvidence(settings, view, at, slate)
    output = []
    for row in candidates:
        if any(timestamp(leg["tipoff_at"]) <= timestamp(clock()) for leg in row["legs"]):
            continue
        output.append(evidence.candidate(row))
    result = archive.publish(slate["games"], output)
    return result | {"settlement": settlement, "external_requests": 0}
