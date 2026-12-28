"""Versioned local research summaries built from saved pregame snapshots."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
from hashlib import sha256
import json
import logging
from pathlib import Path
from sqlite3 import Error as SQLiteError

from src.phase1.pipeline import rows
from src.phase1.storage import ParquetStore, atomic_bytes, job_lock, latest, timestamp, utc_now
from src.phase4.analysis import AnalysisStore
from src.phase42.service import IntelligenceStore

LOG = logging.getLogger(__name__)
VERSION = "context-research-4"
DIRECTIONS = {">": "Over", "<": "Under", ">=": "At least", "<=": "At most"}
STAT_NAMES = {"pts": "points", "reb": "rebounds", "ast": "assists", "fg3m": "made threes", "ftm": "made free throws",
              "fta": "free-throw attempts", "stl": "steals", "blk": "blocks", "tov": "turnovers", "minutes": "minutes",
              "pts_reb_ast": "points + rebounds + assists", "pts_reb": "points + rebounds", "pts_ast": "points + assists",
              "reb_ast": "rebounds + assists", "spread": "spread", "margin": "scoring margin"}


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _wire(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False, default=str).encode()


def _id(payload):
    return sha256(_wire(payload)).hexdigest()[:24]


def _path(root, environment):
    return Path(root) / "phase43" / environment / "reports"


def report_dates(root, environment):
    return [p.stem for p in sorted((_path(root, environment) / "latest").glob("*.json"), reverse=True)]


def read_report(root, environment, day=None):
    if not day:
        day = next(iter(report_dates(root, environment)), None)
    if day is None:
        return {}
    day = date.fromisoformat(day).isoformat()
    path = _path(root, environment)
    record = _read(path / "latest" / f"{day}.json")
    key = record.get("id")
    return _read(path / "versions" / f"{key}.json") if key and len(key) == 24 else {}


def condition_title(leg):
    kind = leg.get("market_type", "player_prop")
    stat = leg.get("stat") or kind
    name = STAT_NAMES.get(stat, stat.replace("_", " "))
    if kind == "moneyline":
        return f'{leg.get("team") or "Team"} to win'
    if kind == "spread":
        action = "to cover" if leg.get("operator") in {">", ">="} else "to fail to cover"
        return f'{leg.get("team") or "Team"} {action} {leg["threshold"]:+g}'
    threshold = leg.get("threshold")
    direction = DIRECTIONS.get(leg.get("operator"), "At least")
    person = leg.get("player_name") or leg.get("team")
    line = f"{direction} {threshold:g} {name}" if threshold is not None else name
    return f"{person} · {line}" if person else line


def _pct(value):
    return f"{value:.1%}" if isinstance(value, (int, float)) else "Unavailable"


def prediction_bounds(model):
    bounds = model.get("prediction_interval")
    if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
        return tuple(bounds)
    projection = model.get("projection")
    if isinstance(projection, dict) and all(projection.get(key) is not None for key in ("lower", "upper")):
        return projection["lower"], projection["upper"]
    return None


def _cutoff(record, fallback):
    return record.get("cutoff_at") or fallback


def _matches(legs):
    return frozenset((str(leg["game_id"]), leg.get("market_type"), leg.get("player_id"), leg.get("team_id"),
                      leg.get("stat"), leg.get("threshold"), leg.get("operator")) for leg in legs)


def build_report(settings, view, feed, *, now=None, per_game=3, max_combinations=12):
    """Build the report from a run's frozen model and game inputs."""
    from src.phase43.context import ContextResearch

    day = feed.get("day")
    if not day or not feed.get("at"):
        return {}
    at = timestamp(utc_now() if now is None else now)
    frames = latest(view.read("games"), ["game_id"])
    games = {g["game_id"]: g for g in rows(frames) if str(g.get("game_date")) == day}
    if not games:
        return {}
    root = settings.phase1.root
    analyses = AnalysisStore(root, settings.environment)
    intelligence = IntelligenceStore(root, settings.environment)
    observed_at = timestamp(feed["at"])
    frozen = {}
    for gid, game in games.items():
        for entry in analyses.listing(game_id=gid, limit=16):
            if entry["tipoff_at"] == game["tipoff_at"] and timestamp(entry["cutoff_at"]) <= observed_at:
                if record := analyses.get(entry["snapshot_id"]):
                    frozen[gid] = record
                    break
    @lru_cache(maxsize=3)
    def context(cutoff):
        return ContextResearch(view, timestamp(cutoff).isoformat())

    forecasts = feed.get("forecasts", {})
    singles, described_games, combinations = [], [], []
    for gid, game in games.items():
        record = frozen.get(gid, {})
        players = {p["player_id"]: p for p in record.get("players", ())}
        described_games.append({"id": gid, "away": game["away_team"], "home": game["home_team"],
                                "tipoff": game["tipoff_at"], "status": game["status"],
                                "players_analyzed": sum(p.get("state") == "analyzed" for p in players.values()),
                                "cutoff": record.get("cutoff_at"), "team_forecast": forecasts.get(gid),
                                "injuries": [{"player": p.get("player_name"), "team": p.get("team"),
                                              "status": p.get("availability"), "evidence": p.get("availability_evidence")}
                                             for p in players.values() if p.get("availability") in
                                             {"confirmed_unavailable", "uncertain", "questionable", "doubtful", "probable"}]})
        for row in record.get("recommendations", ())[:per_game]:
            if not row.get("eligible") or row["player_id"] not in players:
                continue
            leg = row | {"market_type": "player_prop", "game_id": gid}
            details = context(_cutoff(record, feed["at"])).leg(
                record["game"], leg, player=players[row["player_id"]], model=row, team_forecast=forecasts.get(gid),
                quote=row.get("market_assessment"))
            singles.append({"title": condition_title(leg), "leg": leg, "snapshot": record["snapshot_id"], "research": details})

    seen = set()
    for candidate in [*feed.get("priced_candidates", ()), *feed.get("candidates", ())]:
        if len(combinations) == max_combinations:
            break
        key = _matches(candidate["legs"])
        if key in seen or not all(str(leg["game_id"]) in games for leg in candidate["legs"]):
            continue
        seen.add(key)
        legs = []
        for leg in candidate["legs"]:
            gid = str(leg["game_id"])
            captured = candidate.get("input_snapshots", {}).get(gid, {})
            player_snapshot = captured.get("player_snapshot")
            team_snapshot = captured.get("team_snapshot")
            record = analyses.get(player_snapshot) if type(player_snapshot) is int else None
            team_record = intelligence.get(team_snapshot) if type(team_snapshot) is int else None
            team = (team_record or {}).get("team_summary", forecasts.get(gid))
            player = next((p for p in (record or {}).get("players", ()) if p["player_id"] == leg.get("player_id")), None)
            cutoff = _cutoff(record or team_record or {}, candidate.get("cutoff_at") or feed["at"])
            game = (record or team_record or {}).get("game", games[gid])
            details = context(cutoff).leg(game, leg, player=player, model=leg, team_forecast=team)
            legs.append({"title": condition_title(leg), "leg": leg, "research": details})
        combinations.append({"forecast": candidate, "conditions": legs})

    from src.phase42.advanced import advanced_coverage

    return {"version": VERSION, "day": day, "generated_at": at.isoformat(), "source_forecast_at": feed["at"],
            "environment": settings.environment, "games": described_games, "single_candidates": singles,
            "combinations": combinations, "advanced_coverage": advanced_coverage(view),
            "publication": "Prospective nonmonetary research"}


def write_report(settings, view, feed, *, now=None):
    day = feed.get("day")
    if not day:
        return {}
    day = date.fromisoformat(day).isoformat()
    path = _path(settings.phase1.root, settings.environment)
    key = _id({"version": VERSION, "feed": feed})
    current = _read(path / "latest" / f"{day}.json")
    if current.get("id") == key:
        return read_report(settings.phase1.root, settings.environment, day)
    report = build_report(settings, view, feed, now=now)
    if report:
        with job_lock(path):
            stored = path / "versions" / f"{key}.json"
            if not stored.is_file():
                atomic_bytes(stored, _wire(report))
            else:
                report = _read(stored)
            from src.phase45.claims import capture_claims

            checkpoint = now if settings.environment == "simulation" else None
            capture_claims(settings.phase1.root, settings.environment, report, key, checkpoint=checkpoint)
            current = _read(path / "latest" / f"{day}.json")
            if not current.get("source_forecast_at") or timestamp(feed["at"]) >= timestamp(current["source_forecast_at"]):
                atomic_bytes(path / "latest" / f"{day}.json", _wire({"id": key, "source_forecast_at": feed["at"]}))
    return report


class ReportWorker:
    """One local, read-only evidence job at a time beside the game scheduler."""

    def __init__(self, settings, *, shadows=None, daily_predictions=False):
        from src.phase53.store import BetStore
        from src.phase5.store import AnalysisStore as AIAnalysisStore

        self.settings = settings
        self.store = ParquetStore(settings.phase1.root)
        self.intelligence = IntelligenceStore(settings.phase1.root, settings.environment)
        self.archive = AIAnalysisStore(settings.phase1.root, settings.environment)
        self.bets = BetStore(settings.phase1.root, environment=settings.environment)
        self.shadows = shadows
        self.daily_predictions = daily_predictions
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slate-research")
        self.pending = None
        self.last = None
        self.last_tracker_mark = None
        self.last_tracker_sources = None
        self.last_tracker_pulse = None
        self.errors_due = True

    def poll(self, now, *, evaluated=False, network=True):
        from src.phase45.store import lineage

        self.errors_due |= evaluated
        if self.pending is not None:
            if not self.pending.done():
                return
            try:
                self.pending.result()
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                LOG.exception("The daily research report could not be updated")
                self.last = None
                self.errors_due = True
            self.pending = None
        feed = self.intelligence.slate()
        view = self.store.view()
        try:
            tracker_mark = self.bets.path.stat().st_mtime_ns
        except FileNotFoundError:
            tracker_mark = None
        schedule_marks = ()
        if self.archive.path.is_file() or tracker_mark is not None:
            schedule_marks = tuple(commit.name for commit in view.commits if (commit / "games.parquet").is_file())
        sources = (lineage(view), schedule_marks)
        key = (feed.get("day"), feed.get("at"), *sources)
        watch_network = bool(network and self.settings.environment == "production")
        report_due = self.errors_due or bool(key[1] and key != self.last)
        pulse = timestamp(now).floor("15min") if watch_network else None
        tracker_changed = tracker_mark is not None and (
            tracker_mark != self.last_tracker_mark or sources != self.last_tracker_sources)
        tracker_tick = tracker_mark is not None and pulse is not None and pulse != self.last_tracker_pulse
        self.last_tracker_mark = tracker_mark
        self.last_tracker_sources = sources
        self.last_tracker_pulse = pulse
        if report_due:
            self.last = key
            self.pending = self.pool.submit(self._save, view, feed, now, self.errors_due, refresh_external=watch_network)
            self.errors_due = False
        elif tracker_changed or tracker_tick:
            self.pending = self.pool.submit(self._refresh_wagers, view, now, refresh_external=watch_network,
                                            due_only=not tracker_changed)

    def _save(self, view, feed, now, evaluated, *, refresh_external=False):
        from src.phase45.claims import grade_claims
        from src.phase45.store import refresh

        if self.shadows is not None:
            try:
                self.shadows.refresh(view, now=now)
            except (OSError, SQLiteError, ValueError, TypeError, KeyError, RuntimeError):
                LOG.exception("Experimental forecast evidence could not be refreshed")
        if self.daily_predictions:
            from src.phase65.publish import refresh as daily_refresh

            clock = (lambda: now) if self.settings.environment == "simulation" else utc_now
            try:
                daily_refresh(self.settings, view, now, clock=clock)
            except (OSError, SQLiteError, ValueError, TypeError, KeyError, RuntimeError):
                LOG.exception("Daily paper forecasts could not be refreshed")
        refresh(self.settings.phase1.root, self.settings.environment,
                now=now if self.settings.environment == "simulation" else None)
        view = self.store.view()
        grade_claims(self.settings, view, now)
        if evaluated:
            from src.phase43.mistakes import write_errors
            from src.phase44.errors import write_reliability
            from src.phase46.failures import refresh_failures

            write_errors(self.settings, now)
            write_reliability(self.settings, now, view=view)
            refresh_failures(self.settings, now=now)
        write_report(self.settings, view, feed, now=now)
        from src.phase46.registry import refresh_registry

        refresh_registry(self.settings, now=now)
        from src.phase5.settlement import refresh_settlements

        try:
            refresh_settlements(self.settings, view, now if self.settings.environment == "simulation" else None)
        except (OSError, SQLiteError, ValueError, TypeError, KeyError, RuntimeError):
            LOG.exception("Archived AI research evaluations could not be updated")
        from src.phase5.accountability import backfill_accountability

        try:
            backfill_accountability(self.archive, limit=6)
        except (OSError, SQLiteError, ValueError, TypeError, KeyError, RuntimeError):
            LOG.exception("Archived analyst accountability could not be refreshed")
        self._refresh_wagers(view, now, refresh_external=refresh_external)

    def _refresh_wagers(self, view, now, *, refresh_external, due_only=False):
        if not self.bets.path.is_file():
            return
        from src.phase53.settlement import external_check_due, refresh_settlements as refresh_wagers

        try:
            if due_only and not external_check_due(self.bets, now):
                return
            refresh_wagers(self.settings, view, now if self.settings.environment == "simulation" else None,
                           store=self.bets, refresh_external=refresh_external)
        except (OSError, SQLiteError, ValueError, TypeError, KeyError, RuntimeError):
            # Keep personal selection details out of shared service logs.
            LOG.warning("The local tracker could not refresh saved results this cycle")

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def format_report(report, *, markdown=True):
    """Render deterministic text with claim IDs and evidence dates."""
    def heading(text, level):
        return f'{"#" * level} {text}' if markdown else text

    def condition(lines, row):
        lines.append(heading(row["title"], 3))
        evidence = row.get("research", {})
        indexed = {claim["id"]: claim for claim in evidence.get("claims", ())}
        cited = []
        for key, title in (("supporting", "Supporting evidence"), ("contradicting", "Contradicting evidence")):
            ids = evidence.get(key, ())[:4]
            lines.append(heading(title, 4))
            for claim_id in ids:
                if claim := indexed.get(claim_id):
                    cited.append(claim_id)
                    lines.append(f'- {claim["statement"]} [{claim_id}]')
            if not ids:
                lines.append("Insufficient evidence for this comparison.")
        model = evidence.get("model") or {}
        lines.append(heading("Model assessment", 4))
        lines.append(f'- Probability {_pct(model.get("probability", row["leg"].get("probability")))}')
        lines.append(f'- Validation {str(model.get("validation_status") or row["leg"].get("validation_status") or "Research").replace("_", " ")}')
        if cutoff := evidence.get("cutoff_at"):
            lines.append(f"- Data cutoff {cutoff}")
        projection = model.get("projection")
        if isinstance(projection, dict) and projection.get("mean") is not None:
            lines.append(f'- Projected outcome {projection["mean"]:.1f}')
        if interval := prediction_bounds(model):
            lines.append(f"- Prediction interval {interval[0]:g} to {interval[1]:g}")
        market = row["leg"].get("market_assessment") or model.get("market_assessment") or {}
        if market.get("price_kind") == "verified_quote":
            lines.append(f'- Actual price {market.get("american_odds"):+g} · Break-even {_pct(market.get("break_even_probability"))}')
        for gap in evidence.get("gaps", ())[:5]:
            lines.append(f"- {gap}")
        if cited:
            lines.append(heading("Evidence references", 4))
            for key in dict.fromkeys(cited):
                claim = indexed[key]
                refs = claim.get("observations", ())
                observed = evidence.get("observations", {})
                games = sorted({str(observed[ref].get("game_id")) for ref in refs if ref in observed
                                and observed[ref].get("game_id")})
                lines.append(f'- [{key}] {claim["label"]} · {len(refs)} observations'
                             + (f' · game IDs {", ".join(games[:5])}' if games else "")
                             + (" · complete list in JSON" if len(games) > 5 else ""))
        lines.append("")

    lines = [heading(f'CourtPredict research · {report["day"]}', 1), "", report["publication"],
             f'Saved forecast time {report["source_forecast_at"]}', "", heading("Matchups", 2)]
    for game in report["games"]:
        lines.append(f'- {game["away"]} at {game["home"]} · {game["tipoff"]} · {game["players_analyzed"]} analyzed players')
        lines.extend(f'  - {row["player"]} · {row["status"].replace("_", " ")}' for row in game["injuries"] if row["player"])
    if report["single_candidates"]:
        lines.extend(("", heading("Individual research", 2)))
        for row in report["single_candidates"]:
            condition(lines, row)
    for combination in report["combinations"]:
        forecast = combination["forecast"]
        asses = forecast.get("market_assessment") or {}
        lines.extend(("", heading("Combination research", 2), f'- Joint forecast {_pct(forecast.get("probability"))}',
                      f'- Model status {forecast.get("validation_status", "shadow")}',
                      f'- Model-implied fair American odds {asses.get("model_fair_american") or "Unavailable"}',
                      f'- Actual combined quote {asses.get("american_odds") if asses.get("price_kind") == "verified_quote" else "Unavailable"}'))
        lines.extend(f"- {assumption}" for assumption in forecast.get("assumptions", ()))
        for row in combination["conditions"]:
            condition(lines, row)
    return "\n".join(lines).rstrip() + "\n"
