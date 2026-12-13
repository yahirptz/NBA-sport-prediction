"""Coordinate local game forecasts and prospective slate evidence with Phase 2."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
import json
import logging
from math import floor
from pathlib import Path

from src.phase1.pipeline import rows
from src.phase1.storage import atomic_bytes, latest, timestamp, utc_now
from src.phase2.scheduler import final_deadline, tipoff
from src.phase4.analysis import AnalysisStore
from src.phase4.markets import MarketStore
from src.phase42.config import IntelligenceSettings
from src.phase42.markets import quote_expression
from src.phase43.odds import assess_price, estimate_cross_game_price, in_target_range, player_market_quote, quote_state

LOG = logging.getLogger(__name__)
POLICY = "phase42-slate-research-1"


def _seed(*parts):
    return int.from_bytes(sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _write(path, record):
    atomic_bytes(path, json.dumps(record, default=str, allow_nan=False, ensure_ascii=False).encode())


class IntelligenceStore(AnalysisStore):
    def __init__(self, root, environment="production"):
        super().__init__(root, environment)
        subdir = "phase42" if environment == "production" else "phase42/simulation"
        self.root = Path(root) / subdir
        self.path = self.root / "forecasts.sqlite3"

    def slate(self):
        return _read(self.root / "slate.json")

    def save_slate(self, payload):
        _write(self.root / "slate.json", payload)

    def save_selection_review(self, game_id, schedule_key, review):
        """Keep the first selection assessment for each scheduled final checkpoint."""
        key = _seed(game_id, schedule_key, review["version"])
        path = self.root / "selection-reviews" / str(game_id) / f"{key}.json"
        if not path.is_file():
            _write(path, review | {"game_id": str(game_id), "scheduled_tipoff_at": schedule_key})

    def current(self, game):
        gid = str(game["game_id"])
        tip = timestamp(game["tipoff_at"])
        item = next((row for row in self.listing(game_id=gid, limit=12) if timestamp(row["tipoff_at"]) == tip), None)
        return self.get(item["snapshot_id"]) if item else None


def _game_config_leg(kind, game_id, team_id=None, line=0, op=">", stat=None, player_id=None):
    from src.phase42.slate import SlateLeg

    return SlateLeg(str(game_id), kind, stat=stat, threshold=line, operator=op, player_id=player_id, team_id=team_id)


def _team_legs(record):
    game = record["game"]
    summary = record["team_summary"]
    gid = game["game_id"]
    for team, side in ((game["home_team_id"], "home"), (game["away_team_id"], "away")):
        yield _game_config_leg("moneyline", gid, team)
        for spread in (-7.5, -3.5, 3.5, 7.5):
            yield _game_config_leg("spread", gid, team, spread)
        project = summary.get(f"{side}_score")
        if project is not None:
            line = floor(project) + .5
            for op in ("<", ">"):
                yield _game_config_leg("team_total", gid, team, line, op)
    total = summary.get("total")
    if total is not None:
        line = floor(total) + .5
        for threshold in (line - 5, line, line + 5):
            for op in ("<", ">"):
                yield _game_config_leg("game_total", gid, line=threshold, op=op)


def _player_legs(prop, settings, *, all_lines):
    game = prop["game"]
    for player in prop.get("players", ()):
        if player.get("state") != "analyzed" or player.get("availability") in {"out", "confirmed_unavailable"}:
            continue
        donors = player.get("donors", {})
        if not donors or not all_lines and donors.get("own_games", 0) < settings.min_player_games:
            continue
        for stat, thresholds in settings.player_lines.items():
            if stat not in donors.get("columns", ()):
                continue
            levels = thresholds
            if not all_lines:
                center = player.get("projections", {}).get(stat, {}).get("mean")
                if center is None:
                    continue
                levels = (min(thresholds, key=lambda line: abs(line - center)),)
            for line in levels:
                yield _game_config_leg("player_prop", game["game_id"], player["team_id"], line, ">", stat, player["player_id"])
                yield _game_config_leg("player_prop", game["game_id"], player["team_id"], line, "<", stat, player["player_id"])


@dataclass(frozen=True)
class _Context:
    team: dict
    player: dict


def candidate_menu(analysis, contexts, settings, quotes=()):
    """Build the bounded pregame menu from the same evidence used by live selection."""
    single_lines = defaultdict(list)
    for quote in quotes:
        if len(quote["legs"]) == 1 and quote.get("verified_actual"):
            leg = quote["legs"][0]
            single_lines[leg["game_id"]].append(_game_config_leg(leg["market_type"], leg["game_id"], leg.get("team_id"),
                                                                  leg["threshold"], leg["operator"], leg.get("stat"),
                                                                  leg.get("player_id")))

    def alternatives(context):
        teams = _team_legs(context.team)
        players = _player_legs(context.player, settings, all_lines=False)
        quoted = single_lines[context.team["game"]["game_id"]]
        return [leg for batch in zip_longest(quoted, teams, players) for leg in batch if leg is not None]

    grouped = [alternatives(context) for context in contexts]
    seen = defaultdict(int)
    seen_expressions = set()
    menu = []
    for player_index in range(max(map(len, grouped), default=0)):
        for group in grouped:
            if player_index >= len(group):
                continue
            leg = group[player_index]
            identity = leg.game_id, leg.player_id, leg.market_type
            if seen[identity] >= 2 or leg.event_key in seen_expressions:
                continue
            try:
                evidence = analysis.individual(leg)["legs"][0]
            except ValueError:
                continue
            score = evidence["probability"]
            if leg.player_id and (evidence.get("historical_support") or 0) < settings.min_player_games:
                continue
            if score is not None and .2 <= score <= .85:
                menu.append(leg)
                seen[identity] += 1
                seen_expressions.add(leg.event_key)
            if len(menu) >= settings.max_candidates:
                return menu
    return menu


def qualifies_combination(candidate, settings):
    return (settings.min_joint_probability <= candidate["probability"] <= settings.max_joint_probability
            and all(game["dependence"] != "unlinked_player_fallback" for game in candidate["per_game"]))


def statistical_candidates(analysis, contexts, settings, quotes=()):
    menu = candidate_menu(analysis, contexts, settings, quotes)
    candidates = analysis.generate(menu, lengths=settings.combination_lengths, limit=settings.max_saved_combinations * 3,
                                   max_candidates=settings.max_candidates, max_evaluations=settings.max_evaluations)
    return [candidate for candidate in candidates if qualifies_combination(candidate, settings)]


def selections_for_game(candidates, games, game_id):
    """Route every candidate to its original earliest-tipoff checkpoint."""
    return [candidate for candidate in candidates if min(
        {leg["game_id"] for leg in candidate["legs"]}, key=lambda key: (tipoff(games[key]), key)) == game_id]


class IntelligenceEngine:
    """Freeze the new research forecasts without interrupting earlier forecast ledgers."""

    def __init__(self, root, settings=None, *, environment="production", now=utc_now, advanced=None):
        from src.phase42.ledger import SlateLedger
        from src.phase42.markets import SlateOddsStore

        self.root = Path(root)
        self.config = settings or IntelligenceSettings.load()
        self.now, self.environment, self.advanced = now, environment, advanced
        self.store = IntelligenceStore(root, environment)
        self.props = AnalysisStore(root, environment)
        self.ledger = SlateLedger(root, environment=environment, now=now)
        self.odds = SlateOddsStore(root, environment=environment, now=now)
        self.player_odds = MarketStore(root, environment=environment, now=now)
        self._fit = None
        self._banks = {}
        self._signature = None
        self._advanced_day = None

    def pending_games(self):
        return self.ledger.pending_games()

    def sync(self, games):
        self.ledger.sync(games)
        return True

    def _model(self, view, at):
        from src.phase42.models import TeamScoreModel, team_history

        marks = tuple(path for commit in getattr(view, "commits", ()) for name in ("teams", "box_versions")
                      if (path := commit / f"{name}.parquet").is_file())
        key = marks, at.floor("D")
        if self._fit is None or self._fit[0] != key or at < self._fit[1]:
            self._fit = key, at, TeamScoreModel.fit(team_history(view, at), cutoff=at)
        return self._fit[2]

    def _team_record(self, view, game, at, snapshot_id, stage):
        from src.phase42.slate import _seed as _scenario_seed

        forecast = self._model(view, at).predict(game, cutoff=at)
        return {"snapshot_id": snapshot_id, "stage": stage, "game": game, "cutoff_at": at.isoformat(),
                "created_at": timestamp(self.now()).isoformat(), "team_forecast": forecast.snapshot(),
                "team_summary": forecast.summary(samples=self.config.samples, seed=_scenario_seed(
                    _seed(self.config.seed, snapshot_id), game["game_id"], "team")),
                "environment": self.environment}

    def capture(self, view, game, phase4_record, *, stage, deadline=None):
        at = timestamp(phase4_record["cutoff_at"])
        if timestamp(self.now()) >= timestamp(deadline or tipoff(game)):
            return None
        sid = phase4_record["snapshot_id"]
        existing = self.store.get(sid)
        if existing is None:
            existing = self._team_record(view, game, at, sid, stage)
            if timestamp(self.now()) >= timestamp(deadline or tipoff(game)):
                return None
            self.store.save(existing)
        return existing

    def _context(self, view, game):
        team = self.store.current(game)
        if team is None:
            now = timestamp(self.now())
            sid = -(_seed(game["game_id"], game["tipoff_at"]) % (2**62)) - 1
            try:
                team = self._team_record(view, game, now, sid, "slate")
            except ValueError:
                return None
            if timestamp(self.now()) >= tipoff(game):
                return None
            self.store.save(team)
        player = self.props.game(game["game_id"])
        if (not player or timestamp(player["game"]["tipoff_at"]) != tipoff(game)
                or timestamp(player["cutoff_at"]) > timestamp(self.now())):
            player = team | {"players": []}
        return _Context(team, player)

    def _bank(self, view, context):
        from src.phase42.models import TeamForecast
        from src.phase42.slate import game_scenarios, observed_totals

        team, player = context.team, context.player
        key = team["snapshot_id"], player["snapshot_id"]
        if key not in self._banks:
            history = observed_totals(view, player["cutoff_at"])
            self._banks[key] = game_scenarios(player, TeamForecast.from_snapshot(team["team_forecast"]),
                                            samples=self.config.samples, seed=_seed(self.config.seed, team["snapshot_id"]), history=history)
        return self._banks[key]

    def _quote(self, forecast, offers, at, *, quote=None):
        legs = forecast["legs"]
        age = self.config.quote_max_age_minutes
        if quote is None:
            exact = offers.get(quote_expression(legs), ())
            quote = next((item for item in exact if item.get("verified_actual")), exact[0] if exact else None)
        market = assess_price(forecast, quote, at=at, max_age_minutes=age)
        estimate = None
        if quote is None and len(legs) > 1:
            singles = [offers.get(quote_expression([leg]), ()) for leg in legs]
            if all(singles):
                books = {(item["provider"], item["sportsbook"]) for item in singles[0] if item.get("verified_actual")}
                for book in sorted(books):
                    matched = [next((item for item in group if (item["provider"], item["sportsbook"]) == book), None)
                               for group in singles]
                    estimate = estimate_cross_game_price(legs, matched, at=at, max_age_minutes=age)
                    if estimate is not None:
                        break
        descriptions = {"verified_quote": "Exact provider price", "reported_quote": "Reported manual price",
                        "unpriced": "No fresh exact combined quote" if len(legs) > 1 else "No fresh exact market quote"}
        return forecast | {"market_quote": quote, "market_assessment": market, "mathematical_price_estimate": estimate,
                           "market_comparison": descriptions[market["price_kind"]], "paper_testing": True}

    def _priced(self, analysis, contexts, quotes, at):
        """Score real stored packages directly instead of expecting them to be rediscovered by sampling."""
        options = self.config
        found = {}
        for quote in quotes:
            if not quote.get("verified_actual") or not 2 <= len(quote["legs"]) <= 5:
                continue
            try:
                forecast = analysis.evaluate(quote["legs"])
            except ValueError:
                continue
            if not qualifies_combination(forecast, options) or any(
                leg["market_type"] == "player_prop" and (leg.get("historical_support") or 0) < options.min_player_games
                for leg in forecast["legs"]
            ):
                continue
            marked = self._quote(self._provenance(forecast, contexts), {}, at, quote=quote)
            if marked["market_assessment"]["price_kind"] != "verified_quote":
                continue
            key = quote_expression(marked["legs"]), quote["provider"], quote["sportsbook"]
            previous = found.get(key)
            if previous is None or marked["market_assessment"]["decimal_odds"] > previous["market_assessment"]["decimal_odds"]:
                found[key] = marked
        return sorted(found.values(), key=lambda row: (-min(leg.get("historical_support") or 0 for leg in row["legs"]),
                                                       quote_expression(row["legs"])))

    def _offers(self, slate, at):
        options = self.config
        quotes = self.odds.available(slate, at, max_age_minutes=options.quote_max_age_minutes,
                                     limit=max(200, options.max_evaluations))
        for game in slate:
            gid, tip = game["game_id"], game["tipoff_at"]
            for record in self.player_odds.quotes(game_id=gid, cutoff=at):
                quote = player_market_quote(record)
                state = quote_state(quote, at, max_age_minutes=options.quote_max_age_minutes, tipoffs={gid: tip})
                if state == "reported" or state == "current" and not self.player_odds.quote_issue(
                    record, at, options.quote_max_age_minutes,
                ):
                    quotes.append(quote)
        return quotes

    def _provenance(self, forecast, contexts):
        inputs = {}
        for game_id in forecast["game_ids"]:
            context = contexts[game_id]
            team_id = context.team["snapshot_id"]
            inputs[game_id] = {"team_snapshot": team_id, "player_snapshot": context.player["snapshot_id"]
                               if context.player.get("players") else None}
        return forecast | {"policy_version": POLICY, "input_snapshots": inputs,
                           "simulation_samples": self.config.samples, "simulation_seed": self.config.seed}

    def run_slate(self, view, games, service, *, final_jobs=()):
        from src.phase42.slate import SlateAnalysis
        from src.phase46.selection import review_selection, summarize_reviews

        at = timestamp(self.now())
        eligible = [game for game in games.values() if game["status"] == "scheduled" and game.get("tipoff_at")
                    and not game.get("actual_tipoff_at") and at < tipoff(game)]
        if not eligible:
            return {}
        eligible.sort(key=tipoff)
        day = at.tz_convert(service.phase1.timezone).date()
        slate = [game for game in eligible if tipoff(game).tz_convert(service.phase1.timezone).date() == day]
        slate = (slate or [game for game in eligible if tipoff(game).tz_convert(service.phase1.timezone).date() ==
                           tipoff(eligible[0]).tz_convert(service.phase1.timezone).date()])[:self.config.max_slate_games]
        target_jobs = {job.game_id: job for job in final_jobs}
        for game in eligible:
            if game["game_id"] in target_jobs and game not in slate:
                slate.append(game)
        options = self.config
        quotes = self._offers(slate, at)
        offers = defaultdict(list)
        for quote in quotes:
            offers[quote_expression(quote["legs"])].append(quote)
        snapshot_keys = tuple((game["game_id"], game["tipoff_at"],
                               tuple(item["snapshot_id"] for item in self.props.listing(game_id=game["game_id"], limit=1)))
                              for game in slate)
        fingerprint = snapshot_keys, tuple(quote.get("quote_id") or (quote_expression(quote["legs"]), quote["retrieved_at"])
                                            for quote in quotes)
        if fingerprint == self._signature and not final_jobs:
            return {}
        contexts = [item for game in slate if (item := self._context(view, game)) is not None]
        if not contexts:
            return {}
        keep = {(item.team["snapshot_id"], item.player["snapshot_id"]) for item in contexts}
        self._banks = {key: value for key, value in self._banks.items() if key in keep}
        analysis = SlateAnalysis([self._bank(view, item) for item in contexts])
        context_by_game = {item.team["game"]["game_id"]: item for item in contexts}
        players = {(str(item.team["game"]["game_id"]), player["player_id"]): player
                   for item in contexts for player in item.player.get("players", ())}

        def reviewed(item):
            return item | {"selection_review": review_selection(item, players, min_player_games=options.min_player_games)}

        candidates = [reviewed(self._quote(self._provenance(item, context_by_game), offers, at))
                      for item in statistical_candidates(analysis, contexts, options, quotes)]
        market_candidates = [reviewed(item) for item in self._priced(analysis, context_by_game, quotes, at)]
        def target_price(candidate):
            return in_target_range(candidate["market_assessment"], options.target_american_min, options.target_american_max)

        best_target = {}
        for candidate in market_candidates:
            if len(candidate["legs"]) not in options.combination_lengths or not target_price(candidate):
                continue
            key = quote_expression(candidate["legs"])
            previous = best_target.get(key)
            if previous is None or candidate["market_assessment"]["decimal_odds"] > previous["market_assessment"]["decimal_odds"]:
                best_target[key] = candidate
        priced = list(best_target.values())[:options.max_saved_combinations]
        eligible_unpriced = [candidate for candidate in candidates
                             if candidate["market_assessment"]["price_kind"] != "verified_quote" or target_price(candidate)]
        saved_pool = {quote_expression(item["legs"]): item for item in [*eligible_unpriced, *priced]}
        for gid, job in target_jobs.items():
            if gid not in context_by_game:
                continue
            deadline = min(final_deadline(job, service), tipoff(games[gid]))
            if timestamp(self.now()) >= deadline:
                continue
            item = context_by_game[gid]
            singles = [*(_team_legs(item.team)), *(_player_legs(item.player, options, all_lines=True)
                                                    if item.player.get("stage") == "final" else ())]
            individual = []
            for leg in singles:
                try:
                    item = analysis.individual(leg)
                except ValueError:
                    continue
                item = self._provenance(item, context_by_game)
                individual.append(self._quote(item, offers, at))
            self.ledger.save_many(slate, individual, mode="individual", selection_deadline=deadline)
            chosen = selections_for_game(saved_pool.values(), games, gid)
            chosen.sort(key=lambda candidate: not target_price(candidate))
            captured = timestamp(self.now())
            if captured < deadline:
                selected = chosen[:options.max_saved_combinations]
                if selected:
                    self.ledger.save_many(slate, selected, mode="shadow", selection_deadline=deadline)
                try:
                    self.store.save_selection_review(gid, games[gid]["tipoff_at"], summarize_reviews(selected) | {
                        "recorded_at": captured.isoformat(), "deadline": deadline.isoformat(),
                        "reason_by_condition_set": [{"conditions": [leg["leg_id"] for leg in item["legs"]],
                                                     "review": item["selection_review"]} for item in selected],
                    })
                except OSError as error:
                    LOG.warning("Unable to archive selection review for %s: %s", gid, error)
        visible = candidates[:options.max_saved_combinations]
        assessed = {quote_expression(item["legs"]): item for item in [*visible, *market_candidates]}
        feed = {"at": timestamp(self.now()).isoformat(), "environment": self.environment,
                "day": tipoff(slate[0]).tz_convert(service.phase1.timezone).date().isoformat(),
                "forecasts": {key: item.team["team_summary"] for key, item in context_by_game.items()},
                "candidates": visible, "priced_candidates": priced,
                "market_candidates": market_candidates,
                "selection_reliability": summarize_reviews(assessed.values()),
                "target_american_odds": [options.target_american_min, options.target_american_max],
                "policy_version": POLICY}
        self.store.save_slate(feed)
        self._signature = fingerprint
        return feed

    def collect(self, view, game_ids, *, deadline=None, local_day=None, recover=False):
        from src.phase1.config import season_for

        if not self.config.auto_collect_advanced or self.advanced is None or not (game_ids or recover):
            return None
        now = timestamp(self.now())
        day = local_day or now.tz_convert("America/Chicago").date()
        if day == self._advanced_day or deadline is not None and now >= timestamp(deadline):
            return None
        if not recover:
            boxes = latest(view.read("box_versions"), ["game_id"])
            if boxes.empty or not (game_ids := set(game_ids) & set(boxes.game_id)):
                return None
        self._advanced_day = day
        return self.advanced.collect_published(
            season_for(day),
            limit=max(self.config.advanced_games_per_cycle, 80 if recover else 30),
            deadline=deadline, already_locked=True,
        )

    def settle(self, view, versions):
        seen = self.ledger.evaluated_revisions()
        watched = set(self.ledger.pending_games()) | set(seen)
        relevant = {key: versions[key] for key in versions.keys() & watched if versions[key] != seen.get(key)}
        if not relevant:
            return 0
        schedule = latest(view.read("games"), ["game_id"])
        players, teams = view.read("players"), view.read("teams")
        count = 0
        for game in rows(schedule.loc[schedule.game_id.isin(relevant) & schedule.status.eq("final")]):
            gid = game["game_id"]
            revision = relevant[gid]
            p = rows(players.loc[players.game_id.eq(gid) & players.revision.eq(revision)]) if not players.empty else []
            t = rows(teams.loc[teams.game_id.eq(gid) & teams.revision.eq(revision)]) if not teams.empty else []
            if p and t:
                count += self.ledger.settle(game, revision, players=p, teams=t) or 0
        return count
