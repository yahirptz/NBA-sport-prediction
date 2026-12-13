"""Build and save shared-sample player analyses at the service's pregame windows."""
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
import pandas as pd

from src.phase1.pipeline import rows
from src.phase1.storage import latest, timestamp, utc_now
from src.phase2.prediction import _roster
from src.phase3.distribution import JointForecast, OutcomeDistribution, SUPPORTED_TARGETS, history_from_view
from src.phase4.config import POLICY_VERSION
from src.phase4.joint import MODEL_VERSIONS, PHASE3_METHOD, PHASE4_METHOD, JointAnalysis, PropLeg, combination_issues
from src.phase4.market_pricing import fair_decimal_odds, implied_probability, market_no_vig, quote_freshness, theoretical_ev
from src.phase4.markets import MarketCollector, MarketStore
from src.phase4.paper import PaperLedger
from src.phase4.recommendations import RecommendationEvidence, assess_player, policy_record, select_recommendations, validated_projections
from src.phase4.registry import JointRegistry

MARKET_WINDOWS = {"initial", "two_hours", "one_hour", "lineups", "last_external"}
UNAVAILABLE = {"confirmed_unavailable", "out"}
EXCLUDED = {"ambiguous_roster_membership", "inactive_roster", "missing_player_identity"}


def _encode(value):
    return json.dumps(value, default=str, allow_nan=False, ensure_ascii=False).encode()


class AnalysisStore:
    """Keep one immutable, compressed analysis per original forecast snapshot."""

    def __init__(self, root, environment="production"):
        name = "analyses.sqlite3" if environment == "production" else "simulation-analyses.sqlite3"
        self.path = Path(root) / "phase4" / name

    def save(self, record):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS analyses (
                snapshot_id INTEGER PRIMARY KEY, game_id TEXT NOT NULL, tipoff_at TEXT NOT NULL,
                stage TEXT NOT NULL, cutoff_at TEXT NOT NULL, body BLOB NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS by_game ON analyses (game_id, tipoff_at, snapshot_id)")
            db.execute("INSERT OR IGNORE INTO analyses VALUES (?, ?, ?, ?, ?, ?)",
                       (record["snapshot_id"], record["game"]["game_id"], record["game"]["tipoff_at"],
                        record["stage"], record["cutoff_at"], zlib.compress(_encode(record))))

    def _read(self, query, args=()):
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path, timeout=15)) as db:
            if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='analyses'").fetchone() is None:
                return []  # A first-time writer can exit before committing the schema.
            db.row_factory = sqlite3.Row
            return db.execute(query, args).fetchall()

    def listing(self, *, game_id=None, limit=100):
        where, args = ("WHERE game_id = ?", (str(game_id),)) if game_id else ("", ())
        return [dict(row) for row in self._read(
            f"SELECT snapshot_id, game_id, tipoff_at, stage, cutoff_at FROM analyses {where} "
            "ORDER BY tipoff_at DESC, snapshot_id DESC LIMIT ?", (*args, limit))]

    def get(self, snapshot_id):
        found = self._read("SELECT body FROM analyses WHERE snapshot_id = ?", (snapshot_id,))
        return json.loads(zlib.decompress(found[0][0])) if found else None

    def game(self, game_id):
        matches = self.listing(game_id=game_id, limit=1)
        return self.get(matches[0]["snapshot_id"]) if matches else None


def _donors(forecast):
    cols = [*forecast.available_targets, "game_id", "day", "available_at"]
    draws = forecast.draws.reindex(columns=cols)
    return {"columns": cols, "data": json.loads(draws.to_json(
                orient="values", date_format="iso", date_unit="ns", double_precision=15)),
            "weights": forecast.weights.tolist(), "own_games": forecast.own_games, "pooled_games": forecast.pooled_games}


def replay_player(record, player_id, *, simulations=None, seed=None, method=None):
    """Use the saved point-in-time donors for arbitrary thresholds, with no external calls."""
    player = next((row for row in record["players"] if row["player_id"] == int(player_id)), None)
    if player is None or not player.get("donors"):
        raise ValueError("This player has no usable joint forecast in the saved snapshot")
    donors = player["donors"]
    data = pd.DataFrame(donors["data"], columns=donors["columns"])
    data["day"] = pd.to_datetime(data.day, format="mixed")
    data["available_at"] = pd.to_datetime(data.available_at, format="mixed", utc=True)
    forecast = JointForecast(data, np.array(donors["weights"]), record["cutoff_at"], player["player_id"],
                             donors["own_games"], donors["pooled_games"])
    return JointAnalysis(forecast, game_id=record["game"]["game_id"], simulations=simulations or record["simulations"],
                         seed=player["seed"] if seed is None else seed, method=method or record["method"],
                         context=player["context"])


def roster_for_games(view, games, cutoff):
    """Reuse the predictor's latest point-in-time roster selection for provider matching."""
    teams = {(game[f"{side}_team_id"], game["season"]) for game in games for side in ("home", "away")}
    return [row for team, season in sorted(teams) for row in rows(_roster(view, team, season, cutoff))
            if row.get("active") is not False]


def _minutes(player, forecast):
    estimates = player.get("context_features", {}).get("phase3_projections", {}).get("regression:minutes", [])
    accepted = next((item for item in estimates if item.get("role") == "champion"), None)
    if accepted is not None:
        return accepted | {"source": "phase3_champion"}
    summary = forecast.summary("minutes")
    return {"source": "weighted_observed_minutes", "role": "reference", "expected": summary["mean"],
            "median": summary["median"], "lower": summary["lower"], "upper": summary["upper"],
            "interval_level": summary["interval"],
            "unpromoted_versions": [item["version"] for item in estimates if item.get("role") == "shadow"]}


def _candidate_legs(analysis, levels, offers):
    primary = []
    alternate = []
    for quote in offers:
        # Live single-player quotes can seed the search, even without a matching multi-leg price.
        if len(quote["legs"]) == 1 and quote["status"] == "active":
            alternate.append(PropLeg.parse(quote["legs"][0]))
    for stat, lines in levels.items():
        options = [(PropLeg(stat, op, line), analysis.threshold(stat, line, op)["probability"])
                   for line in lines for op in (">", "<")]
        best = min(options, key=lambda item: abs(.64 - item[1]))
        if 0 < best[1] < 1:
            primary.append(best[0])
    alternates = sorted(set(alternate), key=lambda leg: abs(.64 - analysis.threshold(
        leg.stat, leg.line, leg.operator)["probability"]))
    # Reserve room for both common model-generated thresholds and offered alternatives.
    return list(dict.fromkeys([*primary[:6], *alternates[:4], *primary[6:]]))


def _matching_offers(offers, player, game):
    return [quote for quote in offers if quote["team_id"] == player["team_id"]
            and quote["opponent_id"] == player["opponent_id"]
            and timestamp(quote["tipoff_at"]) == timestamp(game["tipoff_at"])]


def describe_price(result, offers, store, cutoff, max_age):
    matches = [quote for quote in offers if quote["legs"] == result["legs"]]
    priced = next((quote for quote in matches if not store.quote_issue(
        quote, cutoff, max_age, require_settlement=True)), None)
    quote = priced or (matches[0] if matches else None)
    settlement = result["settlement"]
    conditional_refund = settlement["all_void"]
    fair = fair_decimal_odds(result["probability"], push_probability=conditional_refund)
    estimate, conservative = None, None
    issue = "no_exact_combination_quote" if quote is None else store.quote_issue(
        quote, cutoff, max_age, require_settlement=True)
    if priced is not None:
        rules = priced["settlement_rules"]
        if rules.get("combination_push_policy") == "refund":
            conditional_refund = result["settlement_any_push"]
        elif settlement["reduced"] > 0 or (result["settlement_any_push"] > 0
                                          and rules.get("combination_push_policy") != "losing_leg_controls"):
            issue = "partial_settlement_unsupported"
        if issue is None:
            fair = fair_decimal_odds(result["probability"], push_probability=conditional_refund)
            estimate = theoretical_ev(priced["decimal_odds"], result["probability"], conditional_refund)
            # Treat lower support estimates as sensitivity checks, not calibrated lower bounds on profit.
            lower = min(result["mc_interval"][0], result["donor_interval"][0], result["probability"])
            conservative = theoretical_ev(priced["decimal_odds"], lower, conditional_refund)
    return {"quote": quote, "market_state": quote_freshness(quote, cutoff, max_age), "price_issue": issue,
            "fair_decimal_odds": fair, "fair_odds_assumption": (
                "conditional_on_playing_with_documented_push_policy" if estimate is not None else
                "conditional_on_playing_all_legs_must_hit_all_pushes_refund"),
            "implied_probability": implied_probability(quote["decimal_odds"]) if quote and quote["decimal_odds"] else None,
            "theoretical_ev": estimate, "conservative_ev_sensitivity": conservative,
            "quote_max_age_minutes": max_age}


def _price_cards(quotes, eligible_offers, cutoff, max_age):
    groups = defaultdict(list)
    for quote in eligible_offers:
        if len(quote["legs"]) == 1:
            leg = quote["legs"][0]
            groups[(quote["provider"], quote["sportsbook"], quote["market_category"], leg["stat"], leg["threshold"])].append(quote)
    paired = {}
    for offers in groups.values():
        if len(offers) == 2 and (data := market_no_vig(*offers, at=cutoff, max_age_minutes=max_age)):
            paired[offers[0]["quote_id"]] = data["first_no_vig"]
            paired[offers[1]["quote_id"]] = data["second_no_vig"]
    return [quote | {"freshness": quote_freshness(quote, cutoff, max_age),
                     "no_vig_probability": paired.get(quote["quote_id"])} for quote in quotes]


class PropEngine:
    """Optional local prop stage inside the existing Phase 2/3 worker."""

    def __init__(self, root, settings, *, environment="production", now=utc_now, market_collector=None):
        self.settings, self.environment, self.now = settings, environment, now
        self.selection_config = {"selection": asdict(settings.selection), "thresholds": settings.thresholds,
                                 "max_quote_age_minutes": settings.max_quote_age}
        config_digest = sha256(json.dumps(self.selection_config, sort_keys=True).encode()).hexdigest()[:12]
        self.policy_version = f"{POLICY_VERSION}:{config_digest}"
        self.analyses = AnalysisStore(root, environment)
        self.paper = PaperLedger(root, environment=environment, now=now)
        self.markets = MarketStore(root, environment=environment, now=now)
        self.registry = JointRegistry(root, environment=environment, now=now, policy=settings.promotion)
        self.recommendation_policy = policy_record(settings.recommendations)
        self.recommendation_evidence = (RecommendationEvidence(root, environment, settings.recommendations)
                                        if settings.recommendations.enabled else None)
        self.market_collector = market_collector
        self._history = None
        self._evaluation_key = None

    def sync(self, games):
        if any(game["status"] in {"canceled", "postponed", "in_progress", "final"} for game in games):
            self._evaluation_key = None
        return self.paper.sync_games(games)

    def miss(self, game, reason):
        return self.paper.miss(game, reason)

    def pending_games(self):
        return self.paper.pending_game_ids()

    def refresh(self, view, jobs, *, final_minutes, stop_before=None):
        if self.market_collector is None:
            return None
        now = timestamp(self.now())
        ids = {job.game_id: job.schedule_key for job in jobs if job.stage in MARKET_WINDOWS}
        if not ids:
            return None
        schedule = latest(view.read("games"), ["game_id"])
        games = [game for game in rows(schedule) if game["game_id"] in ids and game["status"] == "scheduled"
                 and game.get("tipoff_at") and timestamp(game["tipoff_at"]).isoformat() == ids[game["game_id"]]
                 and now < timestamp(game["tipoff_at"]) - timedelta(minutes=final_minutes)]
        if not games:
            return None
        cutoff = min(timestamp(game["tipoff_at"]) - timedelta(minutes=final_minutes) for game in games)
        if stop_before is not None:
            cutoff = min(cutoff, stop_before)
        options = {"stop_before": cutoff} if isinstance(self.market_collector, MarketCollector) else {}
        return self.market_collector.refresh(games, roster_for_games(view, games, now), cutoff=now, **options)

    def _distribution(self, view, cutoff):
        files = tuple(path for commit in getattr(view, "commits", ()) for name in ("players", "box_versions")
                      if (path := commit / f"{name}.parquet").is_file())
        cached = self._history
        if not files or cached is None or cached[0] != files or cutoff < cached[1]:
            history = history_from_view(view, cutoff)
            # A fitted view can only see its immutable revisions. Each forecast still filters by cutoff.
            distribution = OutcomeDistribution.fit(history, cutoff=cutoff)
            self._history = files, cutoff, distribution
        else:
            distribution = cached[2]
            distribution.cutoff = cutoff
        return distribution

    def _player(self, game, player, distribution, quotes, cutoff, method, team_freshness, *, freshness=None, recent=None):
        info = {key: player.get(key) for key in ("player_id", "player_name", "team", "team_id", "opponent", "opponent_id",
                                                "home", "availability", "injury_status", "eligibility", "reason",
                                                "data_warnings", "missing_inputs", "latest_appearance_date")}
        if player.get("availability") in UNAVAILABLE or player.get("reason") in EXCLUDED:
            return info | {"state": "excluded", "combinations": []}
        current_report = (team_freshness.get("injury_report_at") and not team_freshness.get("injury_report_is_stale")
                          and team_freshness.get("injury_submission_status") != "not_yet_submitted")
        info["availability_evidence"] = ("not_listed_on_current_team_report" if player.get("availability") == "missing"
                                         and current_report else player.get("availability"))
        context = {"home": player.get("home"), "opponent_id": player["opponent_id"]}
        source = player.get("context_features", {})
        approved = next((item.get("expected") for item in source.get("phase3_projections", {}).get("regression:minutes", [])
                         if item.get("role") == "champion"), None)
        projections = {} if approved is None else {"minutes": approved}
        try:
            forecast = distribution.forecast(player["player_id"], cutoff=cutoff, context=context, projections=projections)
        except ValueError as error:
            return info | {"state": "insufficient_support", "reason": str(error), "combinations": []}
        minutes = _minutes(player, forecast)
        features = ("recent_start_fraction", "recent_minutes_mean_10", "recent_appearances_last_7d",
                    "recent_minutes_last_7d", "recent_team_change", "rest_days", "days_rest", "back_to_back",
                    "confirmed_unavailable_teammate_ids", "uncertain_teammates", "lineup_status", "expected_starter",
                    "opponent_points_allowed_10", "opponent_rebounds_allowed_10", "opponent_assists_allowed_10")
        context |= {key: source[key] for key in features if source.get(key) is not None}
        context |= {"availability": player.get("availability"), "availability_evidence": info["availability_evidence"],
                    "minutes_source": minutes["source"]}
        config = self.settings
        material = f"{config.seed}|{game['game_id']}|{player['player_id']}|{cutoff.isoformat()}"
        seed = int.from_bytes(sha256(material.encode()).digest()[:8], "big")
        joint = JointAnalysis(forecast, game_id=game["game_id"], simulations=config.simulations,
                              seed=seed, method=method, context=context)
        matches = _matching_offers(quotes, player, game)
        eligible_offers = [quote for quote in matches if not self.markets.quote_issue(quote, cutoff, config.max_quote_age)]
        policy = config.selection
        candidates = joint.generate(_candidate_legs(joint, config.thresholds, eligible_offers), leg_counts=policy.leg_counts,
                                    max_candidates=policy.max_candidates, max_combinations=policy.max_combinations)
        found = {tuple(PropLeg.parse(leg) for leg in entry["legs"]) for entry in candidates}
        for quote in matches:
            legs = tuple(sorted(PropLeg.parse(leg) for leg in quote["legs"]))
            if (len(legs) in policy.leg_counts and legs not in found and not combination_issues(legs)
                    and len(candidates) < policy.max_combinations * 2):
                candidates.append(joint.evaluate(legs))
                found.add(legs)
        combinations = [self._annotate(result, matches, cutoff, info) for result in candidates]
        summary = joint.player_summary()
        correlations = json.loads(joint.correlations().to_json(double_precision=10))
        record = summary | info | {"state": "analyzed", "context": context, "seed": seed, "minutes_source": minutes,
                                   "validated_projections": validated_projections(player), "combinations": combinations,
                                   "markets": _price_cards(matches, eligible_offers, cutoff, config.max_quote_age),
                                   "correlations": correlations, "donors": _donors(forecast)}
        research_counts = [row for row in player.get("predictions", ())
                           if row.get("kind") == "shadow" and row.get("paired_model_version") and row.get("distribution")]
        if research_counts:
            record["distribution_shadows"] = [{field: row[field] for field in
                                               ("target", "threshold", "operator", "probability", "model_version",
                                                "model_family", "calibration_method", "distribution")}
                                              for row in research_counts]
        record["individual_predictions"] = assess_player(record, player, forecast, game, cutoff, freshness or {},
                                                         config.recommendations, config.thresholds,
                                                         evidence=self.recommendation_evidence, recent=recent)
        return record

    def _annotate(self, result, offers, cutoff, player):
        result |= describe_price(result, offers, self.markets, cutoff, self.settings.max_quote_age)
        policy = self.settings.selection
        uncertainty = result["donor_interval"][1] - result["donor_interval"][0]
        checks = [(result["own_games"] < policy.min_history, "insufficient_player_history"),
                  (result["effective_n"] < policy.min_effective_n, "insufficient_weighted_support"),
                  (uncertainty > policy.max_interval_width, "wide_model_support_interval"),
                  (result["probability"] < policy.min_probability, "below_probability_floor")]
        support_reasons = [reason for condition, reason in checks if condition]
        ev = result["conservative_ev_sensitivity"]
        paper_reasons = [*support_reasons]
        if player.get("availability_evidence") in {"uncertain", "missing", None}:
            paper_reasons.append("participation_uncertain")
        if set(player.get("data_warnings") or ()) & {"stale_roster", "stale_player_history", "stale_injury_report"}:
            paper_reasons.append("stale_player_context")
        if (policy.require_actual_quote or ev is not None) and (ev is None or ev < policy.min_market_ev):
            paper_reasons.append("market_comparison_below_policy" if ev is not None else result["price_issue"])
        drivers = [f"{result['own_games']} prior appearances", f"Minutes source: {result['input_context']['minutes_source']}"]
        if result["overlapping_statistics"]:
            drivers.append("Legs share box-score components")
        delta = result["probability"] - result["independence"]
        if abs(delta) >= .02:
            direction = "above" if delta > 0 else "below"
            drivers.append(f"Joint estimate is {abs(delta):.1%} {direction} the independence baseline")
        return result | {"support_reasons": support_reasons, "paper_reasons": paper_reasons, "drivers": drivers}

    def _selections(self, players, active_version):
        policy = self.settings.selection
        choices, shadows = [], []
        for player in players:
            context = {key: player[key] for key in ("player_id", "player_name", "team_id", "team", "opponent_id",
                                                   "opponent", "availability", "eligibility")}
            shadow_lengths = Counter()
            for item in player.get("combinations", []):
                size = len(item["legs"])
                if item["support_reasons"] or item["model_version"] != MODEL_VERSIONS[PHASE4_METHOD]:
                    continue
                selection = item | context | {"policy_version": self.policy_version, "mode": "shadow",
                                              "selection_reason": "eligible_for_paired_prospective_evaluation"}
                if sum(shadow_lengths.values()) < policy.max_shadow_per_player and not shadow_lengths[size]:
                    base = item["phase3_reference"]
                    phase3_probability = item["phase3_joint"]
                    refund = base["settlement"]["all_void"]
                    reference = selection | base | {
                        "model_version": MODEL_VERSIONS[PHASE3_METHOD], "method": PHASE3_METHOD,
                        "model_parameters": {"own_history_mix": 0.0}, "probability": phase3_probability,
                        "model_probability": phase3_probability, "status": "reference", "theoretical_ev": None,
                        "fair_decimal_odds": fair_decimal_odds(phase3_probability, refund),
                        "fair_odds_assumption": "conditional_on_playing_all_legs_must_hit_all_pushes_refund",
                        "push_probability": refund + base["settlement"]["reduced"],
                        "mc_interval": None, "donor_interval": None, "simulations": None, "seed": None,
                        "conservative_ev_sensitivity": None, "drivers": [], "support_reasons": [],
                        "paper_reasons": [], "selection_reason": "matched_phase3_reference",
                    }
                    shadows.extend((selection, reference))
                    shadow_lengths[size] += 1
                if item["model_version"] == active_version and not item["paper_reasons"]:
                    choices.append(selection | {"mode": "paper", "status": "champion",
                                                "selection_reason": "promoted_version_and_selection_policy"})
        selected = []
        per_player = Counter()
        for item in sorted(choices, key=lambda row: (row["conservative_ev_sensitivity"] is not None,
                                                     row["conservative_ev_sensitivity"] or 0,
                                                     row["donor_interval"][0]), reverse=True):
            if len(selected) == policy.max_paper_per_game:
                break
            if per_player[item["player_id"]] < policy.max_paper_per_player:
                selected.append(item)
                per_player[item["player_id"]] += 1
        return selected, shadows

    def analyze(self, view, game, batch, snapshot_id, *, stage, captured_at, deadline=None):
        previous = self.analyses.get(snapshot_id)
        if previous is not None:
            if stage == "final":
                self._freeze(previous, deadline)
            return previous
        record = self.build_record(view, game, batch, captured_at=captured_at, stage=stage,
                                   snapshot_id=snapshot_id, deadline=deadline)
        if stage == "final":
            active = record["champion"]
            paper, shadow = self._selections(record["players"], active)
            record["final_selections"] = paper + shadow
            record["selection_reason"] = ("selection_policy_passed" if paper else
                                         "no_validated_joint_champion" if active is None else "no_eligible_paper_selection")
        if timestamp(self.now()) >= timestamp(deadline or game["tipoff_at"]):
            raise ValueError("The prop analysis closed before it could be recorded")
        self.analyses.save(record)
        if stage == "final":
            self._freeze(record, deadline)
        return record

    def build_record(self, view, game, batch, *, captured_at, stage="preview", snapshot_id=None, deadline=None):
        """Run the local forecast path with the same cutoff rules and no writes."""
        cutoff = timestamp(batch.context.get("data_cutoff_at", captured_at))
        if (game.get("status") != "scheduled" or game.get("actual_tipoff_at") or cutoff > timestamp(captured_at)
                or timestamp(self.now()) >= timestamp(deadline or game["tipoff_at"])):
            raise ValueError("The saved pregame input or final prop analysis window is closed")
        distribution = self._distribution(view, cutoff)
        offers = defaultdict(list)
        for quote in self.markets.quotes(game_id=game["game_id"], cutoff=cutoff):
            offers[quote["player_id"]].append(quote)
        active = self.registry.active()
        method = PHASE4_METHOD
        players = []
        teams = batch.context.get("teams", {})
        recent = self.recommendation_evidence.recent(cutoff) if self.recommendation_evidence else None
        for player in batch.players:
            if timestamp(self.now()) >= timestamp(deadline or game["tipoff_at"]):
                raise ValueError("The player analysis exceeded its pregame deadline")
            players.append(self._player(game, player, distribution, offers[player["player_id"]], cutoff, method,
                                        teams.get(str(player["team_id"]), {}), freshness=batch.context, recent=recent))
        return {"game": game, "snapshot_id": snapshot_id, "stage": stage, "cutoff_at": cutoff.isoformat(),
                "created_at": timestamp(self.now()).isoformat(), "environment": self.environment,
                "method": method, "model_version": MODEL_VERSIONS[method], "champion": active,
                "phase2_input_hash": batch.input_hash, "freshness": batch.context, "policy_version": self.policy_version,
                "selection_policy": self.selection_config,
                "simulations": self.settings.simulations, "players": players,
                "recommendation_policy": self.recommendation_policy,
                "recommendations": select_recommendations(players, self.settings.recommendations),
                "market_collection": self.markets.collection_status(game["game_id"], cutoff=cutoff)}

    def _freeze(self, record, deadline):
        paper_count = sum(row["mode"] == "paper" for row in record["final_selections"])
        self.paper.save_final(record["game"], record["final_selections"], cutoff_at=record["cutoff_at"], deadline=deadline,
                              reason=record["selection_reason"], audit={
                                  "analysis_id": record["snapshot_id"], "model_version": record["model_version"],
                                  "phase2_input_hash": record["phase2_input_hash"], "policy_version": record["policy_version"],
                                  "selection_policy": record.get("selection_policy"),
                                  "paper_count": paper_count, "player_states": dict(Counter(
                                      row["state"] for row in record["players"])), "freshness": record["freshness"],
                              })

    def settle(self, view, versions):
        games = self.paper.games()
        ids = {row["game_id"] for row in games if row["snapshot_id"] is not None}
        revisions = self.paper.latest_evaluated_revisions()
        relevant = {key: versions[key] for key in ids & versions.keys() if versions[key] != revisions.get(key)}
        count = 0
        if relevant:
            schedule = latest(view.read("games"), ["game_id"])
            boxes = view.read("players")
            labels = latest(view.read("box_versions"), ["game_id"])
            metadata = {row["game_id"]: row for row in rows(labels.loc[labels.game_id.isin(relevant)])}
            for game in rows(schedule.loc[schedule.game_id.isin(relevant) & schedule.status.eq("final")]):
                game_id = game["game_id"]
                matching = boxes.loc[boxes.game_id.eq(game_id) & boxes.revision.eq(relevant[game_id])]
                if not matching.empty:
                    count += self.paper.settle(game, metadata[game_id], rows(matching))
        if self.environment == "production":
            key = tuple(sorted(self.paper.latest_evaluated_revisions().items()))
            if key != self._evaluation_key:
                self.registry.review(self.paper)
                self._evaluation_key = key
        return count
