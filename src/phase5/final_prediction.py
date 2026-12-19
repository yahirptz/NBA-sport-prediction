"""Prepare and select a final paper combination from frozen statistical simulations."""

from collections import defaultdict
from dataclasses import replace
from itertools import zip_longest
from math import isfinite, prod
from numbers import Real

from src.phase1.storage import timestamp
from src.phase42.models import TeamForecast
from src.phase42.service import _player_legs, _seed, _team_legs, qualifies_combination
from src.phase42.slate import SlateAnalysis, combination_issues, game_scenarios, observed_totals
from src.phase43.odds import assess_price
from src.phase46.selection import review_selection


VALIDATED = {"validated_production", "champion", "frozen_reference", "adaptive_champion"}
JOINT_SLOTS = {"quick": 2, "deep": 3, "maximum": 4}
UNCERTAIN = {"probable", "questionable", "doubtful", "uncertain", "missing", "unknown", "not_yet_submitted"}
AVAILABLE = {"available", "confirmed_available", "not_listed_on_current_team_report"}
SETTLEMENT = "phase5-verified-revision: full hit only if all legs win, with recorded push and void outcomes"


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def lengths(request):
    preferred = request.get("leg_count")
    return tuple(range(preferred, 1, -1)) if preferred else (2, 3, 4, 5)


def count_key(leg):
    return leg["stat"] if leg["market_type"] == "player_prop" else leg["market_type"]


def leg_allowed(leg, request):
    player = leg["market_type"] == "player_prop"
    scope = request.get("research_scope", "both")
    key = count_key(leg)
    categories = request.get("categories") or ()
    return ((scope == "both" or player == (scope == "player")) and (not categories or key in categories)
            and key not in (request.get("excluded_categories") or ()))


def in_probability_range(probability, request):
    low, high = request.get("probability_range", (0.0, 1.0))
    return _number(probability) and low <= probability <= high


def coherent_probability(forecast, *, require_marginals=True):
    """Check bounds for the all-conditions-win event using its original point estimates."""
    probability = forecast.get("probability")
    legs = forecast.get("legs") or ()
    if not all(isinstance(leg, dict) for leg in legs):
        return False
    marginals = [leg.get("probability") for leg in legs]
    if not _number(probability) or not 0 <= probability <= 1 or not legs:
        return False
    if not any(value is not None for value in marginals) and not require_marginals:
        return True
    if any(not _number(value) or not 0 <= value <= 1 for value in marginals):
        return False
    tolerance = 1e-6
    lower = max(0, sum(marginals) - len(marginals) + 1)
    if not lower - tolerance <= probability <= min(marginals) + tolerance:
        return False
    independent = forecast.get("independence_probability", forecast.get("independence"))
    if independent is not None and (not _number(independent) or abs(independent - prod(marginals)) > tolerance):
        return False
    for row in [forecast, *legs]:
        win, push, loss = (row.get(key) for key in ("probability", "push_probability", "loss_probability"))
        amounts = [value for value in (win, push, loss) if value is not None]
        if any(not _number(value) or not 0 <= value <= 1 for value in amounts) or sum(amounts) > 1 + tolerance:
            return False
        if len(amounts) == 3 and abs(sum(amounts) - 1) > tolerance:
            return False
    return True


def validated_model(model):
    """Require an endorsed, calibrated joint model and an unchanged validated price on each leg."""
    review = model.get("selection_review") or {}
    calibration = model.get("joint_calibration") or {}
    legs = model.get("legs") or ()
    return (model.get("validation_status") in VALIDATED and review.get("status") == "endorsed"
            and not review.get("reasons") and bool(legs)
            and (model.get("probability_calibrated") is True or calibration.get("status") in VALIDATED)
            and all(leg.get("validation_status") in VALIDATED and _number(leg.get("probability"))
                    and 0 <= leg["probability"] <= 1 for leg in legs))


def joint_allowed(model, request):
    legs = model.get("legs") or ()
    return (len(legs) in lengths(request) and coherent_probability(model)
            and in_probability_range(model.get("probability"), request)
            and all(leg_allowed(leg, request) for leg in legs)
            and (request.get("include_experimental", True) or validated_model(model)))


def should_expand(saved, request, mode):
    if not request.get("include_experimental", True):
        return False
    if len(saved) < JOINT_SLOTS[mode]:
        return True
    if request.get("leg_count") and not any(len(row["legs"]) == request["leg_count"] for row in saved):
        return True
    return False


def _bank_menu(bank, team, player, config, request, at):
    props = _player_legs(player, config, all_lines=False)
    teams = _team_legs(team)
    games = defaultdict(list)
    seen = set()
    for pair in zip_longest(props, teams):
        for leg in pair:
            if leg is None or leg.event_key in seen or not leg_allowed(leg.to_dict(), request):
                continue
            try:
                marginal = bank.individual(leg)["legs"][0]
            except ValueError:
                continue
            if not .2 <= marginal["probability"] <= .85:
                continue
            if leg.player_id and (marginal.get("historical_support") or 0) < config.min_player_games:
                continue
            if timestamp(marginal["prediction_timestamp"]) > at:
                continue
            seen.add(leg.event_key)
            games[leg.market_type].append(leg)
            if sum(map(len, games.values())) >= config.max_candidates:
                break
        if sum(map(len, games.values())) >= config.max_candidates:
            break
    return [leg for group in zip_longest(*games.values()) for leg in group if leg is not None]


def generate_joint_models(view, games, player_records, team_records, request, *, at, config, cancelled):
    """Use one shared game draw per frozen input pair for an explicitly requested custom slate."""
    selected_categories = request.get("categories") or set(config.player_lines)
    player_lines = {key: value for key, value in config.player_lines.items()
                    if key in selected_categories and key not in (request.get("excluded_categories") or ())}
    config = replace(config, player_lines=player_lines)
    banks, proofs, covariates, hist, menus = {}, {}, {}, {}, []
    for gid, game in games.items():
        if cancelled():
            return []
        team = team_records.get(gid) or {}
        player = player_records.get(gid) or {}
        if not team.get("team_forecast") or not team.get("snapshot_id"):
            continue
        has_players = bool(player.get("players") and request.get("research_scope") != "team")
        player = player if has_players else team | {"players": []}
        try:
            team_model = TeamForecast.from_snapshot(team["team_forecast"])
            if has_players and player["cutoff_at"] not in hist:
                hist[player["cutoff_at"]] = observed_totals(view, player["cutoff_at"])
            bank = game_scenarios(player, team_model, samples=config.samples,
                                  seed=_seed(config.seed, team["snapshot_id"]), history=hist.get(player["cutoff_at"]))
            local = _bank_menu(SlateAnalysis([bank]), team, player, config, request, at)
        except (ArithmeticError, KeyError, TypeError, ValueError):
            continue
        if not local:
            continue
        menus.append(local)
        banks[gid] = bank
        proofs[gid] = {"team_snapshot": team["snapshot_id"], "player_snapshot": player["snapshot_id"] if has_players else None}
        covariates.update({(gid, row["player_id"]): row for row in player["players"]})
    if not banks or cancelled():
        return []
    analysis = SlateAnalysis(banks)
    low, high = request.get("probability_range", (0.0, 1.0))
    pool = [leg for group in zip_longest(*menus) for leg in group if leg is not None]
    generated = analysis.generate(pool, lengths=lengths(request), limit=config.max_saved_combinations * 3,
                                  max_candidates=config.max_candidates, max_evaluations=config.max_evaluations,
                                  min_probability=min(.12, low), max_probability=max(.85, high))
    return [item | {"simulation_samples": config.samples, "simulation_seed": config.seed,
                    "input_snapshots": {gid: proofs[gid] for gid in item["game_ids"]},
                    "selection_review": review_selection(item, covariates, min_player_games=config.min_player_games),
                    "research_source": "custom_slate_frozen_scenarios"}
            for item in generated if qualifies_combination(item, config) and joint_allowed(item, request)]


def _relevance(row, preferred):
    model = row["model"]
    legs = model["legs"]
    known = [leg.get("historical_support") or 0 for leg in legs]
    uncertain = sum(leg["market_type"] == "player_prop"
                    and (leg.get("availability_evidence") or leg.get("availability")) not in AVAILABLE for leg in legs)
    review = model.get("selection_review") or {}
    unsupported = set(review.get("reasons") or ()) - {
        "joint_probability_lacks_production_validation", "experimental_team_probability",
        "experimental_probability_at_validated_condition", "threshold_outside_production_coverage",
    }
    length = len(legs)
    return (not validated_model(model), bool(unsupported), uncertain, bool(known and min(known) < 12),
            abs(preferred - length) if preferred else length, len(unsupported),
            (model.get("mc_interval") or (0, 1))[1] - (model.get("mc_interval") or (0, 1))[0],
            -min(known, default=0))


def order_joint_candidates(rows, request):
    return sorted(rows, key=lambda row: _relevance(row, request.get("leg_count")))


def combination_card(candidate_id, model, legs, *, at, quote_max_age):
    price = assess_price(model, model.get("market_quote"), at=at, max_age_minutes=quote_max_age)
    fair = {"decimal": price["model_fair_decimal"], "american": price["model_fair_american"]}
    if fair["decimal"] is None and 0 < model["probability"] < 1:
        from src.phase4.market_pricing import decimal_to_american

        decimal = 1 / model["probability"]
        fair = {"decimal": decimal, "american": decimal_to_american(decimal), "basis": "all-legs-win probability"}
    market = None
    if price["price_kind"] == "verified_quote":
        quote = model["market_quote"]
        market = {key: price[key] for key in ("price_kind", "bookmaker", "decimal_odds", "american_odds",
                                              "assessed_at", "settlement_verified")}
        market.update({key: quote.get(key) for key in ("provider", "published_at", "retrieved_at", "expires_at", "quote_id")})
    return {"id": candidate_id, "legs": legs, "game_ids": [str(game) for game in model["game_ids"]],
            "probability": model["probability"], "push_probability": model.get("push_probability"),
            "loss_probability": model.get("loss_probability"), "probability_calibrated": model.get("probability_calibrated"),
            "joint_calibration": model.get("joint_calibration"),
            "scenario_inputs": model.get("input_snapshots"), "model_version": model.get("model_version"),
            "validation_status": model.get("validation_status", "experimental"), "validated_combination": validated_model(model),
            "joint_probability": model["probability"], "independence_probability": model.get("independence"),
            "simulations": model.get("simulation_samples"), "sampling_interval": model.get("mc_interval"),
            "per_game": model.get("per_game"), "cross_game_dependence_bounds": model.get("cross_game_dependence_bounds"),
            "scope": model.get("scope"), "fair_odds": fair, "market_odds": market,
            "assumptions": model.get("assumptions", []), "selection_review": model.get("selection_review"),
            "simulation_seed": model.get("simulation_seed"), "source_cutoff_at": model.get("cutoff_at"),
            "cutoff_at": timestamp(at).isoformat(), "settlement_rules": SETTLEMENT,
            "source": model.get("research_source", "saved_slate_simulation")}


def _finding(candidate, analysis, evidence):
    identifier = candidate["id"]
    by_role = {agent: next((row for row in role.get("conditions", ()) if row.get("candidate_id") == identifier), {})
               for agent, role in analysis.get("analysts", {}).items()}
    positions = {agent: row.get("assessment") for agent, row in by_role.items() if row}
    head = by_role.get("head") or {}
    disagreement = [row for row in analysis.get("disagreements", ()) if row.get("candidate_id") == identifier]
    refs = dict.fromkeys([*(head.get("contradicting") or ()), *candidate.get("contradicting_evidence", ())])
    cautions = [evidence[key]["text"] for key in refs if key in evidence and evidence[key].get("text")]
    conclusion = head.get("conclusion") or ""
    if len(conclusion.split()) < 5:
        conclusion = ""
    rationale = []
    cited = set(head.get("supporting") or ()) | set(head.get("contradicting") or ())
    for leg in candidate["combination"]["legs"]:
        related = [evidence[key] for key in candidate.get("evidence_ids", ()) if key in evidence
                   and (evidence[key].get("provenance") or {}).get("leg_id") == leg.get("leg_id")]
        related.sort(key=lambda row: (row["id"] not in cited, row.get("tool") not in {
            "recent_hit_rates", "season_hit_rate", "opponent_defense", "opportunities", "matchup_history",
        }))
        supportive = [row for row in related if row.get("stance") == "supporting"][:1]
        adverse = [row for row in related if row.get("stance") == "contradicting"][:1]
        context = [row for row in related if not row.get("stance") and row.get("tool") in {
            "opportunities", "recent_hit_rates", "season_hit_rate", "opponent_defense", "matchup_history",
        }][:2]
        if supportive or adverse or context:
            rationale.append({"leg_id": leg["leg_id"], "condition": leg.get("condition") or leg.get("name"),
                              "supporting": supportive, "contradicting": adverse, "context": context})
    return {"summary": conclusion, "agreement": positions,
            "contradictions": cautions[:4], "disagreements": disagreement,
            "leg_research": rationale,
            "skeptic_rejected": positions.get("skeptic") == "reject",
            "head_assessment": head.get("assessment"), "head_reviewed": bool(head)}


def final_prediction(snapshot, analysis, request, *, completed=True, assessed_at=None):
    """Apply the Head's evidenced decision only within independently verified safety strata."""
    games = {str(game["game_id"]): game for game in snapshot.get("games", ())}
    cutoff = assessed_at if assessed_at is not None else snapshot.get("cutoff_at")
    at = timestamp(cutoff) if cutoff is not None else None
    head_order = {key: index for index, key in enumerate((analysis.get("head_decision") or {}).get("candidate_ids") or ())}
    options = []
    for candidate in snapshot.get("candidates", ()):
        card = candidate.get("combination")
        if not card or at is None or not joint_allowed(card, request):
            continue
        if (any(gid not in games or at >= timestamp(games[gid]["tipoff_at"]) for gid in card["game_ids"])
                or combination_issues(card["legs"], games)):
            continue
        detail = _finding(candidate, analysis, snapshot.get("evidence", {}))
        ranks = [
            not card.get("validated_combination"),
            detail["skeptic_rejected"] or detail["head_assessment"] == "reject",
            not detail["head_reviewed"],
            head_order.get(card["id"], len(head_order)),
            {"supporting": 0, "mixed": 1, "descriptive": 2, "insufficient": 3, "reject": 4}.get(detail["head_assessment"], 3),
            sum(row.get("status") == "unresolved" for row in detail["disagreements"]),
        ]
        options.append((tuple(ranks), card | detail | {"title": candidate["title"], "prediction_timestamp": at.isoformat()}))
    options.sort(key=lambda pair: pair[0])
    eligible = [card for rank, card in options if completed and not any(rank[:3])
                and card["head_assessment"] in {"supporting", "mixed"} and card["id"] in head_order]
    primary = eligible[0] if eligible else None
    alternatives, seen = [], set()
    if primary:
        seen.add((len(primary["legs"]), primary.get("scope"), tuple(sorted({count_key(leg) for leg in primary["legs"]}))))
    for _, card in options:
        signature = (len(card["legs"]), card.get("scope"), tuple(sorted({count_key(leg) for leg in card["legs"]})))
        if card is primary or signature in seen or (not card["validated_combination"] and not request.get("include_experimental", True)):
            continue
        seen.add(signature)
        alternatives.append(card | {"research_only": True})
        if len(alternatives) == 3:
            break
    featured = primary or (alternatives[0] if alternatives else {})
    if primary:
        reasons = []
    elif not completed:
        reasons = ["The analysis ended before the complete Head Analyst review."]
    elif not options:
        reasons = ["No eligible pregame joint simulation matched the selected research filters."]
    elif not any(card["validated_combination"] for _, card in options):
        reasons = ["The available joint probability estimates have experimental validation status."]
    else:
        reasons = ["The Head Analyst review or a recorded challenge left insufficient support for a validated selection."]
    summary = featured.get("summary")
    if not summary:
        base = reasons[0] if reasons else "The Head Analyst reviewed the frozen statistical scenario."
        summary = " ".join([base, *(featured.get("contradictions") or ())[:1]])
    return {"status": "validated" if primary else "abstained", "primary": primary, "alternatives": alternatives,
            "reasons": reasons, "summary": summary, "agreement": featured.get("agreement", {}),
            "contradictions": featured.get("contradictions", []), "evaluated_candidates": len(options)}
