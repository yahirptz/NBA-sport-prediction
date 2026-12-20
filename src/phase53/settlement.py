"""Evaluate personal conditions from verified sports results and recorded payout terms."""
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from math import isfinite
from numbers import Real

from src.phase1.storage import timestamp, utc_now
from src.phase42.advanced import TABLES, read_advanced
from src.phase53.markets import MARKET_DEFINITIONS, OPERATORS, PERIOD_STATS, market_support
from src.phase53.pricing import quote_potential
from src.phase53.store import BetStore, cents, decimal_value, dollars
from src.phase5.settlement import _outcomes, _visible
from src.phase42.ledger import _score


DEFINITE = {"won", "lost", "push", "void"}
RULE_VERSION = "phase53-cached-results-v1"
EXTERNAL_SPORTS = {"NFL", "NCAAF", "SOCCER", "TENNIS"}


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _receipt(kind, key, when, **fields):
    return {"source": kind, "source_revision": key, "observed_at": when, **fields}


def _periods(events, final_score, game):
    """Accept a completed play sequence only if it reconciles to the verified final."""
    if not events or any(not _number(row.get("event_id")) or not _number(row.get("period")) for row in events):
        return None
    events = sorted(events, key=lambda row: row["event_id"])
    if len(events) != len({row["event_id"] for row in events}):
        return None
    expected = {1, 2, 3, 4}
    observed = {int(row["period"]) for row in events}
    if not expected <= observed or observed != set(range(1, max(observed) + 1)):
        return None
    official_overtime = game.get("overtime_periods")
    if _number(official_overtime) and max(observed) - 4 != official_overtime:
        return None
    team_ids = [game["home_team_id"], game["away_team_id"]]
    scores, players = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    ends = set()
    for row in events:
        period = int(row["period"])
        action = str(row.get("action_type") or "").casefold().replace(" ", "")
        sub = str(row.get("sub_type") or "").casefold().replace(" ", "")
        player, team = row.get("player_id"), row.get("team_id")
        if action == "period" and ("end" in sub or (row.get("clock_seconds") == 0 and
                                                     "end" in str(row.get("description")).casefold())):
            ends.add(period)
        field_goal, free_throw = row.get("is_field_goal") is True, row.get("free_throw") is True
        if field_goal or free_throw:
            shot, made = row.get("shot_value"), row.get("made")
            if team not in team_ids or type(made) is not bool or shot not in ((2, 3) if field_goal else (1,)):
                return None
            if made:
                scores[period][team] += int(shot)
            if player:
                stats = players[period][player]
                stats["pts"] += int(shot) if made else 0
                if field_goal:
                    stats["fga"] += 1
                    stats["fgm"] += int(made)
                    stats["fg3a"] += int(shot == 3)
                    stats["fg3m"] += int(shot == 3 and made)
                else:
                    stats["fta"] += 1
                    stats["ftm"] += int(made)
            if field_goal and made and row.get("assisted_by"):
                players[period][row["assisted_by"]]["ast"] += 1
            if field_goal and row.get("blocked_by"):
                players[period][row["blocked_by"]]["blk"] += 1
        elif action == "rebound" and player:
            players[period][player]["reb"] += 1
            if sub in {"offensive", "defensive"}:
                players[period][player]["oreb" if sub == "offensive" else "dreb"] += 1
        elif action in {"turnover", "foul"} and player:
            players[period][player]["tov" if action == "turnover" else "pf"] += 1
        if row.get("steal_by"):
            players[period][row["steal_by"]]["stl"] += 1
    if ends != observed or tuple(sum(scores[period][team] for period in observed) for team in team_ids) != final_score:
        return None
    return scores, players, observed


def _field_value(market, stats, scoring_profile=None):
    fields = MARKET_DEFINITIONS[market].fields
    if market == "fantasy_score":
        if not isinstance(scoring_profile, dict) or not (1 <= len(scoring_profile) <= len(PERIOD_STATS)):
            return None
        if set(scoring_profile) - (PERIOD_STATS | {"minutes"}) or any(not _number(stats.get(field)) for field in scoring_profile):
            return None
        try:
            return sum(Decimal(str(stats[field])) * decimal_value(weight) for field, weight in scoring_profile.items())
        except ValueError:
            return None
    known = [stats.get(field) for field in fields]
    if not fields or not all(_number(value) for value in known):
        return None
    if market in {"double_double", "triple_double"}:
        needed = 2 if market == "double_double" else 3
        return int(sum(value >= 10 for value in known) >= needed)
    return sum(known)


def _period_value(leg, reconstructed, verified_player, score, game):
    scores, players, played_periods = reconstructed
    parts = {"q1": (1,), "q2": (2,), "q3": (3,), "q4": (4,), "h1": (1, 2), "h2": (3, 4),
             "regulation": (1, 2, 3, 4), "overtime": sorted(played_periods - {1, 2, 3, 4})}
    chosen = parts[leg["period"]]
    if not chosen:
        return None
    market = leg["market"]
    if verified_player is None:
        subset = tuple(sum(scores[period][game[f"{side}_team_id"]] for period in chosen) for side in ("home", "away"))
        return _team_value(leg, subset, game)
    fields = MARKET_DEFINITIONS[market].fields
    player = leg["player_id"]
    if any(not _number(verified_player.get(field)) or
           sum(players[period][player][field] for period in played_periods) != verified_player.get(field)
           for field in fields):
        return None
    return _field_value(market, {field: sum(players[period][player][field] for period in chosen) for field in fields})


def _team_value(leg, score, game):
    market = leg["market"]
    home, away = score
    if market == "game_total":
        return home + away
    if market == "both_teams_threshold":
        return min(home, away)
    if market == "overtime":
        return game.get("overtime_periods")
    if leg["team_id"] == game["home_team_id"]:
        selected, opponent = home, away
    elif leg["team_id"] == game["away_team_id"]:
        selected, opponent = away, home
    else:
        return None
    return selected if market == "team_total" else selected - opponent


def _condition(leg, schedule, version, boxes, events):
    if not market_support(leg)["automatically_settleable"]:
        return {"status": "pending_verification", "reason": "manual_verification_required"}
    if not schedule:
        return {"status": "open", "reason": "schedule_not_available"}
    if schedule["status"] in {"canceled", "postponed"}:
        # The platform determines whether the original ticket remains active.
        return {"status": "pending_verification", "reason": schedule["status"], "source": "verified_schedule"}
    if schedule["status"] != "final" or not version:
        return {"status": "open", "reason": "verified_final_pending"}
    observed = version.get("retrieved_at")
    end = schedule.get("completed_at") or schedule.get("actual_tipoff_at") or schedule.get("tipoff_at")
    if not observed or not end or timestamp(observed) < timestamp(end):
        return {"status": "pending_verification", "reason": "final_box_timing_unverified"}
    gid = leg["game_id"]
    teams = boxes["teams"].get(gid, [])
    roster = boxes["players"].get(gid, [])
    try:
        final_score = _score(teams, schedule) if teams else None
    except (KeyError, TypeError, ValueError):
        final_score = None
    metadata = {"event_tipoff_at": schedule.get("actual_tipoff_at") or schedule.get("tipoff_at")}
    if final_score is not None:
        home, away = (schedule.get(f"{side}_team") or side.capitalize() for side in ("home", "away"))
        metadata["scoreline"] = f"{home} {final_score[0]} · {away} {final_score[1]}"
    source = _receipt("verified_final_box", version["revision"], observed, **metadata)
    if final_score is None:
        return source | {"status": "pending_verification", "reason": "verified_complete_box_unavailable"}
    period, market = leg.get("period", "full_game"), leg["market"]
    person = None
    if MARKET_DEFINITIONS[market].subject == "player":
        matches = [player for player in roster if player["player_id"] == leg["player_id"]]
        if len(matches) != 1 or leg.get("team_id") and matches[0].get("team_id") != leg["team_id"]:
            return source | {"status": "pending_verification", "reason": "matching_box_player_unavailable"}
        person = matches[0]
        if person.get("played") is False:
            return source | {"status": "void", "reason": "verified_nonparticipation"}
        if person.get("played") is not True:
            return source | {"status": "pending_verification", "reason": "participation_unverified"}
    if period == "full_game":
        actual = (_field_value(market, person, leg.get("scoring_profile")) if person is not None else
                  _team_value(leg, final_score, schedule))
    else:
        if period == "overtime" and schedule.get("overtime_periods") == 0:
            return source | {"status": "void", "reason": "verified_no_overtime"}
        reconstruction = _periods(events, final_score, schedule)
        if reconstruction is None:
            return source | {"status": "pending_verification", "reason": "complete_period_evidence_unavailable"}
        actual = _period_value(leg, reconstruction, person, final_score, schedule)
        source = _receipt("verified_period_play_by_play", events[0]["revision"],
                          max(timestamp(events[0]["retrieved_at"]), timestamp(observed)).isoformat(),
                          box_revision=version["revision"], **metadata)
    if actual is None or not (_number(actual) or isinstance(actual, Decimal) and actual.is_finite()):
        return source | {"status": "pending_verification", "reason": "matching_statistic_unavailable"}
    actual_decimal = Decimal(str(actual))
    line = decimal_value(leg["threshold"])
    if market == "spread":
        line = -line
    operator = leg["operator"]
    status = "won" if OPERATORS[operator](actual_decimal, line) else "lost"
    if actual_decimal == line and operator in {">", "<"} and market != "overtime":
        if market == "moneyline" and period != "full_game" and not leg.get("tie_rule"):
            return source | {"status": "pending_verification", "reason": "platform_tie_rule_unconfirmed",
                             "actual_value": format(actual_decimal, "f")}
        status = "lost" if market == "moneyline" and leg.get("tie_rule") == "loss" else "push"
    return source | {"status": status, "actual_value": format(actual_decimal, "f")}


def _overall(legs, kind):
    statuses = {leg["status"] for leg in legs}
    if statuses == {"open"}:
        return "open"
    if statuses <= DEFINITE:
        if len(legs) == 1 and kind != "pickem":
            return legs[0]["status"]
        if statuses == {"won"}:
            return "won"
        if kind != "pickem" and "lost" in statuses and statuses <= {"won", "lost"}:
            return "lost"
        return "pending_verification"
    return "partially_settled" if set(DEFINITE) & statuses else "pending_verification"


def calculate_return(wager, outcomes, *, settled_at):
    """Calculate a payout only from the user-confirmed original ticket terms."""
    terms = wager.get("payout_terms") or {}
    statuses = [leg["status"] for leg in outcomes]
    if (wager.get("manual_status") or wager["kind"] == "prediction_market" or not statuses
            or not terms.get("confirmed") or any(status not in DEFINITE for status in statuses)
            or any(leg.get("source") == "user_reported_manual_condition" for leg in outcomes)
            or any(leg.get("player_id") and leg.get("period", "full_game") != "full_game" for leg in wager.get("legs", ()))):
        return None
    stake = dollars(wager["stake_cents"])
    kind = wager["kind"]
    amount = None
    if kind == "pickem":
        # Tiered multiplier terms may explicitly include or exclude voided and pushed picks.
        if set(statuses) - {"won", "lost"}:
            return None
        table = terms.get("returns_by_hits") or {}
        hits = statuses.count("won")
        if not isinstance(table, dict):
            return None
        try:
            multiplier = None
            if str(hits) in table:
                multiplier = decimal_value(table[str(hits)])
            elif terms.get("all_or_nothing") and wager.get("multiplier"):
                multiplier = decimal_value(wager["multiplier"]) if hits == len(statuses) else Decimal(0)
            if multiplier is not None and multiplier >= 0:
                amount = (stake * multiplier).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
        except ValueError:
            return None
    elif set(statuses) <= {"won", "lost"}:
        odds, multiplier = wager.get("odds"), wager.get("multiplier")
        try:
            quote = quote_potential(stake, price=odds or multiplier, price_format="auto" if odds else "multiplier")
        except ValueError:
            return None
        if quote["potential_total"] is not None:
            amount = Decimal(0) if "lost" in statuses else quote["potential_total"]
    elif len(statuses) == 1 and statuses[0] in {"push", "void"} and terms.get(f"{statuses[0]}_returns_stake") is True:
        amount = stake
    if amount is None:
        return None
    status = ("void" if statuses == ["void"] else "push" if statuses == ["push"] else
              "won" if amount > stake else "push" if amount == stake else "lost")
    return {"amount": amount, "status": status, "settled_at": settled_at, "source": "confirmed_ticket_terms"}


def _external_work(wagers):
    return {(wager["id"], index): leg for wager in wagers for index, leg in enumerate(wager["legs"])
            if wager["kind"] != "prediction_market" and leg.get("sport") in EXTERNAL_SPORTS and not leg.get("manual")}


def external_check_due(store, now):
    from src.phase53.sports_results import external_results_due

    snapshot = store.snapshot()
    work = _external_work(snapshot["wagers"])
    return bool(work) and external_results_due(store.path.parent / "sports-results", list(work.values()), now,
                                                zone=snapshot["settings"]["zone"])


def refresh_settlements(settings, view, now=None, *, store=None, refresh_external=False, external_transport=None,
                        wager_ids=None, pending_only=False):
    """Refresh selected tickets and preserve recorded manual returns."""
    at = timestamp(now or utc_now())
    store = store or BetStore(settings.phase1.root, environment=settings.environment)
    snapshot = store.snapshot()
    if isinstance(wager_ids, str):
        wager_ids = (wager_ids,)
    selected = None if wager_ids is None else frozenset(wager_ids)
    wagers = [wager for wager in snapshot["wagers"]
              if (selected is None or wager["id"] in selected) and (not pending_only or not wager["payment"])]
    ids = {leg["game_id"] for wager in wagers for leg in wager["legs"] if leg.get("sport", "NBA") == "NBA"
           and leg.get("game_id") and market_support(leg)["automatically_settleable"]}
    external = _external_work(wagers)
    if not (ids or external):
        return {"checked": 0, "updated": 0, "external_requests": 0}
    requests, other_results = 0, {}
    if external:
        from src.phase53.sports_results import collect_external_results

        zone = snapshot["settings"]["zone"]
        observations, requests = collect_external_results(
            store.path.parent / "sports-results", list(external.values()), at, zone=zone,
            refresh=refresh_external, transport=external_transport, reuse_completed=selected is not None or pending_only)
        other_results = dict(zip(external, observations, strict=True))
        if refresh_external and external_transport is None and settings.environment == "production":
            from src.phase53.sports_media import cache_media

            requests += cache_media(store.path.parent / "sports-media", (row.get("media_url") for row in observations))
    schedules = {row["game_id"]: row for row in _visible(view, "games", ids, at)} if ids else {}
    versions = {row["game_id"]: row for row in _visible(view, "box_versions", ids, at)} if ids else {}
    boxes, _ = _outcomes(view, versions, at, include_derived=False)
    needs_period = {leg["game_id"] for wager in wagers for leg in wager["legs"]
                    if leg.get("sport", "NBA") == "NBA" and leg.get("game_id") in versions and leg.get("period", "full_game") != "full_game"
                    and market_support(leg)["automatically_settleable"]}
    events = defaultdict(list)
    if needs_period:
        from src.phase1.pipeline import rows

        frame = read_advanced(view, TABLES["events"], cutoff=at)
        if not frame.empty:
            for event in rows(frame.loc[frame.game_id.isin(needs_period)]):
                events[event["game_id"]].append(event)
    checked = updated = 0
    for wager in wagers:
        key = wager["id"]
        if wager["kind"] == "prediction_market" or not any(
                (leg.get("sport", "NBA") == "NBA" and leg.get("game_id") in ids) or (key, index) in other_results
                for index, leg in enumerate(wager["legs"])):
            continue
        previous = wager.get("evaluation") or {}
        checks, completion_times = [], []
        for index, leg in enumerate(wager["legs"]):
            game = leg.get("game_id")
            if leg.get("sport", "NBA") == "NBA":
                result = _condition(leg, schedules.get(game), versions.get(game), boxes, events[game])
                completed = schedules.get(game, {}).get("completed_at") or result.get("observed_at")
            else:
                result = other_results.get((key, index), {"status": "pending_verification", "reason": "manual_verification_required"})
                completed = result.get("completed_at") or result.get("observed_at")
            if completed and result["status"] in DEFINITE:
                completion_times.append(timestamp(completed))
            checks.append(result)
        for index, old in enumerate(previous.get("legs", [])[:len(checks)]):
            if old.get("source") == "user_reported_manual_condition":
                checks[index] = old | {"verified_check": checks[index]}
        status = _overall(checks, wager["kind"])
        revision = sha256(json.dumps([RULE_VERSION, checks], sort_keys=True).encode()).hexdigest()
        checked += 1
        if previous.get("revision") == revision:
            continue
        effective = max(completion_times, default=at)
        payout = calculate_return(wager, checks, settled_at=min(effective, at))
        payment = wager.get("payment") or {}
        if payment.get("automatic"):
            if payout is None:
                payout = {"invalidate": True, "settled_at": at}
            elif (cents(payout["amount"]), payout["status"]) == (payment["amount_cents"], payment["status"]):
                # Updating evidence or its display must not repost the same cash on a different day.
                payout = None
        updated += store.record_evaluation(wager["id"], revision, checks, status=status, evaluated_at=at,
                                           automatic_return=payout, expected_record_revision=wager["record_revision"],
                                           expected_evaluation_revision=previous.get("revision"))
    return {"checked": checked, "updated": updated, "external_requests": requests}
