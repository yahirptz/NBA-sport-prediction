"""Attach sourced V6.3 observations to a manually triggered research packet."""

import logging
from math import isfinite
from numbers import Real

from src.phase1.storage import timestamp
from src.phase63.pregame import _usable, read_bank, simulation_roster
from src.phase64.pregame import ready as specialist_ready, read_bank as read_specialist


LOG = logging.getLogger(__name__)
STATS = {"pts": "points", "reb": "rebounds", "ast": "assists", "fg3m": "made threes",
         "fga": "field goal attempts", "fg3a": "three-point attempts", "fta": "free throw attempts",
         "minutes": "minutes", "usage_proxy": "box-score usage proxy"}
TEAM_RATE = {"pts": "points_per100", "reb": "rebounds_per100", "ast": "assists_per100",
             "fg3m": "three_makes_per100", "fta": "free_throw_attempts_per100"}
LOCAL_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError)


def _numeric(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _roster(game, saved, pregame):
    injuries = {row["player_id"]: row for row in pregame.get("injuries", ()) if row.get("player_id")}
    lineups = {row["player_id"]: row for row in pregame.get("pregame_lineup", ()) if row.get("player_id")}
    expected = {row["player_id"]: row for row in saved if row.get("player_id")}
    expected.update({row["player_id"]: expected.get(row["player_id"], {}) | row
                     for row in pregame.get("rosters", ()) if row.get("player_id") and row.get("team_id")})
    unavailable = {pid for pid, item in injuries.items() if item.get("availability") in {"out", "confirmed_unavailable"}}
    teams = {game["home_team_id"]: game["away_team_id"], game["away_team_id"]: game["home_team_id"]}
    output = []
    for pid, item in expected.items():
        team = item.get("team_id")
        if team not in teams:
            continue
        availability = injuries.get(pid, {}).get("availability") or item.get("availability") or "missing"
        lineup = lineups.get(pid, {})
        original = item.get("context_features") or {}
        context = (item.get("context_features") or {}) | {
            "lineup_status": lineup.get("status") or original.get("lineup_status", "unknown"),
            "expected_starter": lineup.get("started") if lineup else original.get("expected_starter"),
            "lineup_source": lineup.get("source") or original.get("lineup_source"),
            "lineup_published_at": lineup.get("published_at") or original.get("lineup_published_at"),
            "lineup_observed_at": lineup.get("retrieved_at") or original.get("lineup_observed_at"),
            "confirmed_unavailable_teammate_ids": sorted(other for other in unavailable if other != pid
                                                        and injuries[other].get("team_id") == team)}
        injury = injuries.get(pid, {})
        output.append(item | {"player_id": pid, "team_id": team, "opponent_id": teams[team],
                              "availability": "confirmed_unavailable" if availability == "out" else availability,
                              "injury_status": injury.get("status") or item.get("injury_status"), "context_features": context})
    return output


class ResearchEvidence:
    def __init__(self, settings, view, cutoff, games, saved, pregame):
        self.view, self.cutoff = view, timestamp(cutoff)
        self.games, self.saved, self.pregame = games, saved, pregame
        self.bank = read_bank(settings.phase1.root, settings.environment)
        self.specialist = read_specialist(settings.phase1.root, settings.environment)
        self.minutes_bank = None
        self.defense = None
        self.defense_loaded = False
        self.by_game = {}

    def _game(self, game_id):
        if game_id in self.by_game:
            return self.by_game[game_id]
        game = self.games[game_id]
        roster = _roster(game, (self.saved.get(game_id) or {}).get("players", ()), self.pregame.get(game_id, {}))
        minutes, opportunities = {}, {}
        from src.phase63.minutes import build_minutes_bank, minutes_context

        if roster:
            day = str(game["game_date"])[:10]
            staged = _usable(self.bank, self.cutoff, day)
            reviewed = specialist_ready(self.specialist, self.cutoff, day)
            try:
                if not staged and self.minutes_bank is None:
                    self.minutes_bank = build_minutes_bank(self.view, cutoff=self.cutoff)
                minutes = minutes_context(self.bank["minutes"] if staged else self.minutes_bank, game, roster, cutoff=self.cutoff)
                if reviewed and self.specialist.get("minutes"):
                    from src.phase64.minutes import calibrate_context

                    minutes = calibrate_context(minutes, self.specialist["minutes"], cutoff=self.cutoff)
            except LOCAL_ERRORS:
                LOG.warning("V6.3 minutes evidence was unavailable for a game")
            if staged:
                from src.phase63.opportunity import simulate_game

                try:
                    inputs, adjustments = simulation_roster(roster, minutes)
                    inputs = [row | {"cutoff_at": self.cutoff.isoformat()} for row in inputs]
                    simulation = simulate_game(inputs, game, self.bank["simulation"], samples=512, minute_overrides=adjustments)
                    if simulation is not None:
                        opportunities = simulation.evidence
                except LOCAL_ERRORS:
                    LOG.warning("V6.3 opportunity evidence was unavailable for a game")
        self.by_game[game_id] = roster, minutes, opportunities
        return self.by_game[game_id]

    def player(self, game_id, player):
        game = self.games[game_id]
        player_id, team = int(player["player_id"]), int(player["team_id"])
        home = team == game["home_team_id"]
        opponent = game["away_team_id" if home else "home_team_id"]
        roster, minutes, opportunities = self._game(game_id)
        if not self.defense_loaded:
            from src.phase63.defense import DefenseEvidence

            self.defense_loaded = True
            try:
                self.defense = DefenseEvidence.from_view(self.view, cutoff=self.cutoff)
            except LOCAL_ERRORS:
                LOG.warning("V6.3 defensive matchup evidence was unavailable")
        defense = self.defense.for_player(player_id=player_id, team_id=team, opponent_id=opponent, home=home,
                                          opponent_player_ids=[row["player_id"] for row in roster if row["team_id"] == opponent]) if self.defense else {}
        match = next((row for row in roster if row["player_id"] == player_id and row["team_id"] == team), player)
        evidence = match.get("context_features") or {}
        defense_details, periods = {}, []
        if self.defense:
            from src.phase64.defense import expand_defense

            bank = self.bank["minutes"] if _usable(self.bank, self.cutoff, str(game["game_date"])[:10]) else self.minutes_bank
            defense_details = expand_defense(defense, self.defense, bank, opponent=opponent, roster=roster)
        if specialist_ready(self.specialist, self.cutoff, str(game["game_date"])[:10]) and self.specialist.get("periods"):
            from src.phase64.periods import forecast_rows

            periods = forecast_rows(self.specialist["periods"], game, [match], cutoff=self.cutoff)
        return {"minutes": minutes.get(player_id) or {}, "defense": defense,
                "opportunity": opportunities.get(player_id) or opportunities.get(str(player_id)) or {},
                "pregame": {"lineup": evidence.get("lineup_status"), "starter": evidence.get("expected_starter"),
                            "lineup_source": evidence.get("lineup_source"), "lineup_published_at": evidence.get("lineup_published_at"),
                            "lineup_observed_at": evidence.get("lineup_observed_at"), "workload": evidence.get("workload_evidence"),
                            "reported_availability": match.get("availability")},
                "defense_details": defense_details, "periods": periods}


def add_player_evidence(packet, candidate, game_id, player, stat, research):
    if research is None:
        return
    player_id = player["player_id"]
    prefix = f"v63:{game_id}:{player_id}"
    try:
        evidence = research.player(game_id, player)
    except LOCAL_ERRORS:
        LOG.warning("V6.3 matchup evidence was unavailable for a research condition")
        return
    timing = {"cutoff_at": packet.cutoff.isoformat(), "player_id": player_id, "game_id": game_id}
    _add_lineup(packet, candidate, prefix, evidence["pregame"], timing)
    context = evidence["minutes"]
    if minutes := context.get("minutes"):
        calibration = minutes.get("calibration")
        label = "Calibrated playing-time interval" if calibration else "Experimental playing-time distribution"
        interval = "The calibrated 80% interval spans" if calibration else "The 10th to 90th percentile spans"
        text = f'Estimated {minutes["mean"]:.1f} minutes if the player appears. {interval} {minutes["p10"]:.1f} to {minutes["p90"]:.1f} minutes.'
        if calibration:
            text += f' The interval adjustment used {calibration["rows"]:,} earlier verified appearances over {calibration["game_days"]} dates.'
        packet.add(candidate, f"{prefix}:minutes", label, text,
                   "projected_minutes", kind="experimental_estimate", value=minutes | {"lineup": context["lineup"]},
                   provenance=timing | {"source": minutes["source"], "version": context["version"]})
    for impact in context.get("injury_impacts", ())[:3]:
        if impact["status"] != "observed_comparison":
            continue
        changes = [f'{item["observed_difference"]:+.1f} {STATS[key]}' for key, item in impact["metrics"].items()
                   if key in {stat, "minutes", "fga", "fta"}]
        if changes:
            packet.add(candidate, f'{prefix}:absence:{impact["teammate_id"]}', "Matched teammate absence history",
                       f'Observed differences with NBA player {impact["teammate_id"]} ruled out were {", ".join(changes)} '
                       f'over {impact["matched_absence_games"]} matched absence games. The comparison is observational.',
                       "teammate_absence", kind="verified_historical_comparison", value=impact,
                       provenance=timing | {"source": impact["basis"]})
    defense = evidence["defense"]
    role = defense.get("role") or {}
    split = (role.get("by_role") or {}).get("metrics", {}).get(stat, {})
    if _numeric(delta := split.get("opponent_adjusted_delta_per36")):
        packet.add(candidate, f"{prefix}:defense:{stat}", "Opponent allowance for similar roles",
                   f'The adjusted estimate differs by {delta:+.2f} {STATS.get(stat, stat)} per 36 minutes across '
                   f'{split["adjusted_games"]} qualifying games. The role is inferred from earlier boxes.',
                   "opponent_defense", kind="historical_adjusted_estimate", value=split | {"role": role["role"]},
                   provenance=timing | {"source": role["source"], "version": defense["schema"]})
    elif (team := (defense.get("team") or {}).get("metrics", {}).get(TEAM_RATE.get(stat), {})) and _numeric(team.get("adjusted_delta")):
        packet.add(candidate, f"{prefix}:defense:{stat}", "Opponent team allowance",
                   f'The estimated strength-adjusted team allowance differs by {team["adjusted_delta"]:+.2f} '
                   f'{STATS.get(stat, stat)} per 100 estimated possessions from the archive reference across '
                   f'{team["adjusted_games"]} games.',
                   "opponent_defense", kind="historical_adjusted_estimate", value=team,
                   provenance=timing | {"source": defense["team"]["box_source"], "version": defense["schema"]})
    zones = defense.get("zone_summary") or {}
    if _numeric(delta := zones.get("compatibility_pps")):
        packet.add(candidate, f"{prefix}:zones", "Shot-zone compatibility estimate",
                   f'The opponent allowance weighted by this player’s shot mix is {delta:+.3f} points per attempt '
                   f'relative to adjusted zone expectations. The player sample contains {zones["player_attempts"]} located attempts.',
                   "court_zones", kind="historical_adjusted_estimate", value=zones,
                   provenance=timing | {"source": defense["zone_source"], "version": defense["schema"]})
    if pairs := (defense.get("defenders") or {}).get("historical_pairs"):
        top = pairs[0]
        packet.add(candidate, f"{prefix}:defenders", "Observed historical defender pairing",
                   f'{top["name"]} appeared in {top["historical_partial_possessions"]:g} tracked partial possessions '
                   f'over {top["sample_games"]} games. The upcoming assignment is unverified.',
                   "matchup_history", kind="verified_historical_tracking", value=top,
                   provenance=timing | {"source": top["evidence_kind"], "version": defense["schema"]})
    _add_defense_details(packet, candidate, prefix, evidence["defense_details"], timing)
    _add_period(packet, candidate, prefix, stat, evidence["periods"], timing)
    _add_opportunity(packet, candidate, prefix, evidence["opportunity"], timing)


def _add_lineup(packet, candidate, prefix, state, timing):
    lineup = state["lineup"] or "unavailable"
    availability = state["reported_availability"] or "unreported"
    role = "starter" if state["starter"] is True else "reserve" if state["starter"] is False else "role unavailable"
    if lineup == "confirmed":
        text = f'Lineup source confirms {role}. Official availability is {availability.replace("_", " ")}.'
    elif lineup == "projected":
        text = f'Cached pregame evidence projects {role}. Official availability is {availability.replace("_", " ")}.'
    else:
        text = f'Pregame lineup evidence is {lineup}. Official availability is {availability.replace("_", " ")}.'
    packet.add(candidate, f"{prefix}:availability", "Pregame lineup and availability", text, "availability",
               kind="captured_pregame_context", value=state,
               provenance=timing | {"source": state["lineup_source"], "published_at": state["lineup_published_at"],
                                    "retrieved_at": state["lineup_observed_at"]},
               stance="contradicting" if lineup != "confirmed" else None)
    if workload := state["workload"]:
        source = {key: workload.get(key) for key in ("source", "published_at", "retrieved_at")}
        verified = workload.get("status") in {"confirmed", "reported"}
        cap = workload.get("minutes_cap")
        if verified and _numeric(cap):
            text = f'A timestamped pregame report lists a {cap:g}-minute cap.'
        elif verified and workload.get("returning_from_injury") is True:
            text = "A timestamped pregame report records a return from injury. A minutes cap is unavailable."
        else:
            return
        packet.add(candidate, f"{prefix}:restriction", "Reported workload", text, "availability",
                   kind="reported_pregame_workload", value=workload, provenance=timing | source, stance="contradicting")


def _add_defense_details(packet, candidate, prefix, details, timing):
    comparisons = []
    for name, label in (("rim", "restricted area"), ("perimeter", "perimeter")):
        if section := details.get(name):
            comparisons.append(f'{section["difference_pps"]:+.3f} points per attempt in the {label} based on '
                               f'{section["matched_attempts"]} matched attempts')
    for name, label in (("defensive_rebound_pct", "defensive rebounding percentage points"),
                        ("free_throw_attempts_per100", "free-throw attempts allowed per 100 estimated possessions"),
                        ("personal_fouls_per100", "personal fouls per 100 estimated possessions")):
        metric = details.get(name) or {}
        if _numeric(metric.get("observed")) and _numeric(metric.get("league")):
            difference = metric["observed"] - metric["league"]
            difference *= 100 if name == "defensive_rebound_pct" else 1
            comparisons.append(f'{difference:+.2f} {label} versus the sample reference over {metric["games"]} games')
    if comparisons:
        packet.add(candidate, f"{prefix}:defense-components", "Rim, perimeter and possession matchups",
                   f'Historical opponent differences include {". ".join(comparisons)}.', "opponent_defense",
                   kind="historical_adjusted_estimate", value=details, provenance=timing | {"source": details["source"]})
    for cohort in details.get("absence_cohorts", ())[:2]:
        points = cohort["metrics"].get("points")
        if points:
            name = cohort.get("player_name") or f'NBA player {cohort["player_id"]}'
            packet.add(candidate, f'{prefix}:defender-out:{cohort["player_id"]}', "Defensive availability comparison",
                       f'With {name} ruled out, the opponent-strength-adjusted allowance differed by '
                       f'{points["shrunk_difference"]:+.2f} points per 100 estimated possessions across '
                       f'{points["out_games"]} absence games and {points["active_games"]} appearances. '
                       'Lineup and schedule differences can also affect the comparison.', "opponent_defense",
                       kind="verified_historical_comparison", value=cohort, provenance=timing | {"source": details["source"]})


def _add_period(packet, candidate, prefix, stat, periods, timing):
    for row in periods:
        if row["market"] != stat:
            continue
        details = row["information"]
        minutes = details.get("estimated_period_minutes")
        if not _numeric(minutes):
            continue
        label = "First quarter" if row["period"] == "q1" else "First half"
        packet.add(candidate, f'{prefix}:rotation:{row["period"]}', f"{label} workload estimate",
                   f'{label} playing time is estimated at {minutes:.1f} minutes using {row["subject_history"]} prior '
                   'period appearances. The estimate applies to that period.', "opportunities",
                   kind="experimental_estimate", value=details, provenance=timing | {"source": "Verified historical period events"})


def _add_opportunity(packet, candidate, prefix, values, timing):
    summary = {name: point.get("mean") for name, point in (values.get("expected") or {}).items()}
    figures = [f'{value:.1f} {name}' for key, name in STATS.items() if _numeric(value := summary.get(key))]
    proxies = values.get("opportunity_proxies") or {}
    for key, name in (("estimated_opponent_missed_shots_while_on_court", "opponent missed shots during playing time"),
                      ("estimated_teammate_makes_while_on_court", "teammate makes during playing time")):
        if _numeric(value := proxies.get(key)):
            figures.append(f"{value:.1f} {name}")
    if figures:
        packet.add(candidate, f"{prefix}:opportunity", "Experimental opportunity projection",
                   f'Local simulation estimates {", ".join(figures)} conditional on participation. '
                   'On-court opportunity counts are proxy estimates. Direct tracking for potential assists, rebound chances and touches is unavailable.',
                   "opportunities", kind="experimental_estimate", value=values,
                   provenance=timing | {"source": "V6.3 local opportunity simulation"})
