"""Attach sourced V6.3 observations to a manually triggered research packet."""

import logging
from math import isfinite
from numbers import Real

from src.phase1.storage import timestamp
from src.phase63.pregame import _usable, read_bank, simulation_roster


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
        context = (item.get("context_features") or {}) | {
            "lineup_status": lineup.get("status", "unknown"), "expected_starter": lineup.get("started"),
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
            try:
                if not staged and self.minutes_bank is None:
                    self.minutes_bank = build_minutes_bank(self.view, cutoff=self.cutoff)
                minutes = minutes_context(self.bank["minutes"] if staged else self.minutes_bank, game, roster, cutoff=self.cutoff)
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
        return {"minutes": minutes.get(player_id) or {}, "defense": defense,
                "opportunity": opportunities.get(player_id) or opportunities.get(str(player_id)) or {}}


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
    context = evidence["minutes"]
    if minutes := context.get("minutes"):
        packet.add(candidate, f"{prefix}:minutes", "Experimental playing-time distribution",
                   f'Estimated {minutes["mean"]:.1f} minutes if the player appears. The 10th to 90th percentile is '
                   f'{minutes["p10"]:.1f} to {minutes["p90"]:.1f} minutes. '
                   f'Lineup evidence is {context["lineup"]["status"]} and availability is {context["availability"]}.',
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
    _add_opportunity(packet, candidate, prefix, evidence["opportunity"], timing)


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
