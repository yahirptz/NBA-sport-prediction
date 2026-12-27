"""Summarize verified defensive components and documented absence splits."""

from math import isfinite
from numbers import Real


TARGET_RATES = {"points": "adjusted_points_per100", "rebounds": "adjusted_rebounds_per100",
                "assists": "adjusted_assists_per100", "made threes": "adjusted_three_makes_per100",
                "free-throw attempts": "adjusted_free_throw_attempts_per100"}
MIN_ABSENCES = 3
MIN_ACTIVE = 8


def _finite(value):
    return isinstance(value, Real) and isfinite(value)


def _zone(zones, choices):
    selected = [row for row in zones if row["zone"] in choices and _finite(row.get("opponent_adjusted_delta_pps"))]
    attempts = sum(row.get("opponent_adjusted_attempts", 0) for row in selected)
    if not attempts:
        return None
    return {"difference_pps": sum(row["opponent_adjusted_attempts"] * row["opponent_adjusted_delta_pps"]
                                  for row in selected) / attempts,
            "matched_attempts": attempts, "zones": [row["zone"] for row in selected]}


def _absences(teams, minute_bank, opponent, roster):
    if teams.empty or not minute_bank:
        return []
    historical = teams.loc[teams.team_id.eq(opponent)].tail(40)
    cohorts = []
    for player in roster:
        if (player.get("team_id") != opponent or player.get("availability") != "confirmed_unavailable"
                or "stale_injury_report" in (player.get("data_warnings") or ())):
            continue
        identity = player["player_id"]
        profile = minute_bank.get("players", {}).get(str(identity), {})
        if not _finite(profile.get("season_minutes")) or profile["season_minutes"] < 20:
            continue
        rows = [dict(zip(minute_bank["columns"], values, strict=True)) for values in profile["rows"]]
        active = {entry["game_id"] for entry in rows if entry["team_id"] == opponent}
        absent = set(minute_bank.get("absence", {}).get(f"{opponent}:{identity}", ()))
        out_games = historical.loc[historical.game_id.isin(absent - active)]
        active_games = historical.loc[historical.game_id.isin(active - absent)]
        evidence = {"player_id": identity, "player_name": player.get("player_name"), "out_games": len(out_games),
                    "active_games": len(active_games), "evidence_kind": "verified_historical_association", "metrics": {}}
        for label, field in TARGET_RATES.items():
            if field not in historical:
                continue
            out, present = out_games[field].dropna(), active_games[field].dropna()
            if len(out) < MIN_ABSENCES or len(present) < MIN_ACTIVE:
                continue
            raw = float(out.mean() - present.mean())
            evidence["metrics"][label] = {"observed_adjusted_difference": raw,
                                          "shrunk_difference": raw * len(out) / (len(out) + MIN_ACTIVE),
                                          "out_games": len(out), "active_games": len(present)}
        cohorts.append(evidence)
    return sorted(cohorts, key=lambda item: (-item["out_games"], item["player_id"]))


def expand_defense(profile, defense, minute_bank, *, opponent, roster):
    zones = profile.get("zones") or []
    metrics = (profile.get("team") or {}).get("metrics", {})
    return {"rim": _zone(zones, {"restricted_area"}),
            "perimeter": _zone(zones, {"corner_three", "above_break_three"}),
            "defensive_rebound_pct": metrics.get("defensive_rebound_pct"),
            "free_throw_attempts_per100": metrics.get("free_throw_attempts_per100"),
            "personal_fouls_per100": metrics.get("personal_fouls_per100"),
            "absence_cohorts": _absences(defense.teams, minute_bank, opponent, roster),
            "lineup_assignment": "unverified", "source": "Verified final boxes and located historical shots"}
