"""Point-in-time playing-time distributions and observed teammate-absence cohorts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase1.features import EASTERN, LEGACY_FINAL_HOUR, _utc
from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase2.prediction import _injuries
from src.phase3.dataset import regular_box_coordinates
from src.phase42.models import team_history


RECIPE = "phase63-minutes-opportunity-v1"
WINDOWS = (3, 5, 10, 20)
BOX_FIELDS = ("minutes", "usage_pct", "fga", "pts", "ast", "reb", "fta")
PLAYER_GAME = ("game_id", "revision", "game_date", "season", "player_id", "team_id", "home", "started", "played", "pf")
HISTORY_GAMES = 75
HISTORY_DAYS = 440
BLOWOUT_MARGIN = 20
DEFAULT_GROUPS = ("recency", "role", "rest", "environment")


def _plain(value):
    if value is None or pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def _days(values):
    return pd.to_datetime(values.astype("string").str[:10], errors="coerce")


def _local_day(value):
    return timestamp(value).tz_convert(EASTERN).tz_localize(None).normalize()


def _source(view, cutoff):
    players, versions = regular_box_coordinates(view)
    columns = [*PLAYER_GAME, *BOX_FIELDS, "available_at"]
    if players.empty or versions.empty:
        return pd.DataFrame(columns=columns), versions.iloc[:0], pd.DataFrame(), {}
    required_clocks = ["published_at", "completed_at", "observed_at", "retrieved_at"]
    players = players.reindex(columns=[*PLAYER_GAME, *BOX_FIELDS, *required_clocks]).copy()
    players["game_date"] = _days(players.game_date)
    players = players.loc[players.game_date.between(_local_day(cutoff) - pd.Timedelta(days=HISTORY_DAYS + 75),
                                                   _local_day(cutoff), inclusive="left")]
    versions = versions.loc[versions.game_id.isin(players.game_id)].copy()
    versions["known"] = _utc(versions.retrieved_at)
    seed_days = players.drop_duplicates("game_id").set_index("game_id").game_date
    seed = (versions.game_id.map(seed_days) + pd.Timedelta(days=1, hours=LEGACY_FINAL_HOUR)).dt.tz_localize(EASTERN)
    versions["known"] = versions.known.where(~versions.revision.eq("seed"), seed.dt.tz_convert("UTC"))
    versions = (versions.loc[versions.known.notna()].sort_values("known", kind="stable")
                .drop_duplicates(["game_id", "revision"], keep="first"))
    available = pd.DataFrame({clock: _utc(players[clock]) for clock in required_clocks})
    players["published"] = available.max(axis=1)
    proven = players.merge(versions[["game_id", "revision", "known"]], on=["game_id", "revision"],
                           how="inner", validate="m:1")
    proven["available_at"] = proven[["known", "published"]].max(axis=1).where(~proven.revision.eq("seed"), proven.known)
    proven[[*BOX_FIELDS, "pf"]] = proven[[*BOX_FIELDS, "pf"]].apply(pd.to_numeric, errors="coerce")
    proven = proven[columns].dropna(subset=["player_id", "team_id", "game_date", "available_at"])
    teams = team_history(view, cutoff)

    # Reuse the production parser and selection rules, including both publication
    # and retrieval clocks. A late archived report cannot establish pregame absence.
    injuries = view.read("injuries")
    schedule = view.read("games")
    reports = {}
    if not injuries.empty and not schedule.empty:
        schedule = schedule.loc[schedule.status.eq("final") & schedule.tipoff_at.notna()]
        schedule = schedule.drop_duplicates("game_id", keep="last").set_index("game_id")
        teams_with_reports = injuries[["game_id", "team_id"]].dropna().drop_duplicates()
        for game, team in teams_with_reports.itertuples(index=False, name=None):
            if game not in schedule.index:
                continue
            tip = timestamp(schedule.at[game, "tipoff_at"])
            if tip >= cutoff:
                continue
            actual_tip = schedule.loc[game].get("actual_tipoff_at")
            observed_tip = min(tip, timestamp(actual_tip)) if pd.notna(actual_tip) else tip
            detail, known, _ = _injuries(view, game, int(team), observed_tip - pd.Timedelta(microseconds=1), tip)
            if detail:
                reports[str(game), int(team)] = {"known": known, "players": detail}
    return proven, versions, teams, reports, _rotation_source(view, cutoff)


def _rotation_source(view, cutoff):
    from src.phase44.rotations import PLAYER_ROTATIONS, ROTATION_CHECKS
    from src.phase45.opportunities import _received

    stints, checks = view.read(PLAYER_ROTATIONS), view.read(ROTATION_CHECKS)
    if stints.empty or checks.empty:
        return pd.DataFrame()
    checks = checks.assign(available_at=_received(checks, ("retrieved_at", "box_retrieved_at"), ("published_at", "completed_at")))
    recent = checks.loc[checks.state.eq("available") & checks.available_at.le(cutoff)]
    if recent.empty:
        return pd.DataFrame()
    identity = ["game_id", "revision", "box_revision"]
    timing = stints.loc[stints.out_time.gt(stints.in_time)].merge(recent[[*identity, "available_at"]].drop_duplicates(identity),
                                                               on=identity, validate="m:1")
    grouped = (timing.assign(length=(timing.out_time - timing.in_time) / 60, entry=timing.in_time / 60)
               .sort_values(["game_date", "in_time"], kind="stable")
               .groupby([*identity, "game_date", "player_id", "team_id", "available_at"], as_index=False, sort=False))
    return grouped.agg(first_shift_minutes=("length", "first"), first_entry_minutes=("entry", "first"), stints=("entry", "size"))


def _bank(source, cutoff, *, subjects=None):
    players, versions, teams, reports, *rotation_sources = source
    cutoff = timestamp(cutoff)
    result = {"recipe": RECIPE, "cutoff": cutoff.isoformat(), "players": {}, "absence": {}, "absence_days": {}, "teams": {},
              "league_blowout_rate": None, "rotations": {}}
    if players.empty:
        return result
    day = _local_day(cutoff)
    visible = players.loc[players.available_at.le(cutoff) & players.game_date.lt(day)
                          & players.game_date.ge(day - pd.Timedelta(days=HISTORY_DAYS))]
    if visible.empty:
        return result
    chosen = (versions.loc[versions.known.le(cutoff)].sort_values("known", kind="stable")
              .drop_duplicates("game_id", keep="last"))
    visible = visible.merge(chosen[["game_id", "revision"]], on=["game_id", "revision"], validate="m:1")
    visible = (visible.loc[visible.played.eq(True) & visible.minutes.between(.01, 78)]
               .sort_values(["game_date", "game_id"], kind="stable").drop_duplicates(["game_id", "player_id"], keep="last"))
    ids = set(visible.game_id)
    team_days = (visible[["team_id", "game_id", "game_date"]].drop_duplicates(["team_id", "game_id"])
                 .sort_values(["game_date", "game_id"], kind="stable"))
    team_force = team_days.groupby("team_id", sort=False).game_date.diff().dt.days.sub(1).clip(lower=0)
    visible = visible.merge(team_days.assign(rest=team_force)[["team_id", "game_id", "rest"]],
                            on=["team_id", "game_id"], validate="m:1")
    margins = {}
    if not teams.empty:
        past = teams.loc[teams.available_at.le(cutoff) & teams.game_date.lt(day)].tail(500)
        margin = past.home_pts - past.away_pts
        margins = dict(zip(past.game_id, margin.abs(), strict=True))
        result["league_blowout_rate"] = float(margin.abs().ge(BLOWOUT_MARGIN).mean()) if len(past) >= 40 else None
        team_rows = pd.concat([past[["home_team_id"]].rename(columns={"home_team_id": "team_id"}).assign(margin=margin),
                               past[["away_team_id"]].rename(columns={"away_team_id": "team_id"}).assign(margin=-margin)])
        last = team_rows.sort_index(kind="stable").groupby("team_id", sort=False).tail(15)
        for team, sample in last.groupby("team_id", sort=False):
            result["teams"][str(int(team))] = {"games": len(sample), "recent_margin": float(sample.margin.mean()),
                                                "blowouts": int(sample.margin.abs().ge(BLOWOUT_MARGIN).sum())}
    visible["margin"] = visible.game_id.map(margins)
    appearances = visible.groupby(["game_id", "team_id"], sort=False).player_id.agg(set).to_dict()
    for (game, team), report in reports.items():
        if game not in ids or report["known"] > cutoff:
            continue
        for teammate, detail in report["players"].items():
            if detail["availability"] == "confirmed_unavailable" and teammate not in appearances.get((game, team), ()):
                result["absence"].setdefault(f"{team}:{teammate}", []).append(game)
    dates_by_game = team_days.drop_duplicates("game_id").set_index("game_id").game_date.dt.strftime("%Y-%m-%d")
    result["absence_days"] = {game: dates_by_game.at[game] for games in result["absence"].values() for game in games}

    if rotation_sources and not rotation_sources[0].empty:
        rotations = rotation_sources[0]
        detail = rotations.loc[rotations.available_at.le(cutoff) & rotations.game_id.isin(ids)]
        exact = chosen[["game_id", "revision"]].rename(columns={"revision": "box_revision"})
        detail = (detail.merge(exact, on=["game_id", "box_revision"], validate="m:1")
                  .sort_values("available_at", kind="stable").drop_duplicates(["game_id", "player_id"], keep="last")
                  .sort_values("game_date", kind="stable").groupby(["player_id", "team_id"], sort=False).tail(15))
        for (player, team), block in detail.groupby(["player_id", "team_id"], sort=False):
            if len(block) >= 4:
                result["rotations"][f"{int(team)}:{int(player)}"] = {
                    "games": len(block), "median_first_shift_minutes": float(block.first_shift_minutes.median()),
                    "median_first_entry_minutes": float(block.first_entry_minutes.median()),
                    "median_stints": float(block.stints.median()), "status": "verified_player_team_substitution_history",
                    "source": "published, box-reconciled historical rotations", "coach_identity": None}

    last_games = (team_days.groupby("team_id", sort=False).tail(1).set_index("team_id").game_date.dt.strftime("%Y-%m-%d"))
    result["last_team_games"] = {str(int(team)): date for team, date in last_games.items()}
    columns = ("game_id", "game_date", "season", "team_id", "started", "rest", "margin", "pf", *BOX_FIELDS)
    result["columns"] = columns
    visible["game_date"] = visible.game_date.dt.strftime("%Y-%m-%d")
    if subjects is not None:
        visible = visible.loc[visible.player_id.isin(subjects)]
    for player, sample in visible.groupby("player_id", sort=False):
        last_season = sample.iloc[-1].season
        season = sample.loc[sample.season.eq(last_season)]
        result["players"][str(int(player))] = {
            "season": _plain(last_season), "season_minutes": float(season.minutes.mean()) if len(season) else None,
            "season_games": int(len(season)), "rows": [[_plain(value) for value in row] for row in
                                                        sample[list(columns)].tail(HISTORY_GAMES).itertuples(index=False, name=None)],
        }
    return result


def build_minutes_bank(view, *, cutoff):
    """Pre-stage compact dated evidence off the final forecast path."""
    at = timestamp(cutoff)
    return _bank(_source(view, at), at)


def _cohorts(player, team, teammate, records, absent, present):
    key = f"{team}:{teammate}"
    absent_ids, played_ids = set(absent.get(key, ())), {row["game_id"] for row in present if row["team_id"] == team}
    same_team = [row for row in records if row["team_id"] == team]
    without = [row for row in same_team if row["game_id"] in absent_ids]
    with_player = [row for row in same_team if row["game_id"] in played_ids and row["game_id"] not in absent_ids]
    # Prefer controls the focal player played in near the absent games and in the
    # same observed role. Those are historical roles, not a current starter claim.
    comparisons = []
    for role in (True, False, None):
        cases = [row for row in without if row["started"] is role]
        controls = [row for row in with_player if row["started"] is role]
        if not cases or len(controls) < 2:
            continue
        for row in cases:
            day = pd.Timestamp(row["game_date"])
            nearby = [other for other in controls if abs((pd.Timestamp(other["game_date"]) - day).days) <= 90]
            if len(nearby) >= 2:
                comparisons.append((row, nearby))
    controls_used = {row["game_id"] for _, nearby in comparisons for row in nearby}
    impact = {"teammate_id": teammate, "observed_absence_games": len(without), "played_together_games": len(with_player),
              "matched_absence_games": len(comparisons), "matched_control_games": len(controls_used),
              "status": "limited_history", "metrics": {},
              "basis": "Earlier verified nonparticipation with explicit pregame out status, compared with games played together. "
                       "Controls match the focal player's observed role within 90 days. Differences are observational."}
    if len(comparisons) < 3 or len(controls_used) < 6 or teammate == player:
        return impact
    for stat in BOX_FIELDS:
        pairs = [(row[stat], np.mean(values)) for row, controls in comparisons if row[stat] is not None
                 and len(values := [other[stat] for other in controls if other[stat] is not None]) >= 2]
        if len(pairs) >= 3:
            observed, compared = np.asarray(pairs).T
            difference = float(np.mean(observed - compared))
            impact["metrics"][stat] = {"matched_games": len(pairs), "with_absence": float(np.mean(observed)),
                                        "played_together": float(np.mean(compared)), "observed_difference": difference,
                                        "shrunk_difference": difference * len(pairs) / (len(pairs) + 8)}
    if impact["metrics"]:
        impact["status"] = "observed_comparison"
    return impact


def _game_environment(bank, team, opponent):
    home, away = (bank["teams"].get(str(identity), {}) for identity in (team, opponent))
    league = bank["league_blowout_rate"]
    count = home.get("games", 0) + away.get("games", 0)
    if league is None or min(home.get("games", 0), away.get("games", 0)) < 6:
        return {"blowout_probability": None, "sample": count, "estimated_margin_gap": None}
    return {"blowout_probability": (home["blowouts"] + away["blowouts"] + 24 * league) / (count + 24),
            "sample": count, "estimated_margin_gap": float(abs(home["recent_margin"] - away["recent_margin"])),
            "blowout_definition": "absolute final margin at least 20 points", "source": "estimated from verified team box scores"}


def _minute_distribution(records, season, *, team, expected, lineup, rest, environment, adjustment=0., groups=None):
    eligible = set(DEFAULT_GROUPS if groups is None else groups)
    recent = records[-20:]
    observed = np.asarray([row["minutes"] for row in recent], dtype=float)
    weights = np.ones(len(recent), dtype=float)
    if "recency" in eligible:
        weights *= np.exp2(np.arange(1 - len(recent), 1) / 6)
    if "role" in eligible:
        same_team = np.array([row["team_id"] == team for row in recent])
        if same_team.sum() >= 4:
            weights *= np.where(same_team, 1., .45)
        known_role = np.array([row["started"] is expected for row in recent])
        if isinstance(expected, bool) and known_role.sum() >= 4:
            weights *= np.where(known_role, 1., .35 if lineup == "confirmed" else .66)
    if "rest" in eligible and rest is not None:
        similar = np.array([row["rest"] is not None and (row["rest"] == 0) == (rest == 0) for row in recent])
        if similar.sum() >= 4:
            weights *= np.where(similar, 1., .65)
    if "environment" in eligible and environment["blowout_probability"] is not None:
        blowout = np.array([row["margin"] is not None and row["margin"] >= BLOWOUT_MARGIN for row in recent])
        supported = np.array([row["margin"] is not None for row in recent])
        close = supported & ~blowout
        if min(blowout.sum(), close.sum()) >= 4:
            recent_rate = weights[blowout].sum() / weights[supported].sum()
            shift = np.clip(environment["blowout_probability"] - recent_rate, -.25, .25)
            weights[blowout] *= 1 + shift
            weights[close] *= 1 - shift
    foul_rows = np.array([row["pf"] is not None for row in recent])
    high_foul = np.array([row["pf"] is not None and row["pf"] >= 5 for row in recent])
    other_foul = foul_rows & ~high_foul
    if "foul" in eligible and min(high_foul.sum(), other_foul.sum()) >= 3:
        latest = np.arange(len(recent)) >= len(recent) - 5
        earlier_count = int((foul_rows & ~latest).sum())
        later_count = int((foul_rows & latest).sum())
        if earlier_count >= 6 and later_count >= 3:
            prior = (high_foul & ~latest).sum() / earlier_count
            recent_rate = ((high_foul & latest).sum() + 8 * prior) / (later_count + 8)
            shift = np.clip(recent_rate - prior, -.15, .15)
            weights[high_foul] *= 1 + shift
            weights[other_foul] *= 1 - shift
    weights /= weights.sum()
    # The longer season context is available as an independently testable prior.
    season_anchor = season.get("season_minutes")
    if "season" in eligible and season_anchor is not None and season.get("season_games", 0) > len(observed):
        weight = min(.12, (season["season_games"] - len(observed)) / 150)
        observed = np.append(observed, season_anchor)
        weights = np.append(weights * (1 - weight), weight)
    if "injury" in eligible:
        observed = np.clip(observed + adjustment, 0., 78.)
    order = np.argsort(observed, kind="stable")
    observed, weights = observed[order], weights[order]
    cdf = weights.cumsum()
    quantiles = observed[np.searchsorted(cdf, (.1, .5, .9), side="left")]
    mean = float(observed @ weights)
    pf = [row["pf"] for row in recent if row["pf"] is not None]
    recent_roles = [row for row in recent[-5:] if row["started"] is not None]
    older_roles = [row for row in recent[:-5] if row["started"] is not None]
    recent_start_change = (float(np.mean([row["started"] for row in recent_roles]) - np.mean([row["started"] for row in older_roles]))
                           if len(recent_roles) >= 3 and len(older_roles) >= 5 else None)
    return {"mean": mean, "p10": float(quantiles[0]), "p50": float(quantiles[1]), "p90": float(quantiles[2]),
            "sd": float(np.sqrt(((observed - mean) ** 2) @ weights)), "support": observed.tolist(), "weights": weights.tolist(),
            "sample": len(recent), "effective_sample": float(1 / (weights ** 2).sum()),
            "minutes_mean_by_window": {str(window): float(np.mean([row["minutes"] for row in recent[-window:]])) for window in WINDOWS},
            "season_mean": season_anchor, "season_games": season.get("season_games", 0),
            "recent_start_share_change": recent_start_change,
            "foul_history": {"games": len(pf), "five_plus_fouls": sum(value >= 5 for value in pf),
                             "interpretation": "Verified historical box-score foul counts. Exact foul-trouble timing unavailable."},
            "conditional_on_participation": True, "sample_status": "supported" if len(recent) >= 8 else "limited",
            "source": "Estimated weighted empirical distribution from earlier verified box scores"}


def minutes_context(bank, game, frozen_rows, *, cutoff, groups=None):
    """Build game context from an already staged bank and frozen availability evidence."""
    at = timestamp(cutoff)
    if (bank.get("recipe") != RECIPE or timestamp(bank["cutoff"]) > at or at >= timestamp(game["tipoff_at"])
            or pd.notna(game.get("actual_tipoff_at")) and at >= timestamp(game["actual_tipoff_at"])):
        return {}
    output = {}
    player_records = {}

    def player_history(player):
        if player not in player_records:
            segment = bank["players"].get(str(player), {})
            player_records[player] = [dict(zip(bank.get("columns", ()), row, strict=True)) for row in segment.get("rows", ())]
        return player_records[player]

    for row in frozen_rows:
        player, team, opponent = (int(row[key]) for key in ("player_id", "team_id", "opponent_id"))
        if player in output:
            continue
        context = row.get("context_features") or {}
        availability, lineup = row.get("availability") or "missing", context.get("lineup_status") or "unknown"
        expected = context.get("expected_starter") if lineup in {"confirmed", "projected"} else None
        if "stale_lineup" in (row.get("data_warnings") or ()):
            lineup, expected = "stale", None
        if "stale_injury_report" in (row.get("data_warnings") or ()):
            availability = "stale"
        roster = player_history(player)
        previous = bank.get("last_team_games", {}).get(str(team))
        rest = max(0, (_local_day(game["tipoff_at"]) - pd.Timestamp(previous)).days - 1) if previous else None
        environment = _game_environment(bank, team, opponent)
        supported_out = () if availability == "stale" else context.get("confirmed_unavailable_teammate_ids") or ()
        impacts = [_cohorts(player, team, teammate, roster, bank["absence"], player_history(teammate))
                   for teammate in sorted(set(supported_out) - {player})]
        adjusted = sorted((item for item in impacts if "minutes" in item["metrics"]),
                          key=lambda item: (item["matched_absence_games"], item["matched_control_games"]), reverse=True)
        # Estimates for co-absences can share the same games. Treat them as
        # alternative scenarios and use at most one supported redistribution.
        adjustment = float(np.clip(adjusted[0]["metrics"]["minutes"]["shrunk_difference"], -6., 6.)) if adjusted else 0.
        absent = set(bank["absence"].get(f"{team}:{player}", ()))
        latest_appearance = roster[-1]["game_date"] if roster else None
        missed_after_appearance = any(bank.get("absence_days", {}).get(item, "") > latest_appearance for item in absent) if roster else False
        projected = (_minute_distribution(roster, bank["players"][str(player)], team=team, expected=expected, lineup=lineup,
                                         rest=rest, environment=environment, adjustment=adjustment, groups=groups)
                     if roster and availability != "confirmed_unavailable" else None)
        if projected:
            projected["absence_scenario_minutes"] = adjustment if adjusted else None
            projected["absence_adjustment_minutes"] = adjustment if adjusted and groups is not None and "injury" in groups else None
            projected["adjustment_teammate_id"] = adjusted[0]["teammate_id"] if adjusted else None
        output[player] = {"minutes": projected, "availability": availability, "reported_status": row.get("injury_status"),
                          "lineup": {"status": lineup, "expected_starter": expected}, "injury_impacts": impacts,
                          "rest_days": rest, "back_to_back": rest == 0 if rest is not None else None,
                          "game_environment": environment,
                          "return_from_injury": "explicitly_available_after_observed_absence" if
                          availability == "confirmed_available" and missed_after_appearance else "unestablished",
                          "coach_substitution_patterns": bank.get("rotations", {}).get(f"{team}:{player}", {
                              "status": "unavailable", "reason": "Insufficient prior verified player-team rotation evidence",
                              "coach_identity": None}), "version": RECIPE}
    return output


def build_minutes_context(view, game, frozen_rows, *, cutoff):
    """Reconstruct context for an explicit local analysis."""
    return minutes_context(build_minutes_bank(view, cutoff=cutoff), game, frozen_rows, cutoff=cutoff)


def benchmark(root, as_of):
    """Replay V6.2's matched official cohort with a bank staged before each game date."""
    from src.phase2.ledger import Ledger
    from src.phase3.deployment import paired_day_bootstrap
    from src.phase3.training import regression_metrics
    from src.phase62.errors import _measured, latest_evaluations

    at = timestamp(as_of)
    ledger = Ledger(root)
    raw = ledger.evaluations(official_only=True, model_only=True, history=True)
    visible, _ = latest_evaluations(raw, at)
    rows = [row for row in visible if row["evaluation_status"] == "evaluated" and row["outcome"] in (0, 1)]
    measures = _measured(root, "production", rows)
    by_day = defaultdict(dict)
    for row in rows:
        measurement = measures.get((row["snapshot_id"], row["prediction_id"], row["box_revision"]), {}).get("minutes")
        if measurement and measurement.get("expected") is not None and measurement.get("actual") is not None:
            by_day[row["game_date"]].setdefault((row["game_id"], row["player_id"]), (row, measurement))
    view = ParquetStore(root).view()
    source = _source(view, at)
    groups = DEFAULT_GROUPS
    modes = {"default": groups, "with_injury_scenario": (*groups, "injury"), "with_season_anchor": (*groups, "season"),
             "with_foul_history": (*groups, "foul"),
             **{f"without_{group}": tuple(other for other in groups if other != group) for group in groups},
             "uniform_recent20": ()}
    forecasts = defaultdict(list)
    for day, items in sorted(by_day.items()):
        cutoff = min(timestamp(row["cutoff_at"]) for row, _ in items.values())
        subjects = {row["player_id"] for row, _ in items.values()}
        subjects |= {focal for row, _ in items.values() for focal in (row.get("context_features") or {}).get(
            "confirmed_unavailable_teammate_ids", ())}
        bank = _bank(source, cutoff, subjects=subjects)
        for row, measured in items.values():
            game = {"tipoff_at": row["scheduled_tipoff_at"], "actual_tipoff_at": row.get("actual_tipoff_at")}
            point = {"date": day, "actual": measured["actual"], "reference": measured["expected"]}
            for label, method in modes.items():
                context = minutes_context(bank, game, [row], cutoff=row["cutoff_at"], groups=method)
                info = context.get(row["player_id"], {})
                distribution = info.get("minutes")
                if distribution is None:
                    continue
                history_starts = row.get("context_features", {}).get("recent_start_fraction")
                role = "unknown" if history_starts is None else "starter" if history_starts >= .8 else "bench" if history_starts <= .2 else "variable"
                forecasts[label].append(point | {"prediction": distribution["mean"], "p10": distribution["p10"],
                                                  "p90": distribution["p90"], "role": role,
                                                  "lineup": info["lineup"]["status"],
                                                  "supported_injury_scenario": distribution["adjustment_teammate_id"] is not None,
                                                  "verified_rotation": info["coach_substitution_patterns"]["status"] != "unavailable"})

    def compare(group):
        return {"matched_v62": regression_metrics(group.actual, group.reference),
                "v63": regression_metrics(group.actual, group.prediction, lower=group.p10, upper=group.p90),
                "paired_mae_delta": float((abs(group.prediction - group.actual) - abs(group.reference - group.actual)).mean()),
                "paired_date_95pct": paired_day_bootstrap(group.date, abs(group.prediction - group.actual) - abs(group.reference - group.actual)),
                "dates": int(group.date.nunique())}

    full = pd.DataFrame(forecasts["default"])
    if full.empty:
        return {"status": "no_matched_rows", "external_requests": 0}
    trials = {name: compare(pd.DataFrame(cases)) | {"changed_vs_default": int(np.count_nonzero(
        np.abs(np.asarray([row["prediction"] for row in cases]) - full.prediction.to_numpy()) > 1e-10))}
              for name, cases in forecasts.items()}
    return {"status": "retrospective_locked_replay", "as_of": at.isoformat(), "external_requests": 0,
            "archived_v62_rows": sum(len(day) for day in by_day.values()), "rows": len(full), "dates": int(full.date.nunique()),
            "lineups": {str(key): int(count) for key, count in full.lineup.value_counts().items()},
            "supported_absence_scenario_rows": int(full.supported_injury_scenario.sum()),
            "verified_rotation_rows": int(full.verified_rotation.sum()),
            "trials": trials,
            "roles": {role: compare(group) for role, group in full.groupby("role", sort=False)},
            "scope": "Matched V6.2 previously logged minute expectations and final-box actuals. "
                     "Each replay bank uses verified sources available before that date's first forecast and excludes same-day outcomes. "
                     "This diagnostic estimates minutes given participation and does not claim prospective improvement."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.root, args.as_of or utc_now())
    atomic_bytes(args.output, json.dumps(result, indent=2, allow_nan=False).encode())


if __name__ == "__main__":
    main()
