"""Read-only chronological feature and joint-simulation trials for CourtPredict V6.1."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase3.dataset import build_dataset
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import probability_metrics, regression_metrics
from src.phase42.advanced import read_advanced
from src.phase42.model_benchmark import _chronological_minutes
from src.phase42.models import team_design, team_history
from src.phase43.benchmark import THRESHOLDS, _lagged_role_context, _logit, _shot_context
from src.phase45.opportunities import opportunity_profiles
from src.phase45.store import read_saved


KEY = ["game_id", "player_id"]
TARGETS = tuple(THRESHOLDS)
START = "2025-10-21"
SPLIT = "2026-01-16"
END = "2026-04-12"
OPPORTUNITIES = ("opportunity_team_missed_fga_per_minute", "opportunity_opponent_missed_fga_per_minute",
                 "opportunity_teammate_fgm_per_minute")


def _lagged_profile(frame, groups, prefix, window, minimum):
    values = [f"actual_{target}" for target in TARGETS]
    dates = frame.groupby([*groups, "game_date"], as_index=False, observed=True)[values].mean()
    previous = dates.sort_values("game_date", kind="stable").reset_index(drop=True)
    new = tuple(f"{prefix}_{target}" for target in TARGETS)
    previous[list(new)] = (previous.groupby(groups, sort=False, observed=True)[values]
                           .rolling(window, min_periods=minimum).mean().droplevel(list(range(len(groups))))
                           .reindex(previous.index).to_numpy())
    joined = pd.merge_asof(frame[[*KEY, *groups[1:], "game_date"]].sort_values("game_date"),
                           previous[[*groups, "game_date", *new]], by=groups, on="game_date", allow_exact_matches=False)
    return frame.merge(joined[[*KEY, *new]], on=KEY, how="left", validate="1:1"), new


def _venue_change(teams):
    fields = ["game_id", "game_date", "home_team_id", "away_team_id", "neutral_site"]
    rows = []
    for side in ("home", "away"):
        recorded = teams[fields].copy()
        recorded["team_id"] = recorded[f"{side}_team_id"]
        recorded["venue"] = recorded.home_team_id.where(~recorded.neutral_site)
        recorded["side"] = side
        rows.append(recorded)
    schedule = pd.concat(rows).sort_values(["game_date", "game_id"], kind="stable")
    grouped = schedule.groupby("team_id", sort=False)
    previous_venue = grouped.venue.shift()
    previous_day = grouped.game_date.shift()
    schedule["venue_changed"] = previous_venue.ne(schedule.venue).where(
        previous_venue.notna() & schedule.venue.notna() & previous_day.lt(schedule.game_date)).astype(float)
    return schedule.pivot(index="game_id", columns="side", values="venue_changed").add_suffix("_venue_changed").reset_index()


def _archive(view, cutoff, start, split, end):
    raw = build_dataset(view, cutoff, include_operational=False).frame
    if raw.empty:
        return raw, {}, [], {}
    raw = raw.loc[raw.game_date.between(pd.Timestamp(start) - pd.Timedelta(days=400), end)].copy()
    raw, matchup = _lagged_profile(raw, ["player_id", "opponent"], "matchup", 8, 2)
    venues = raw.loc[raw.home.notna()].copy()
    venues, home_away = _lagged_profile(venues, ["player_id", "home"], "venue", 20, 4)
    raw = raw.merge(venues[[*KEY, *home_away]], how="left", on=KEY, validate="1:1")
    raw = _lagged_role_context(raw).loc[lambda row: row.game_date.ge(start) & row.games_prior.ge(5)].copy()
    groups = {"projected_minutes": ["projected_minutes"],
              "historical_start_and_rotation": ["mean_started_10", "prior_team_minutes_5", "prior_team_games"],
              "offensive_defensive_efficiency": ["home_offense", "away_offense", "home_defense", "away_defense"],
              "opponent_box_allowed": ["opponent_points_allowed_10", "opponent_rebounds_allowed_10", "opponent_assists_allowed_10"],
              "opponent_usage_role_proxy": [f"opponent_role_{stat}_per36" for stat in TARGETS],
              "player_opponent_matchup_history": list(matchup),
              "home_away_splits": ["home", *home_away],
              "rest_fatigue_back_to_back": ["days_rest", "back_to_back", "team_days_rest", "workload_minutes_7d", "prior_games_7d"],
              "venue_change_schedule_proxy": ["home_venue_changed", "away_venue_changed"],
              "pace_expected_possessions": ["home_pace", "away_pace"],
              "blowout_and_rotation_proxies": ["absolute_net_rating_gap", "minute_role_change", "minute_volatility"],
              "recent_performance_and_usage_change": ["minute_role_change", "mean_usage_pct_10", *[f"recent_{stat}_trend" for stat in TARGETS]],
              "rebounds_assists_opportunity_proxies": ["mean_oreb_10", "mean_dreb_10", "mean_fga_10", "mean_fta_10", "mean_tov_10"],
              "verified_play_by_play_opportunities": list(OPPORTUNITIES)}
    teams = team_history(view, cutoff)
    teams = teams.loc[teams.game_date.between(pd.Timestamp(start) - pd.Timedelta(days=280), end)] if not teams.empty else teams
    if not teams.empty:
        design = team_design(teams)
        if not design.empty:
            raw = raw.merge(design.drop(columns=["game_date", "available_at"]), on="game_id", how="left", validate="m:1")
            raw = raw.merge(_venue_change(teams), on="game_id", how="left", validate="m:1")
            raw["absolute_net_rating_gap"] = (raw.home_net - raw.away_net).abs()
    raw["minute_role_change"] = raw.mean_minutes_3 - raw.mean_minutes_10
    raw["minute_volatility"] = (raw.last_minutes - raw.mean_minutes_10).abs()
    for stat in TARGETS:
        raw[f"recent_{stat}_trend"] = raw[f"mean_{stat}_3"] - raw[f"mean_{stat}_20"]
    shots = read_advanced(view, "shots", cutoff)
    raw, zones = _shot_context(raw, shots)
    groups["shot_location_and_defensive_zones"] = zones
    exposures, _ = read_saved(view, cutoff=cutoff)
    if not exposures.empty:
        raw = raw.join(opportunity_profiles(exposures, raw, strict=False)[list(OPPORTUNITIES)])
    fit = raw.loc[raw.game_date.lt(split)]
    held = raw.loc[raw.game_date.ge(split)]
    folds = []
    if len(fit) >= 200 and not held.empty:
        (fit, held), folds = _chronological_minutes(fit, (held,))
    return pd.concat([fit, held], ignore_index=True), groups, folds, {
        "located_shots": int(len(shots)), "on_court_player_game_rows": int(len(exposures)),
        "game_day_order": "Same-day results excluded. Later retrieval of historical shots is not evidence that they were available pregame."}


def _fit_probability(fit, test, fields):
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LogisticRegression(C=.25, max_iter=200))
    model.fit(fit[list(fields)], fit.outcome)
    return model.predict_proba(test[list(fields)])[:, 1]


def _trial(fit, test, base, add, *, minimum=(200, 12, 100, 8)):
    available = [column for column in add if column in fit and fit[column].notna().any()]
    if not available:
        return {"status": "unavailable", "reason": "No verified fit observations for this group", "covered_holdout_rows": 0}
    # Each ablation and its fitted baseline use exactly the same supported rows.
    fit = fit.loc[fit[available].notna().any(axis=1)]
    total_holdout = len(test)
    test = test.loc[test[available].notna().any(axis=1)]
    details = {"fit_rows": len(fit), "fit_dates": int(fit.game_date.nunique()), "covered_holdout_rows": len(test),
               "holdout_dates": int(test.game_date.nunique()), "features": available,
               "holdout_coverage": len(test) / total_holdout if total_holdout else 0.}
    observed = [len(fit), details["fit_dates"], len(test), details["holdout_dates"]]
    if any(known < floor for known, floor in zip(observed, minimum, strict=True)) or fit.outcome.nunique() < 2:
        return details | {"status": "insufficient_samples"}
    reference = _fit_probability(fit, test, base)
    candidate = _fit_probability(fit, test, (*base, *available))
    delta = (candidate - test.outcome)**2 - (reference - test.outcome)**2
    interval = paired_day_bootstrap(test.game_date, delta)
    direction = ("lower" if interval["upper"] < 0 else "higher" if interval["lower"] > 0 else "inconclusive")
    return details | {"status": "research_only", "matched_baseline": probability_metrics(test.outcome, reference),
                      "candidate": probability_metrics(test.outcome, candidate), "brier_delta": float(delta.mean()),
                      "pointwise_direction": direction, "paired_day_interval": [interval["lower"], interval["upper"]]}


def _frozen_feature_trials(frame, groups, predictions, split):
    report = {}
    for stat in TARGETS:
        path = predictions / f"{stat}.parquet"
        if not path.is_file() or frame.empty:
            report[stat] = {"status": "unavailable", "reason": "Frozen academic probabilities or historical inputs unavailable"}
            continue
        frozen = pd.read_parquet(path, columns=[*KEY, "selected", "outcome"])
        data = frame.merge(frozen, on=KEY, validate="1:1").dropna(subset=["selected", "outcome"])
        data["forecast_logit"] = _logit(data.selected)
        fit, test = data.loc[data.game_date.lt(split)], data.loc[data.game_date.ge(split)]
        base = ("forecast_logit",)
        report[stat] = {"holdout_rows": len(test), "holdout_dates": int(test.game_date.nunique()),
                        "frozen_academic": probability_metrics(test.outcome, test.selected),
                        "groups": {name: _trial(fit, test, base, columns) for name, columns in groups.items()}}
    return report


def _received(records):
    clocks = (field for field in ("available_at", "retrieved_at", "published_at", "source_updated_at") if field in records)
    return pd.concat([pd.to_datetime(records[field], format="mixed", utc=True, errors="coerce") for field in clocks],
                     axis=1).max(axis=1)


def _position_allowed(saved, roster):
    """Grade historical encounters using roster designations frozen before each forecast."""
    if saved.empty or roster.empty:
        return saved
    official = roster.loc[roster.position_source.eq("nba_roster") & roster.position.notna()].copy()
    official["position_observed"] = _received(official)
    official = official.dropna(subset=["position_observed", "team_id", "player_id"])
    official = official.astype({"team_id": "int64", "player_id": "int64"})
    keys = ["team_id", "player_id"]
    lined = pd.merge_asof(saved.sort_values("cutoff_at"),
                          official[[*keys, "position", "position_observed"]].sort_values("position_observed"),
                          left_on="cutoff_at", right_on="position_observed", by=keys,
                          allow_exact_matches=False, tolerance=pd.Timedelta(days=21))
    fields = ["opponent_id", "position", "target"]
    identity = [*KEY, "target", "threshold"]
    known = lined.dropna(subset=[*fields, "actual_value", "actual_minutes", "evaluated_at"])
    known = known.loc[known.actual_minutes.gt(0)].sort_values("evaluated_at").drop_duplicates(identity, keep="first")
    indexed = {key: rows for key, rows in known.groupby(fields, sort=False)}
    exposures = np.full(len(lined), np.nan)
    for index, row in enumerate(lined.itertuples(index=False)):
        donor = indexed.get((row.opponent_id, row.position, row.target))
        if donor is None:
            continue
        prior = donor.loc[donor.game_date.lt(row.game_date) & donor.evaluated_at.lt(row.cutoff_at)]
        matches = prior.sort_values("game_date").game_id.drop_duplicates().tail(12)
        selected = prior.loc[prior.game_id.isin(matches)]
        if len(matches) >= 2 and selected.actual_minutes.sum() >= 45:
            exposures[index] = 36 * selected.actual_value.sum() / selected.actual_minutes.sum()
    return lined.assign(opponent_listed_position_per36=exposures)


def _arena_distance(earlier, current):
    previous_lat, previous_long = np.radians(earlier)
    next_lat, next_long = np.radians(current)
    chord = (np.sin((next_lat - previous_lat) / 2)**2 + np.cos(previous_lat) * np.cos(next_lat)
             * np.sin((next_long - previous_long) / 2)**2)
    return float(12_742 * np.arcsin(np.sqrt(np.clip(chord, 0, 1))))


def _travel_context(saved, games):
    if saved.empty or games.empty:
        return saved
    geometry = ["venue_latitude", "venue_longitude"]
    schedule = games.copy()
    schedule["known_at"] = _received(schedule)
    for name in geometry:
        schedule[name] = pd.to_numeric(schedule[name], errors="coerce")
    schedule = schedule.loc[schedule.venue_latitude.abs().le(90) & schedule.venue_longitude.abs().le(180)]
    schedule = schedule.assign(game_date=schedule.game_date.astype(str).str.slice(0, 10)).dropna(subset=["known_at"])
    distances = []
    questions = saved[["game_id", "game_date", "cutoff_at", "team_id"]].drop_duplicates()
    for row in questions.itertuples(index=False):
        visible = schedule.loc[schedule.known_at.lt(row.cutoff_at)]
        current = visible.loc[visible.game_id.eq(row.game_id)].sort_values("known_at").tail(1)
        prior = visible.loc[visible.game_date.lt(row.game_date) & visible.status.eq("final")
                           & (visible.home_team_id.eq(row.team_id) | visible.away_team_id.eq(row.team_id))]
        prior = prior.sort_values(["game_date", "known_at"]).tail(1)
        if not current.empty and not prior.empty:
            days = (pd.Timestamp(row.game_date) - pd.Timestamp(prior.game_date.iloc[0])).days
            if 0 < days <= 7:
                distances.append({"game_id": row.game_id, "team_id": row.team_id, "cutoff_at": row.cutoff_at,
                                  "arena_distance_km": _arena_distance(prior[geometry].iloc[0], current[geometry].iloc[0])})
    return (saved.merge(pd.DataFrame(distances), on=["game_id", "team_id", "cutoff_at"], how="left", validate="m:1")
            if distances else saved)


def _prospective_trials(root, cutoff, view):
    path = Path(root) / "predictions.sqlite3"
    if not path.is_file():
        return {"status": "unavailable", "reason": "No official forecast ledger"}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        saved = pd.read_sql_query("""
            SELECT g.game_id, g.game_date, p.player_id, p.target, p.threshold, p.model_version,
                   p.probability, e.outcome, s.created_at, b.evaluated_at, s.cutoff_at,
                   e.actual_value, json_extract(e.actual, '$.minutes') AS actual_minutes,
                   p.model_name, pl.team_id, pl.opponent_id,
                   CASE WHEN pl.availability IN ('confirmed_available', 'uncertain', 'confirmed_unavailable')
                        THEN pl.availability = 'uncertain' END AS injury_uncertain,
                   CASE WHEN json_extract(pl.player, '$.context_features.reported_availability_count') > 0
                        THEN json_array_length(pl.player, '$.context_features.confirmed_unavailable_teammate_ids')
                   END AS unavailable_teammates,
                   json_extract(pl.player, '$.context_features.missing_teammate_usage') AS missing_teammate_usage,
                   json_extract(pl.player, '$.context_features.missing_teammate_minutes') AS missing_teammate_minutes,
                   CASE WHEN json_extract(pl.player, '$.context_features.lineup_status') IN ('projected', 'confirmed')
                        THEN json_extract(pl.player, '$.context_features.expected_starter') END AS pregame_starter,
                   json_extract(pl.player, '$.context_features.recent_start_fraction') AS recent_start_fraction,
                   json_extract(pl.player, '$.context_features.recent_minutes_mean_10') AS saved_recent_minutes
              FROM games g JOIN snapshots s ON s.id=g.official_snapshot_id
              JOIN predictions p ON p.payload_id=s.payload_id
              JOIN players pl ON pl.payload_id=p.payload_id AND pl.player_id=p.player_id
              JOIN evaluation_batches b ON b.game_id=g.game_id
              JOIN evaluations e ON e.batch_id=b.id AND e.prediction_id=p.id
             WHERE g.game_id LIKE '002%' AND p.kind='model' AND p.comparison='>='
               AND ((p.target='pts' AND p.threshold=20) OR (p.target='reb' AND p.threshold=5)
                    OR (p.target='ast' AND p.threshold=3))
               AND s.stage='final' AND julianday(s.created_at)<julianday(s.scheduled_tipoff_at)
               AND julianday(s.cutoff_at)<julianday(s.scheduled_tipoff_at)
               AND (g.actual_tipoff_at IS NULL OR (julianday(s.created_at)<julianday(g.actual_tipoff_at)
                    AND julianday(s.cutoff_at)<julianday(g.actual_tipoff_at)))
               AND julianday(b.evaluated_at)<=julianday(?) AND julianday(b.evaluated_at)>julianday(s.created_at)
               AND e.status='evaluated' AND e.outcome IS NOT NULL ORDER BY b.id,p.id
        """, db, params=(cutoff.isoformat(),))
    saved = saved.dropna(subset=["probability", "outcome", "team_id", "opponent_id"]).copy()
    saved = saved.astype({"team_id": "int64", "opponent_id": "int64", "player_id": "int64"})
    for name in ("created_at", "cutoff_at", "evaluated_at"):
        saved[name] = pd.to_datetime(saved[name], utc=True, format="mixed")
    dates = sorted(saved.game_date.unique())
    if len(dates) < 4:
        return {"status": "insufficient_samples", "dates": len(dates), "rows": len(saved)}
    boundary = dates[int(len(dates) * .70)]
    saved = _position_allowed(saved, view.read("rosters"))
    saved = _travel_context(saved, view.read("games"))
    saved = saved.sort_values("evaluated_at", kind="stable")
    test_start = saved.loc[saved.game_date.ge(boundary), ["created_at", "cutoff_at"]].min().min()
    admission = [*KEY, "target", "threshold"]
    fit = saved.loc[saved.game_date.lt(boundary) & saved.evaluated_at.lt(test_start)].drop_duplicates(admission, keep="last")
    holdout = saved.loc[saved.game_date.ge(boundary)].drop_duplicates(admission, keep="last")
    candidates = {"captured_injury_and_teammate_availability": ["injury_uncertain", "unavailable_teammates"],
                  "captured_redistributed_usage_minutes": ["missing_teammate_usage", "missing_teammate_minutes"],
                  "captured_lineup_and_starter": ["pregame_starter", "recent_start_fraction"],
                  "captured_recent_minutes": ["saved_recent_minutes"],
                  "opponent_allowed_by_listed_position": ["opponent_listed_position_per36"],
                  "schedule_arena_distance": ["arena_distance_km"]}
    outcomes = {}
    for stat in TARGETS:
        test = holdout.loc[holdout.target.eq(stat)].copy()
        earlier = fit.loc[fit.target.eq(stat)].merge(test[["model_name", "model_version"]].drop_duplicates(),
                                                    on=["model_name", "model_version"], validate="m:1")
        for selection in (earlier, test):
            selection["forecast_logit"] = _logit(selection.probability)
        outcomes[stat] = {"original_locked_forecast": probability_metrics(test.outcome, test.probability),
                          "groups": {name: _trial(earlier, test, ("forecast_logit",), fields, minimum=(120, 6, 50, 3))
                                     for name, fields in candidates.items()}}
    return {"status": "replayed_on_genuine_locked_forecasts", "first_holdout_date": boundary,
            "holdout_dates": int(holdout.game_date.nunique()), "holdout_games": int(holdout.game_id.nunique()),
            "fit_dates": int(fit.game_date.nunique()), "fit_games": int(fit.game_id.nunique()),
            "targets": outcomes, "prospectively_published_candidates": 0,
            "scope": "Only the original forecasts were issued before the outcomes. Candidate differences are chronological replay."}


def _scenarios(frame, pair=False):
    frame = frame.copy()
    frame["minutes_context"] = frame.get("projected_minutes", frame.mean_minutes_10).fillna(frame.mean_minutes_10)
    frame = frame.loc[frame.minutes_context.notna()].copy()
    for column in ("home_pace", "away_pace", "home_pts", "away_pts", "home_points_for", "away_points_for"):
        if column not in frame:
            frame[column] = np.nan
    frame["scoring_environment"] = frame.home_points_for + frame.away_points_for
    frame["pace_environment"] = (frame.home_pace + frame.away_pace) / 2
    frame["game_points"] = frame.home_pts + frame.away_pts
    fields = ["minutes_context", "minute_role_change", "mean_usage_pct_10", "scoring_environment", "pace_environment"]
    if not pair:
        frame = frame.dropna(subset=["actual_pts", "actual_reb", "actual_ast"])
        return frame, fields, {"points20_rebounds5": ("actual_pts", 20, "actual_reb", 5),
                               "points20_assists3": ("actual_pts", 20, "actual_ast", 3)}
    starters = frame.dropna(subset=["home", "actual_pts", "actual_ast", "game_points"])
    starters = (starters.sort_values(["minutes_context", "player_id"], ascending=[False, True], kind="stable")
                .drop_duplicates(["game_id", "home"]))
    right = starters.loc[starters.home.eq(0), ["game_id", "actual_pts", "actual_ast", *fields[:3]]]
    left = starters.loc[starters.home.eq(1)].merge(right, on="game_id", suffixes=("", "_away"), validate="1:1")
    return left, [*fields, *(f"{column}_away" for column in fields[:3])], {
        "home_points20_away_points20": ("actual_pts", 20, "actual_pts_away", 20),
        "home_assists3_game_total225": ("actual_ast", 3, "game_points", 225)}


def _forecast_scenarios(donors, query, fields, conditions, rng):
    available = [field for field in fields if np.isfinite(query[field]) and donors[field].notna().sum() >= 10]
    source = donors[available].to_numpy(float)
    centers = query[available].to_numpy(float)
    scale = np.maximum(1e-3, np.nanstd(source, axis=0))
    residual = np.clip((source - centers) / scale, -4, 4)
    distances = np.nan_to_num(residual, nan=1.0)**2
    weights = np.maximum(.025, np.exp(-.5 * distances.mean(axis=1))) if available else np.ones(len(donors))
    weights /= weights.sum()
    # Every Monte Carlo draw is an intact observed player/game outcome vector.
    # Standalone marginals come from exactly the same conditional support.
    picks = rng.choice(len(donors), size=2048, p=weights)
    result = {}
    for name, (first, a, second, b) in conditions.items():
        left, right = donors[first].ge(a).to_numpy(), donors[second].ge(b).to_numpy()
        joint = left & right
        result[name] = {"actual": int(query[first] >= a and query[second] >= b),
                        "raw_empirical_joint": float(joint.mean()),
                        "conditional_independence": float(np.dot(weights, left) * np.dot(weights, right)),
                        "conditional_exact_joint": float(np.dot(weights, joint)),
                        "conditional_256_draws": float(joint[picks[:256]].mean()),
                        "conditional_2048_draws": float(joint[picks].mean())}
    return result


def _joint_trial(frame, split, *, pair=False, max_cases=1200):
    if frame.empty:
        return {"status": "unavailable", "reason": "No verified historical game rows"}
    source, fields, conditions = _scenarios(frame, pair)
    fit = source.loc[source.game_date.lt(split)].sort_values("game_date")
    held = source.loc[source.game_date.ge(split)].sort_values(["game_date", "game_id", "player_id"])
    if len(fit) < 70 or len(held) < 30 or held.game_date.nunique() < 8:
        return {"status": "insufficient_samples", "holdout_candidates": len(held), "fit_candidates": len(fit)}
    count = len(held)
    if count > max_cases:
        held = held.iloc[np.linspace(0, count - 1, max_cases, dtype=int)]
    players = {pid: rows for pid, rows in fit.groupby("player_id", sort=False)} if not pair else {}
    rng = np.random.default_rng(61)
    result = {name: [] for name in conditions}
    for index, row in held.iterrows():
        donors = fit if pair else players.get(row.player_id, fit.iloc[:0])
        if len(donors) < (70 if pair else 15):
            continue
        trials = _forecast_scenarios(donors.tail(700 if pair else 120), row, fields, conditions, rng)
        for name, trial in trials.items():
            result[name].append({"day": row.game_date, "game_id": row.game_id, **trial})
    outcomes = {}
    for name, trials in result.items():
        rows = pd.DataFrame(trials)
        if rows.empty:
            continue
        exact = rows.conditional_exact_joint
        scores = {method: probability_metrics(rows.actual, rows[method]) for method in rows if method not in {"day", "game_id", "actual"}}
        paired = {}
        for base in ("raw_empirical_joint", "conditional_independence"):
            delta = (exact - rows.actual)**2 - (rows[base] - rows.actual)**2
            interval = paired_day_bootstrap(rows.day, delta)
            paired[base] = {"brier_delta": float(delta.mean()), "paired_day_interval": [interval["lower"], interval["upper"]]}
        outcomes[name] = {"cases": len(rows), "games": int(rows.game_id.nunique()), "dates": int(rows.day.nunique()),
                          "scores": scores, "exact_vs_baselines": paired,
                          "mean_monte_carlo_error_256": float((exact - rows.conditional_256_draws).abs().mean()),
                          "mean_monte_carlo_error_2048": float((exact - rows.conditional_2048_draws).abs().mean())}
    return {"status": "retrospective_research", "fit_rows": len(fit), "holdout_candidates": count,
            "scored_menu": outcomes, "prospective_qualifying_cases": 0,
            "scope": ("Both opponents' highest projected-minute participants and the observed game total use an intact historical game."
                      if pair else "Each draw contains a single player's intact minutes, points, rebounds and assists."),
            "conditional_on_participation": True,
            "sampling": "Teams and players use separate donors. Recorded minute variation and jointly observed outcomes are preserved. "
                        "Weights use earlier projected minutes, role changes, usage when recorded, recent scoring and pace."}


def benchmark(root, *, predictions=Path("results/predictions"), cutoff=None, start=START, split=SPLIT, end=END):
    started = perf_counter()
    if not pd.Timestamp(start) < pd.Timestamp(split) <= pd.Timestamp(end):
        raise ValueError("Use an ordered fit start, holdout start and holdout end")
    cutoff = timestamp(cutoff or utc_now())
    with threadpool_limits(limits=1):
        view = ParquetStore(root).view()
        source, groups, folds, coverage = _archive(view, cutoff, start, split, end)
        if "projected_minutes" in source:
            held = source.loc[source.game_date.ge(split)]
            minutes = {"recent_10": regression_metrics(held.actual_minutes, held.mean_minutes_10),
                       "projected": regression_metrics(held.actual_minutes, held.projected_minutes)}
        else:
            minutes = {"status": "unavailable"}
        players = _frozen_feature_trials(source, groups, Path(predictions), split)
        prospective = _prospective_trials(root, cutoff, view)
        joint = {name: _joint_trial(source, split, pair=pair) for name, pair in (("same_player", False), ("same_game", True))}
    return {"recipe": "phase61-chronological-trials-1", "evaluated_at": cutoff.isoformat(), "release_status": "research_only",
            "windows": {"fit_from": start, "holdout_from": split, "holdout_through": end},
            "coverage": coverage, "feature_groups": players, "projected_minutes": minutes, "minutes_expanding_folds": folds,
            "locked_capture_replay": prospective, "joint": joint,
            "feature_limits": {"position": "Older archive lacks pregame positions. Recent replay uses captured NBA designations and known matched results.",
                               "travel": "Roster replay uses straight-line distance between observed arenas. No actual itinerary or arrival-time estimate.",
                                  "blowout": "Absolute pregame net-rating gap is a proxy. No archived qualified blowout probability.",
                                  "tracking": "Play-by-play exposures are verified on-court counts. They do not observe player tracking chances."},
            "intervals": "Date-cluster intervals are pointwise and descriptive across multiple trials.",
            "promotion": {"status": "ineligible", "reason": "No candidate was saved and locked prospectively; retrospective evidence alone cannot authorize promotion."},
            "runtime_seconds": perf_counter() - started}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = benchmark(args.root, predictions=args.predictions)
    atomic_bytes(args.output, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(args.output)


if __name__ == "__main__":
    main()
