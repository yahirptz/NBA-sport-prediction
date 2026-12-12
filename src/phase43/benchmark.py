"""Read-only chronological tests for contextual forecasts and saved research selections."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase1.validation import TEAM_IDS
from src.phase3.dataset import build_dataset
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import probability_metrics, regression_metrics
from src.phase42.advanced import read_advanced
from src.phase42.model_benchmark import _chronological_minutes, _lagged_zones
from src.phase42.models import TEAM_FEATURES, team_design, team_history

THRESHOLDS = {"pts": 20, "reb": 5, "ast": 3}
PHASE = "experimental"
CENTRAL = ZoneInfo("America/Chicago")
HISTORY_FEATURES = ("games_prior", "days_rest", "back_to_back", "prior_games_7d", "workload_minutes_7d",
                    "mean_minutes_10", "prior_team_minutes_5")
OPPORTUNITY_FIELDS = ("fga", "fg3a", "fta", "oreb", "dreb", "tov", "usage_pct", "ts_pct")
ROLE_OUTCOMES = ("pts", "reb", "ast")


def _logit(values):
    values = np.clip(np.asarray(values, dtype=float), 1e-5, 1. - 1e-5)
    return np.log(values / (1. - values))


def _calibration_comparison(frame, candidate):
    outcome, reference = frame.outcome.to_numpy(), frame.probability.to_numpy()
    change = (candidate - outcome) ** 2 - (reference - outcome) ** 2
    interval = paired_day_bootstrap(frame.game_date.to_numpy(), change)
    return {
        "frozen": probability_metrics(outcome, reference),
        "experimental": probability_metrics(outcome, candidate),
        "paired_brier_change": float(change.mean()),
        "paired_day_cluster_95pct": {"lower": interval["lower"], "upper": interval["upper"]},
        "fraction_days_experimental_brier_higher": interval["win_fraction"],
    }


def _score_experiment(fit, test, columns, *, minimum_fit=100):
    available = fit.loc[:, columns].notna().any(axis=0)
    columns = [column for column in columns if available[column]]
    if (fit.game_date.nunique() < 3 or len(fit) < minimum_fit or len(test) < 30 or fit.outcome.nunique() < 2
            or not columns):
        return {"status": "insufficient_evidence", "fit_rows": len(fit), "holdout_rows": len(test),
                "fit_dates": int(fit.game_date.nunique()), "holdout_dates": int(test.game_date.nunique())}
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LogisticRegression(C=.2, max_iter=200))
    with threadpool_limits(limits=1):
        model.fit(fit[columns], fit.outcome)
        candidate = model.predict_proba(test[columns])[:, 1]
    return {"status": PHASE, "fit_rows": len(fit), "holdout_rows": len(test),
            "fit_dates": int(fit.game_date.nunique()), "holdout_dates": int(test.game_date.nunique()),
            "features": columns, **_calibration_comparison(test, candidate)}


def _sqlite(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def prospective_players(root, test_day):
    """Fit on official evaluations known before the held-out slate's first forecast."""
    path = root / "predictions.sqlite3"
    if not path.is_file():
        return {"status": "unavailable", "reason": "No official prediction ledger"}
    with closing(_sqlite(path)) as db:
        source = pd.read_sql_query("""
          SELECT g.game_date, g.game_id, s.created_at, p.player_id, p.target, p.threshold, p.comparison,
                 p.model_version, p.probability, e.outcome, b.evaluated_at, pl.availability,
                 json_extract(pl.player,'$.historical_appearances') AS prior_appearances,
                 json_extract(pl.player,'$.context_features.recent_minutes_mean_10') AS recent_minutes
          FROM games g JOIN snapshots s ON s.id=g.official_snapshot_id
          JOIN predictions p ON p.payload_id=s.payload_id
          JOIN players pl ON pl.payload_id=p.payload_id AND pl.player_id=p.player_id
          JOIN evaluation_batches b ON b.game_id=g.game_id
          JOIN evaluations e ON e.batch_id=b.id AND e.prediction_id=p.id
          WHERE g.game_date<=? AND s.stage='final' AND s.created_at<s.scheduled_tipoff_at
            AND (g.actual_tipoff_at IS NULL OR s.created_at<g.actual_tipoff_at)
            AND substr(g.game_id,1,3)='002' AND p.kind='model' AND p.comparison='>='
            AND e.status='evaluated' AND e.outcome IS NOT NULL ORDER BY b.id, p.id
        """, db, params=(test_day,))
    source["created_at"] = pd.to_datetime(source.created_at, utc=True, format="mixed")
    source["evaluated_at"] = pd.to_datetime(source.evaluated_at, utc=True, format="mixed")
    first = source.loc[source.game_date.eq(test_day), "created_at"].min()
    if pd.isna(first):
        return {"status": "unavailable", "reason": "No scored locked forecasts on the holdout date"}
    results = {}
    admission = ["game_id", "player_id", "target", "threshold", "comparison"]
    prior = (source.loc[source.game_date.lt(test_day) & source.evaluated_at.lt(first)]
             .drop_duplicates(admission, keep="last"))
    test = source.loc[source.game_date.eq(test_day)].drop_duplicates(admission, keep="last")
    for target, line in THRESHOLDS.items():
        featured = test.loc[test.target.eq(target) & test.threshold.eq(line)].copy()
        if featured.empty:
            continue
        earlier = prior.loc[prior.target.eq(target) & prior.threshold.eq(line)
                            & prior.model_version.isin(featured.model_version)].copy()
        for frame in (earlier, featured):
            frame["forecast_logit"] = _logit(frame.probability)
        slices = {
            "probability_90_or_higher": featured.probability.ge(.90),
            "prior_appearances_under_20": featured.prior_appearances.lt(20),
            "recent_minutes_under_15": featured.recent_minutes.lt(15),
            "recent_minutes_15_to_24": featured.recent_minutes.between(15, 25, inclusive="left"),
            "recent_minutes_25_or_more": featured.recent_minutes.ge(25),
        }
        results[f"{target}:{line}"] = {
            "selection": _score_experiment(earlier, featured, ["forecast_logit"]),
            "evidence_slices": {key: probability_metrics(cohort.outcome, cohort.probability)
                                for key, mask in slices.items() if not (cohort := featured.loc[mask]).empty},
        }
    return {"status": PHASE, "fit_through": prior.game_date.max(), "holdout_date": test_day,
            "labels_cutoff_at": first.isoformat(), "targets": results,
            "scope": "Genuine final pregame records, one outcome per game, player, threshold and direction. "
                     "Calibration is a retrospective replay over genuine captures and has no deployment effect."}


def _lagged_role_context(frame):
    """Match opponents with pregame box profiles formed without the target game."""
    valid = frame.games_prior.ge(12) & frame.mean_minutes_10.gt(0)
    flags = [(frame.mean_ast_10 / frame.mean_minutes_10).gt(.16),
             (frame.mean_reb_10 / frame.mean_minutes_10).gt(.25),
             (frame.mean_fga_10 / frame.mean_minutes_10).gt(.45)]
    roles = np.select([flag.fillna(False).to_numpy(bool) for flag in flags], ["creator", "rebounder", "scorer"], "other")
    rows = frame.loc[valid].assign(_role=roles[valid.to_numpy()])
    if rows.empty:
        return frame
    actual = [f"actual_{stat}" for stat in ROLE_OUTCOMES]
    values = [*actual, "actual_minutes"]
    group = ["opponent", "_role"]
    previous = rows.groupby([*group, "game_date"], observed=True, as_index=False)[values].sum()
    previous = previous.sort_values([*group, "game_date"]).reset_index(drop=True)
    recent = previous.groupby(group, observed=True)[values].rolling(15, min_periods=5).sum().reset_index(level=[0, 1], drop=True)
    names = []
    for stat in ROLE_OUTCOMES:
        name = f"opponent_role_{stat}_per36"
        previous[name] = 36 * recent[f"actual_{stat}"] / recent.actual_minutes.where(recent.actual_minutes.ge(60))
        names.append(name)
    merged = pd.merge_asof(rows.sort_values("game_date"), previous[[*group, "game_date", *names]].sort_values("game_date"),
                           by=group, on="game_date", allow_exact_matches=False)
    return frame.merge(merged[["game_id", "player_id", *names]], on=["game_id", "player_id"], how="left", validate="1:1")


def _shot_context(frame, shots):
    if shots.empty:
        return frame, []
    shots = shots.loc[shots.zone.notna() & shots.opponent_id.notna()].copy()
    shots["game_date"] = pd.to_datetime(shots.game_date)
    shots = shots.astype({"player_id": "int64", "opponent_id": "int64"})
    rows = frame.assign(opponent_id=frame.opponent.map(TEAM_IDS | {"SAS": TEAM_IDS["SAN"]})).dropna(subset=["opponent_id"])
    rows = rows.astype({"opponent_id": "int64"})
    rows, offense = _lagged_zones(rows, shots, "player_id", "player_zone_")
    rows, defense = _lagged_zones(rows, shots, "opponent_id", "opponent_zone_")
    names = [*offense, *defense]
    return frame.merge(rows[["game_id", "player_id", *names]], on=["game_id", "player_id"], how="left", validate="1:1"), names


def _historical_frame(view, cutoff, start, end):
    dataset = build_dataset(view, cutoff, include_operational=False)
    frame = dataset.frame
    if frame.empty:
        return frame, []
    frame = frame.loc[frame.game_date.between(start, end) & frame.games_prior.ge(5)].copy()
    frame = _lagged_role_context(frame)
    teams = team_history(view, cutoff)
    if not teams.empty:
        team_window = teams.loc[teams.game_date.between(pd.Timestamp(start) - pd.Timedelta(days=220), end)]
        design = team_design(team_window)
        if not design.empty:
            frame = frame.merge(design.reindex(columns=["game_id", *TEAM_FEATURES]), on="game_id", how="left", validate="m:1")
    observed_shots = read_advanced(view, "shots", cutoff)
    return _shot_context(frame, observed_shots)


def historical_context(root, prediction_root, cutoff, fit_start="2025-10-21", heldout_from="2026-01-16", end="2026-04-12"):
    """Compare fixed forecast inputs and contextual ablations on a later historical holdout."""
    view = ParquetStore(root).view()
    frame, shots = _historical_frame(view, cutoff, fit_start, end)
    if frame.empty:
        return {"status": "unavailable", "reason": "No historical pregame feature matrix"}
    fit = frame.loc[frame.game_date.lt(heldout_from)]
    test = frame.loc[frame.game_date.ge(heldout_from)]
    if len(fit) < 100 or test.empty:
        return {"status": "unavailable", "reason": "Insufficient chronological fit and holdout rows"}
    minutes_validation_from = sorted(fit.game_date.unique())[int(fit.game_date.nunique() * .8)]
    early = fit.loc[fit.game_date.lt(minutes_validation_from)]
    calibration = fit.loc[fit.game_date.ge(minutes_validation_from)]
    (_, intervals, minutes), _ = _chronological_minutes(early, (calibration, test))
    residuals = intervals.actual_minutes - intervals.projected_minutes
    low, high = residuals.quantile([.1, .9]).to_numpy()
    minutes_score = regression_metrics(minutes.actual_minutes, minutes.projected_minutes,
                                       lower=np.maximum(0, minutes.projected_minutes + low), upper=minutes.projected_minutes + high)
    (before, after), folds = _chronological_minutes(fit, (test,))
    joined = pd.concat([before, after], ignore_index=True)
    groups = {}
    for stat in THRESHOLDS:
        path = prediction_root / f"{stat}.parquet"
        if not path.is_file():
            continue
        frozen = pd.read_parquet(path, columns=["game_id", "player_id", "selected", "outcome"])
        source = joined.merge(frozen.rename(columns={"selected": "probability"}), on=["game_id", "player_id"], validate="1:1")
        source["forecast_logit"] = _logit(source.probability)
        base = ["forecast_logit"]
        trends = [*HISTORY_FEATURES, *(f"mean_{stat}_{window}" for window in (3, 5, 10, 15, 20)),
                  f"season_{stat}", f"prev_season_{stat}", f"std_{stat}_10", f"hit_{stat}_10"]
        defense = [f"opponent_{name}_allowed_10" for name in ("points", "rebounds", "assists")] + list(TEAM_FEATURES)
        opportunities = [f"mean_{field}_10" for field in OPPORTUNITY_FIELDS]
        roles = [f"opponent_role_{field}_per36" for field in ROLE_OUTCOMES]
        additions = {"frozen_probability_calibration": [], "history_trends_and_rest": trends,
                     "advanced_team_offense_defense": defense, "chronological_projected_minutes": ["projected_minutes"],
                     "opponent_player_role": roles, "event_date_shot_zones": shots,
                     "box_score_opportunity_proxies": opportunities,
                     "combined": [*trends, *defense, "projected_minutes", *roles, *shots, *opportunities]}
        fit, test = source.loc[source.game_date.lt(heldout_from)], source.loc[source.game_date.ge(heldout_from)]
        result = {"frozen_production": probability_metrics(test.outcome, test.probability)}
        for label, fields in additions.items():
            columns = [field for field in dict.fromkeys(fields) if field in fit.columns]
            if fields and (not columns or not fit[columns].notna().any().any()):
                result[label] = {"status": "unavailable", "reason": "No earlier verified fit observations"}
                continue
            result[label] = _score_experiment(fit, test, [*base, *columns]) | {
                "holdout_rows_with_any_context": int(test[columns].notna().any(axis=1).sum()) if columns else 0,
            }
        groups[stat] = result
    return {"status": PHASE, "cutoff": cutoff.isoformat(), "fit_from": fit_start, "holdout_from": heldout_from,
            "holdout_through": end, "frozen_predictions_root": prediction_root.name, "targets": groups,
            "minutes_holdout": minutes_score, "minutes_oof_folds": folds,
            "unavailable_context": ["timestamped historical injuries and projected rotations for this holdout",
                                    "tracking-only rebound chances, touches, drives and potential assists"],
            "scope": "Historical reconstruction. Frozen academic probabilities are compared on identical rows. "
                     "Outcome columns contribute only through earlier dates. Shot archive publication at game time is unverified."}


def prospective_joint(root, test_day):
    """Evaluate the saved selection procedure as a pool of dependent paper observations."""
    from src.phase42.ledger import SlateLedger

    groups, chosen = defaultdict(list), {}
    for record in SlateLedger(root).records(mode="shadow"):
        day = min(timestamp(leg["tipoff_at"]) for leg in record["legs"]).tz_convert(CENTRAL).date().isoformat()
        if day > test_day:
            continue
        identity = tuple(sorted(str(tuple(leg.get(name) for name in (
            "game_id", "market_type", "stat", "operator", "threshold", "player_id", "team_id"))) for leg in record["legs"]))
        if identity not in chosen or record["created_at"] < chosen[identity]["created_at"]:
            chosen[identity] = record | {"day": day}
    same_day = [row for row in chosen.values() if row["day"] == test_day]
    if not same_day:
        return {"status": "unavailable", "reason": "No prospectively locked shadow combinations on the holdout date"}
    cutoff = min(timestamp(row["created_at"]) for row in same_day)
    prior = [row for row in chosen.values() if row["day"] < test_day and row["joint_hit"] is not None
             and all(leg.get("observed_at") and timestamp(leg["observed_at"]) < cutoff for leg in row["legs"])]
    for row in same_day:
        groups["all"].append(row)
        groups[f"scope:{row['scope']}"].append(row)
        groups[f"length:{len(row['legs'])}"].append(row)
        groups[f"market:{row['market_group']}"].append(row)
    metrics = {}
    for label, group in groups.items():
        known = [row for row in group if row["joint_hit"] is not None]
        observed = [row["joint_hit"] for row in known]
        metrics[label] = {"selections": len(group), "joint": probability_metrics(observed, [row["probability"] for row in known]),
                          "independent_marginals": probability_metrics(observed, [float(np.prod([leg["probability"]
                                                                                                for leg in row["legs"]]))
                                                                                 for row in known])}
    return {"status": PHASE, "holdout_date": test_day, "groups": metrics,
            "prior_settled_selections_known_at_first_lock": len(prior), "prior_game_dates": len({r["day"] for r in prior}),
            "scope": "The audit includes only actually selected combinations. Shared legs, games and game dates make rows "
                     "dependent. No unselected counterfactual pool, qualified independent calibration window or verified payout returns."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions"))
    parser.add_argument("--date", default="2026-12-10", help="Prospective holdout date (Central Time)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    day = pd.Timestamp(args.date).date().isoformat()
    cutoff = timestamp(utc_now())
    with threadpool_limits(limits=1):
        result = {"historical_context": historical_context(args.root, args.predictions, cutoff),
                  "prospective_players": prospective_players(args.root, day),
                  "prospective_joint": prospective_joint(args.root, day)}
    atomic_bytes(args.output, (json.dumps(result, indent=2, default=str, allow_nan=False) + "\n").encode())
    print(args.output)


if __name__ == "__main__":
    main()
