"""Offline chronological matchup and shot-zone ablations using cached NBA data."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase3.dataset import published_history
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import probability_metrics
from src.phase42.advanced import read_advanced
from src.phase42.models import team_history
from src.phase43.benchmark import _logit
from src.phase61.benchmark import _fit_probability
from src.phase63.defense import (
    COURT_ZONES, DEFENSE_ZONE_PRIOR, MIN_SHOTS, ROLE_PRIOR_MINUTES, STAT_FIELDS, THREE_ZONES,
    _adjusted_shot_observations, _listed_positions, _past_player_rates, _prior, _ratio, _shot_observations,
    _team_observations,
)

MARKETS = {"pts": 20, "fg3m": 2}
KEYS = ["game_id", "player_id"]
START, SPLIT, END = "2025-10-21", "2026-01-16", "2026-04-12"


def _joined_shots(shots, appearances, *, receipt_day=False):
    prepared = _adjusted_shot_observations(_shot_observations(shots, receipt_day=receipt_day))
    if prepared.empty:
        return pd.DataFrame(index=appearances.index)
    queries = appearances[["player_id", "opponent_id", "game_date"]].join(
        pd.Series(appearances.index, index=appearances.index, name="appearance"))
    queries = queries.merge(pd.DataFrame({"zone": list(COURT_ZONES)}), how="cross")
    previous = _prior(prepared, ["player_id", "zone"], ("attempts", "points"), window=25,
                      minimum=1, operation="sum", queries=queries)
    defense = _prior(prepared, ["opponent_id", "zone"], ("matched_attempts", "delta_points"), window=25,
                     minimum=1, operation="sum", queries=queries)
    queries = queries.join(previous).join(defense)
    queries[["attempts", "points"]] = queries[["attempts", "points"]].fillna(0)
    supported = queries.matched_attempts.ge(MIN_SHOTS)
    queries["supported_attempts"] = queries.attempts.where(supported, 0)
    queries["weighted_delta"] = (queries.attempts * queries.delta_points /
                                  (queries.matched_attempts + DEFENSE_ZONE_PRIOR)).where(supported, 0)
    fields = ["attempts", "points", "supported_attempts", "weighted_delta"]
    summary = queries.groupby("appearance")[fields].sum()
    threes = queries.loc[queries.zone.isin(THREE_ZONES)].groupby("appearance")[fields].sum()
    result = pd.DataFrame(index=appearances.index)
    for stem, values in (("overall", summary), ("three", threes)):
        result[f"compatibility_{stem}"] = _ratio(values.weighted_delta, values.supported_attempts).where(
            values.supported_attempts.ge(MIN_SHOTS) & values.supported_attempts.ge(.65 * values.attempts))
    total = summary.attempts.where(summary.attempts.ge(MIN_SHOTS))
    result["shot_location_pps"] = _ratio(summary.points, total)
    for zone in COURT_ZONES:
        attempts = queries.loc[queries.zone.eq(zone)].set_index("appearance").attempts
        result[f"shot_share_{zone}"] = _ratio(attempts, total)
    return result


def _joined_roles(roles, appearances):
    fields = ["minutes", *(f"adjusted_{stat}" for stat in STAT_FIELDS)]
    valid = roles.loc[roles.role.notna()].dropna(subset=["opponent_id"]).copy()
    valid["opponent_id"] = valid.opponent_id.astype("int64")
    rated = appearances.loc[appearances.role.notna()]
    result = pd.DataFrame(index=appearances.index)
    if valid.empty or rated.empty:
        return result
    rates = _prior(valid, ["opponent_id", "role"], fields, window=25, minimum=5, operation="sum", queries=rated)
    for stat in STAT_FIELDS:
        result[f"role_allowed_{stat}"] = (36 * rates[f"adjusted_{stat}"] / (
            rates.minutes.where(rates.minutes.ge(120)) + ROLE_PRIOR_MINUTES))
    return result


def _cohort_metrics(rows):
    return {"n": len(rows), "dates": rows.game_date.nunique(),
            "reference_brier": float(np.mean((rows.reference - rows.outcome) ** 2)),
            "candidate_brier": float(np.mean((rows.candidate - rows.outcome) ** 2)),
            "brier_delta": float(rows.delta.mean())}


def _walk_forward(rows, split, base, add):
    calendar = sorted(rows.loc[rows.game_date.ge(split), "game_date"].unique())
    first = rows.loc[rows.game_date.lt(split)]
    fields = [name for name in add if name in rows and first[name].notna().any()]
    if not calendar or not fields:
        return {"status": "unavailable", "features": fields, "covered_holdout_rows": 0}
    supported = rows.loc[rows[fields].notna().any(axis=1)].copy()
    scores, folds = [], []
    for window in np.array_split(calendar, 3):
        if len(window) == 0:
            continue
        fit = supported.loc[supported.game_date.lt(window[0])]
        test = supported.loc[supported.game_date.between(window[0], window[-1])]
        if len(fit) < 200 or fit.game_date.nunique() < 12 or fit.outcome.nunique() < 2 or len(test) < 100:
            continue
        evaluated = test[["game_date", "role", "outcome"]].copy()
        evaluated["reference"] = _fit_probability(fit, test, base)
        evaluated["candidate"] = _fit_probability(fit, test, (*base, *fields))
        if "selected" in test:
            evaluated["frozen"] = test.selected
        scores.append(evaluated)
        folds.append({"fit_last": fit.game_date.max().date().isoformat(), "fit_rows": len(fit),
                      "test_start": pd.Timestamp(window[0]).date().isoformat(),
                      "test_end": pd.Timestamp(window[-1]).date().isoformat(), "test_rows": len(test)})
    if not scores:
        return {"status": "insufficient_sample", "features": fields, "covered_holdout_rows": 0}
    paired = pd.concat(scores).reset_index(drop=True)
    paired["delta"] = (paired.candidate - paired.outcome) ** 2 - (paired.reference - paired.outcome) ** 2
    interval = paired_day_bootstrap(paired.game_date, paired.delta)
    score = {"status": "research_only", "features": fields, "folds": folds,
             "covered_holdout_rows": len(paired), "holdout_dates": paired.game_date.nunique(),
             "matched_baseline": probability_metrics(paired.outcome, paired.reference),
             "candidate": probability_metrics(paired.outcome, paired.candidate),
             "brier_delta": float(paired.delta.mean()), "paired_day_interval": [interval["lower"], interval["upper"]]}
    if "frozen" in paired:
        score["unaltered_v62_frozen"] = probability_metrics(paired.outcome, paired.frozen)
    bands = pd.cut(paired.reference, np.linspace(0., 1., 6), include_lowest=True,
                   labels=["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"])
    score["by_baseline_probability_range"] = {str(group): _cohort_metrics(frame) for group, frame in paired.groupby(
        bands, observed=True)}
    score["by_inferred_role"] = {str(group): _cohort_metrics(frame) for group, frame in paired.groupby(
        paired.role.fillna("unknown"), observed=True)}
    return score


def benchmark(view, at, *, prediction_dir, start=START, split=SPLIT, end=END):
    timer = monotonic()
    boxes = published_history(view, at)
    if boxes.empty:
        return {"status": "unavailable", "reason": "Verified player boxes are unavailable", "provider_requests": 0}
    dates = pd.to_datetime(boxes.game_date, errors="coerce")
    boxes = boxes.loc[dates.between(pd.Timestamp(start) - pd.Timedelta(days=380), end)]
    roles = _past_player_rates(boxes)
    appearances = roles.loc[roles.game_date.between(start, end)].dropna(subset=["opponent_id"]).copy()
    appearances["opponent_id"] = appearances.opponent_id.astype("int64")
    lagged_minutes = _prior(roles, ["player_id"], ["minutes"], window=10, minimum=5, queries=appearances)
    appearances["prior_minutes"] = lagged_minutes.minutes
    base = ["prior_minutes", *(column for column in appearances if column.startswith("prior_") and column != "prior_minutes")]
    appearances = appearances.loc[appearances.prior_minutes.notna()].copy()
    team = _team_observations(team_history(view, at), view.read("teams"))
    team_fields = [column for column in team if column.startswith(("allowed_", "adjusted_"))]
    previous = _prior(team, ["team_id"], team_fields, window=25, minimum=5,
                      queries=appearances[["opponent_id", "game_date"]].rename(columns={"opponent_id": "team_id"}))
    shots = read_advanced(view, "shots", at)
    matchups = read_advanced(view, "matchups", at)
    positions = _listed_positions(view.read("rosters"), timestamp(at))
    historical_zones = _joined_shots(shots, appearances)
    strict_zones = _joined_shots(shots, appearances, receipt_day=True)
    role_design = _joined_roles(roles, appearances)
    matrix = appearances.join(previous).join(role_design).join(historical_zones)
    groups = {
        "team_box_allowance": [column for column in previous if column.startswith("allowed_")],
        "team_schedule_adjustment": [column for column in previous if column.startswith("adjusted_")],
        "opponent_by_inferred_player_role": list(role_design),
        "player_shot_mix": [column for column in historical_zones if column.startswith(("shot_share_", "shot_location_"))],
        "shooter_adjusted_defensive_zone_compatibility": ["compatibility_overall", "compatibility_three"],
    }
    markets = {}
    with threadpool_limits(limits=2):
        for market, line in MARKETS.items():
            subset = matrix.loc[matrix[market].notna()].assign(outcome=lambda row: row[market].ge(line).astype(int))
            fit = subset.loc[subset.game_date.lt(split)]
            test = subset.loc[subset.game_date.ge(split)]
            scores = {name: _walk_forward(subset, split, base, columns) for name, columns in groups.items()}
            direct = {}
            archive = Path(prediction_dir) / f"{market}.parquet"
            if archive.is_file():
                frozen = pd.read_parquet(archive, columns=[*KEYS, "selected", "outcome"])
                comparable = subset.drop(columns="outcome").merge(frozen, on=KEYS, validate="1:1")
                comparable["forecast_logit"] = _logit(comparable.selected)
                direct = {name: _walk_forward(comparable, split, ["forecast_logit"], columns)
                          for name, columns in groups.items()}
            markets[market] = {"threshold_gte": line, "fit_rows": len(fit), "fit_dates": fit.game_date.nunique(),
                               "holdout_rows": len(test), "holdout_dates": test.game_date.nunique(),
                               "matched_regularized_history_ablation": scores,
                               "matched_v62_frozen_probability_ablation": direct}
    holdout = appearances.game_date.ge(split)
    return {"recipe": "v63-local-defense-walk-forward-v1", "as_of": timestamp(at).isoformat(),
            "chronology": {"start": start, "holdout_from": split, "end": end},
            "provider_requests": 0, "runtime_seconds": round(monotonic() - timer, 2),
            "coverage": {"validated_team_boxes": len(team), "recent_verified_player_rows": len(roles),
                         "located_shots": int(shots.zone.notna().sum()) if "zone" in shots else 0,
                         "verified_historical_matchup_rows": len(matchups),
                         "historical_position_receipts_before_test_end": int(positions.game_date.lt(end).sum())
                         if not positions.empty else 0,
                         "retrospective_zone_compatible_holdout_rows": int(historical_zones.loc[holdout].get(
                             "compatibility_overall", pd.Series(dtype=float)).notna().sum()),
                         "receipt_date_eligible_zone_compatible_holdout_rows": int(strict_zones.loc[holdout].get(
                             "compatibility_overall", pd.Series(dtype=float)).notna().sum())},
            "scope": ("Three expanding walk-forward folds keep every test date after its corresponding training dates. "
                      "The archival shot experiment "
                      "uses event date order, then separately checks provider receipt coverage. A late-imported shot archive "
                      "provides retrospective evidence only. Team strength is measured from prior opponent offense. Player "
                      "role is inferred from prior box rates. Verified future defender assignments are unavailable."),
            "markets": markets}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--as-of")
    args = parser.parse_args(argv)
    report = benchmark(ParquetStore(args.root).view(), args.as_of or utc_now(), prediction_dir=args.predictions)
    atomic_bytes(args.output, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps({key: report.get(key) for key in ("recipe", "coverage", "provider_requests", "runtime_seconds")}))


if __name__ == "__main__":
    main()
