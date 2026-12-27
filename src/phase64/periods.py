"""Point-in-time first-quarter and first-half player probability research."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from math import exp, isfinite
from numbers import Real
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase3.deployment import paired_day_bootstrap
from src.phase3.training import probability_metrics
from src.phase61.periods import verified_outcomes


VERSION = "phase64-period-specialist-v1"
VARIANT = "period_specialist_v64"
LINES = {"q1": {"pts": 5, "reb": 2, "ast": 1, "fg3m": 1, "pts_reb_ast": 8},
         "h1": {"pts": 10, "reb": 4, "ast": 2, "fg3m": 1, "pts_reb_ast": 15}}
FAMILIES = ("recency", "role", "rotation", "opportunity", "opponent", "pace", "combined")
HISTORY_DAYS = 400
MAX_HISTORY = 36
MIN_SUBJECT = 5
ZONE = "America/Chicago"
_SAMPLE_FIELDS = ("team_id", "started", "actual", "period_minutes", "first_entry_minutes", "first_shift_minutes", "opportunity_fga",
                  "opportunity_fta", "pace")


def verified_period_outcomes(view, *, at=None, game_ids=None):
    return verified_outcomes(view, at=at, game_ids=game_ids, extended=True)


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)


def _robust_number(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return float(value) if _finite(value) else None


def _receipt(value):
    return pd.to_datetime(value, utc=True, format="mixed", errors="coerce")


def _day(cutoff):
    return timestamp(cutoff).tz_convert(ZONE).date().isoformat()


def _rotations(view, cutoff):
    """Retain event/box-checked stints and their publication/retrieval clocks."""
    from src.phase44.rotations import PLAYER_ROTATIONS, ROTATION_CHECKS
    from src.phase45.opportunities import _received

    stints, checks = view.read(PLAYER_ROTATIONS), view.read(ROTATION_CHECKS)
    if stints.empty or checks.empty:
        return pd.DataFrame()
    keys = ["game_id", "revision", "box_revision"]
    observed = _received(checks, ("retrieved_at", "box_retrieved_at"), ("published_at", "completed_at"))
    receipts = (checks.assign(rotation_available_at=observed).loc[checks.state.eq("available") & observed.le(cutoff)]
                .sort_values("rotation_available_at", kind="stable").drop_duplicates(keys))
    if receipts.empty:
        return pd.DataFrame()
    stints = stints.loc[stints.out_time.gt(stints.in_time)].merge(receipts[[*keys, "rotation_available_at"]], on=keys, validate="m:1")
    stints = stints.sort_values(["player_id", "in_time"], kind="stable").assign(
        first_entry_minutes=lambda f: f.in_time.div(60), first_shift_minutes=lambda f: f.out_time.sub(f.in_time).div(60))
    if stints.empty:
        return pd.DataFrame()
    keys.extend(("player_id", "rotation_available_at"))
    parts = []
    for period, seconds in (("q1", 720), ("h1", 1440)):
        spent = np.maximum(0, stints.out_time.clip(upper=seconds) - stints.in_time).div(60)
        totals = (stints.assign(period_minutes=spent).groupby(keys, as_index=False, sort=False)
                  .agg(period_minutes=("period_minutes", "sum"), first_entry_minutes=("first_entry_minutes", "first"),
                       first_shift_minutes=("first_shift_minutes", "first"))).drop(columns="revision")
        parts.append(totals.assign(period=period))
    return pd.concat(parts, ignore_index=True)


def _before(outcomes, cutoff):
    if outcomes.empty:
        return outcomes
    day = _day(cutoff)
    begin = (pd.Timestamp(day) - pd.Timedelta(days=HISTORY_DAYS)).date().isoformat()
    return outcomes.loc[(outcomes.game_date.ge(begin) & outcomes.game_date.lt(day)) & _receipt(outcomes.available_at).le(cutoff)]


def _pace(frame):
    if "possessions_proxy" not in frame:
        return pd.DataFrame(columns=["game_id", "period", "pace"]), {}
    teams = frame.loc[frame.market.eq("team_total")].dropna(subset=["possessions_proxy"])
    shared = (teams.groupby(["game_id", "period"], as_index=False).agg(pace=("possessions_proxy", "mean"),
                clubs=("subject_id", "nunique")).loc[lambda f: f.clubs.eq(2)]).drop(columns="clubs")
    support = (teams.sort_values(["game_date", "game_id"], kind="stable").groupby(["period", "subject_id"], sort=False).tail(20)
               .groupby(["period", "subject_id"]).possessions_proxy.agg(["mean", "size"]))
    lookup = {f"{period}:{int(team)}": {"value": float(row["mean"]), "games": int(row["size"])}
              for (period, team), row in support.iterrows() if row["size"] >= 8}
    return shared, lookup


def _opponents(frame, line, pooled):
    values = frame.dropna(subset=["opponent_id"]).copy()
    values["hit"] = values.actual.ge(line).astype(float)
    history = values.groupby("subject_id").hit.transform("sum")
    count = values.groupby("subject_id").hit.transform("size")
    values["residual"] = values.hit - (history - values.hit + 10 * pooled) / (count - 1 + 10)
    output = {}
    for opponent, rows in values.groupby("opponent_id", sort=False):
        ids = rows.game_id.drop_duplicates().tail(24)
        recent = rows.loc[rows.game_id.isin(ids)]
        if len(ids) < 8:
            continue
        output[str(int(opponent))] = {"games": len(ids), "rows": len(recent),
                                      "delta": float(np.clip(recent.residual.sum() / (len(recent) + 240), -.075, .075))}
    return output


def _assemble(outcomes, rotations, cutoff, ready):
    frame = _before(outcomes, cutoff)
    if frame.empty:
        return {}
    frame = frame.loc[frame.period.isin(LINES)].sort_values(["game_date", "game_id"], kind="stable")
    shared_pace, pace = _pace(frame)
    players = frame.loc[frame.market.isin(LINES["q1"]) & frame.team_id.notna()].copy()
    players = players.merge(shared_pace, on=["game_id", "period"], how="left", validate="m:1")
    if not rotations.empty:
        keys = ["game_id", "period", "box_revision", "player_id"]
        eligible = (rotations.loc[_receipt(rotations.rotation_available_at).le(cutoff)].sort_values("rotation_available_at", kind="stable")
                    .drop_duplicates(keys, keep="last").rename(columns={"player_id": "subject_id"}))
        players = players.merge(eligible.drop(columns="rotation_available_at"), on=["game_id", "period", "box_revision", "subject_id"],
                                how="left", validate="m:1")
    bank = {"recipe": VERSION, "source_cutoff": cutoff.isoformat(), "known_through": str(players.game_date.max()),
            "models": {}, "pace": pace, "fit_games": int(players.game_id.nunique()), "fit_dates": int(players.game_date.nunique())}
    for (period, market), cohort in players.groupby(["period", "market"], sort=True):
        if len(cohort) < 200 or cohort.game_date.nunique() < 12:
            continue
        line = LINES[period][market]
        pool = float(cohort.actual.ge(line).mean())
        subjects = {}
        for player, rows in cohort.groupby("subject_id", sort=False):
            n = len(rows)
            if n < MIN_SUBJECT:
                continue
            # V6.2's comparator uses all prior period appearances with a 12-appearance population prior.
            baseline = (int(rows.actual.ge(line).sum()) + 12 * pool) / (n + 12)
            compact = rows.tail(MAX_HISTORY).reindex(columns=_SAMPLE_FIELDS)
            subjects[str(int(player))] = {"reference": baseline, "history": n,
                                          "rows": [[_robust_number(value) for value in row]
                                                   for row in compact.itertuples(index=False, name=None)]}
        bank["models"][f"{period}:{market}"] = {"line": line, "pool": pool, "subjects": subjects,
                                                "opponents": _opponents(cohort, line, pool)}
    bank["version"] = sha256(json.dumps(bank, sort_keys=True, allow_nan=False).encode()).hexdigest()
    bank["ready_at"] = timestamp(ready()).isoformat()
    return bank


def build_bank(view, cutoff, *, now=utc_now, period_outcomes=None):
    """Stage bounded verified profiles before the final-pregame path."""
    cutoff = timestamp(cutoff)
    if period_outcomes is None or (not period_outcomes.empty and "team_id" not in period_outcomes):
        period_outcomes, _ = verified_period_outcomes(view, at=cutoff)
    return _assemble(period_outcomes, _rotations(view, cutoff), cutoff, now)


def _estimate_role(frozen, sample):
    context = frozen.get("context_features") or {}
    lineup = context.get("lineup_status")
    expected = context.get("expected_starter")
    if lineup in {"confirmed", "projected"} and isinstance(expected, bool) and "stale_lineup" not in (frozen.get("data_warnings") or ()):
        confidence = .95 if lineup == "confirmed" else .78
        return confidence if expected else 1 - confidence, lineup
    same_team = [item[1] for item in sample if item[0] == frozen["team_id"] and isinstance(item[1], bool)]
    starts = same_team if len(same_team) >= 5 else [item[1] for item in sample if isinstance(item[1], bool)]
    if len(starts) < 5:
        return .5, "unavailable"
    return (sum(starts[-8:]) + 2) / (len(starts[-8:]) + 4), "historical_role"


def _recent_target(values, weights, column, fallback=None):
    candidates = [(row[column], weights[i]) for i, row in enumerate(values) if _finite(row[column])]
    return (sum(value * weight for value, weight in candidates) / sum(weight for _, weight in candidates)
            if len(candidates) >= 5 else fallback)


def _expected_pace(bank, period, team, opponent):
    entries = [bank["pace"].get(f"{period}:{club}") for club in (team, opponent)]
    if all(entries):
        return sum(item["value"] for item in entries) / 2
    return None


def _condition(bank, period, market, player):
    fitted = bank["models"].get(f"{period}:{market}")
    subject = (fitted or {}).get("subjects", {}).get(str(player["player_id"]))
    if not subject:
        return None
    roster = subject["rows"]
    team, opponent = player["team_id"], player["opponent_id"]
    starts, role = _estimate_role(player, roster)
    count = len(roster)
    recency = [exp((i - count + 1) / 16) for i in range(count)]
    role_weights = [(.45 + (starts if row[1] else 1 - starts)) if isinstance(row[1], bool) else 1. for row in roster]
    recent_roles = [left * right for left, right in zip(recency, role_weights, strict=True)]
    minutes = _recent_target(roster, recent_roles, 3)
    first_entry = _recent_target(roster, recent_roles, 4)
    first_shift = _recent_target(roster, recent_roles, 5)
    targets = ((3, minutes, 12), (4, first_entry, 24), (5, first_shift, 24))
    rotation = [exp(-sum(abs(row[index] - value) / bandwidth for index, value, bandwidth in targets
                         if value is not None and row[index] is not None)) for row in roster]
    # Pregame usage is estimated from preceding same-period attempts and never from the target game.
    fga = _recent_target(roster, recent_roles, 6)
    fta = _recent_target(roster, recent_roles, 7)
    opportunity = [1. if fga is None or row[6] is None else exp(-(abs(row[6] - fga) +
                    (.44 * abs(row[7] - fta) if row[7] is not None and fta is not None else 0)) / 9) for row in roster]
    expected_pace = _expected_pace(bank, period, team, opponent)
    pace = [1. if expected_pace is None or row[8] is None else exp(-abs(row[8] - expected_pace) / 12) for row in roster]
    allowed = fitted["opponents"].get(str(opponent), {})

    def probability(weights, delta=0.):
        n = sum(weights)
        hits = sum(weight for row, weight in zip(roster, weights, strict=True) if row[2] >= fitted["line"])
        value = (hits + 4 * subject["reference"]) / (n + 4)
        return float(np.clip(value + delta, .001, .999))

    weights = [a * b * c * d for a, b, c, d in zip(recent_roles, rotation, opportunity, pace, strict=True)]
    delta = allowed.get("delta", 0)
    reference = subject["reference"]
    uniform = [1.] * count
    models = {"recency": probability(recency), "role": probability(role_weights), "rotation": probability(rotation),
              "opportunity": probability(opportunity), "opponent": probability(uniform, delta),
              "pace": probability(pace), "combined": probability(weights, .6 * delta), "window": probability(uniform)}
    return {"line": fitted["line"], "probabilities": models, "reference": reference, "history": subject["history"],
            "evidence": {"lineup_evidence": role, "starter_role_weight": starts, "historical_first_entry_minutes": first_entry,
                         "historical_first_shift_minutes": first_shift, "estimated_period_minutes": minutes,
                         "estimated_period_fga": fga, "estimated_period_fta": fta, "estimated_period_possessions": expected_pace,
                         "opponent_period_support": allowed or None, "availability": player.get("availability")}}


def forecast_rows(bank, game, roster, *, cutoff, subjects=None):
    """Apply exact period conditions to frozen pregame players. Stage or grade separately."""
    cutoff = timestamp(cutoff)
    day = str(game.get("game_date", ""))[:10]
    clocks = [timestamp(game[key]) for key in ("tipoff_at", "actual_tipoff_at") if game.get(key)]
    if (not clocks or cutoff >= min(clocks) or bank.get("recipe") != VERSION or not bank.get("ready_at")
            or timestamp(bank["ready_at"]) > cutoff or timestamp(bank["source_cutoff"]) > cutoff or bank["known_through"] >= day):
        return []
    output = []
    for player in roster:
        pid = player["player_id"]
        fields = (player.get("team_id"), player.get("opponent_id"))
        if ((subjects is not None and pid not in subjects) or None in fields or player.get("availability") in {"confirmed_unavailable", "out"}
                or player.get("eligibility") == "excluded"):
            continue
        for period, lines in LINES.items():
            for market in lines:
                result = _condition(bank, period, market, player)
                if not result:
                    continue
                probability = result["probabilities"]["combined"]
                output.append({"key": f"{period}:{market}:{pid}", "period": period, "market": market, "subject_id": pid,
                               "team_id": player["team_id"], "threshold": result["line"], "operator": ">=", "production_cutoff": cutoff.isoformat(),
                               "reference": {"probability": result["reference"], "kind": "prior_period_empirical", "version": "phase61-period-empirical-v1",
                                             "label": "Personalized same-period empirical comparator", "classification_cutoff": .5},
                               "variants": {VARIANT: {"probability": probability, "version": bank["version"], "recipe": VERSION,
                                                      "bank_cutoff": bank["source_cutoff"], "bank_ready_at": bank["ready_at"],
                                                      "evidence": result["evidence"], "subject_history": result["history"]}},
                               "information": result["evidence"], "subject_history": result["history"]})
    return output


def _score(reference, candidate, actual, day):
    reference, candidate, actual, day = map(np.asarray, (reference, candidate, actual, day))
    diff = np.square(candidate - actual) - np.square(reference - actual)
    return {"rows": len(actual), "dates": len(set(day)), "reference": probability_metrics(actual, reference),
            "challenger": probability_metrics(actual, candidate), "paired_brier_change": float(diff.mean()),
            "paired_day_95_interval": paired_day_bootstrap(day, diff, samples=999)}


def _slices(group):
    output = {}
    for (period, market), records in sorted(group.items()):
        frame = pd.DataFrame(records)
        actual, day = frame.actual, frame.day
        slot = {"rows": len(frame), "game_days": frame.day.nunique(), "games": frame.game_id.nunique(),
                "threshold_gte": LINES[period][market], "reference": probability_metrics(actual, frame.reference),
                "combined_vs_reference": _score(frame.reference, frame.combined, actual, day),
                "window_vs_reference": _score(frame.reference, frame.window, actual, day),
                "ablations_against_equal_window": {key: _score(frame.window, frame[key], actual, day) for key in FAMILIES}}
        with_previous = frame.dropna(subset=["simulation"])
        if not with_previous.empty:
            slot["combined_vs_v63_simulation"] = _score(with_previous.simulation, with_previous.combined, with_previous.actual,
                                                       with_previous.day)
        slot["by_pregame_role_evidence"] = {str(role): _score(rows.reference, rows.combined, rows.actual, rows.day)
                                             for role, rows in frame.groupby("role") if len(rows) >= 10}
        slot["input_coverage"] = {name: int(frame[field].sum()) for name, field in (
            ("verified_prior_rotation", "rotation_supported"), ("verified_prior_pbp_opportunity", "opportunity_supported"),
            ("estimated_period_pace", "pace_supported"), ("opponent_defense", "opponent_supported"),
            ("confirmed_or_projected_lineup", "lineup_supported"))}
        output.setdefault(period, {})[market] = slot
    return output


def benchmark(root, *, at=None, since="2026-12-01", max_dates=14, samples=384):
    """Replay the official cutoffs with only receipts already available that day."""
    from src.phase2.ledger import Ledger
    from src.phase63.minutes import _bank as select_minutes, _source as minutes_source, minutes_context
    from src.phase63.opportunity import _assemble_bank, _history, simulate_game
    from src.phase63.opportunity_benchmark import _production
    from src.phase63.pregame import simulation_roster

    at = timestamp(at or utc_now())
    start = perf_counter()
    root = Path(root)
    ledger, view = Ledger(root), ParquetStore(root).view()
    combined, coverage = verified_period_outcomes(view, at=at)
    result = {"recipe": VERSION, "as_of": at.isoformat(), "external_requests": 0, "coverage": coverage,
              "games": 0, "dates": 0, "fit_by_date": [], "periods": {}, "v63_draws": samples,
              "method": "Chronological official-cutoff replay using no same-date outcomes and only received source revisions",
              "limitations": ["Evaluation is conditional on verified participation, with exact historical thresholds shared between arms.",
                  "Lineup statuses are taken from official pregame snapshots. Prior box starters and substitution receipts only inform historical role.",
                  "Potential assists, touch and rebound tracking are unavailable. Opportunity fields use verified event counts when available.",
                  "V6.3 had no live frozen 3PM or PRA period arms. Its simulator is replayed at the same new lines where supported.",
                  "Intervals are exploratory date-block comparisons. No prospective promotion is implied."]}
    if combined.empty:
        return result
    official = _production(ledger, at, since)
    games = combined.loc[combined.period.isin(LINES) & combined.market.isin(LINES["q1"]) & combined.game_id.isin(official)].copy()
    if games.empty:
        return result
    rotation = _rotations(view, at)
    v63_source = _history(view, at)
    v63_minutes = minutes_source(view, at)
    output = defaultdict(list)
    for day in sorted(games.game_date.unique())[-max_dates:]:
        date_rows = games.loc[games.game_date.eq(day)]
        earliest = min(timestamp(row["cutoff_at"]) for game_id in date_rows.game_id.unique() for row in official[game_id])
        bank = _assemble(combined, rotation, earliest, lambda: earliest)
        if not bank or not bank["models"]:
            continue
        simulation_bank = _assemble_bank(v63_source, combined, earliest, ready_at=lambda: earliest)
        minute_bank = select_minutes(v63_minutes, earliest)
        eligible_games = 0
        for game_id, targets in date_rows.groupby("game_id", sort=False):
            frozen = official[game_id][0]
            row = targets.iloc[0]
            schedule = {"game_id": game_id, "game_date": day, "tipoff_at": frozen["scheduled_tipoff_at"],
                        "actual_tipoff_at": frozen["actual_tipoff_at"], "home_team_id": int(row.home_team_id), "away_team_id": int(row.away_team_id)}
            current = timestamp(frozen["cutoff_at"])
            roster = ledger.snapshot_players(game_id, snapshot_id=frozen["snapshot_id"])
            minutes = minutes_context(minute_bank, schedule, roster, cutoff=current)
            inputs, adjustments = simulation_roster(roster, minutes)
            v63 = simulate_game(inputs, schedule, simulation_bank, samples=samples, minute_overrides=adjustments, summarize=False)
            by_player = {item["player_id"]: item for item in roster if item["eligibility"] == "eligible"}
            seen = False
            for observed in targets.itertuples(index=False):
                player = by_player.get(observed.subject_id)
                if not player or player["team_id"] != observed.team_id or player.get("availability") in {"confirmed_unavailable", "out"}:
                    continue
                prediction = _condition(bank, observed.period, observed.market, player)
                if prediction is None:
                    continue
                seen = True
                previous = v63.probability(observed.period, observed.market, observed.subject_id, ">=", prediction["line"]) if v63 else None
                evidence = prediction["evidence"]
                output[observed.period, observed.market].append({"game_id": game_id, "day": day,
                    "actual": int(observed.actual >= prediction["line"]), "reference": prediction["reference"],
                    "simulation": previous, "role": evidence["lineup_evidence"],
                    "rotation_supported": evidence["estimated_period_minutes"] is not None,
                    "opportunity_supported": evidence["estimated_period_fga"] is not None,
                    "pace_supported": evidence["estimated_period_possessions"] is not None,
                    "opponent_supported": evidence["opponent_period_support"] is not None,
                    "lineup_supported": evidence["lineup_evidence"] in {"projected", "confirmed"}, **prediction["probabilities"]})
            eligible_games += seen
        result["fit_by_date"].append({"date": day, "games": eligible_games, "cutoff_at": earliest.isoformat(),
                                      "fit_games": bank["fit_games"], "fit_dates": bank["fit_dates"]})
    result["periods"] = _slices(output)
    result["games"] = sum(row["games"] for row in result["fit_by_date"])
    result["dates"] = sum(row["games"] > 0 for row in result["fit_by_date"])
    result["runtime_seconds"] = round(perf_counter() - start, 3)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--as-of")
    parser.add_argument("--since", default="2026-12-01")
    parser.add_argument("--dates", type=int, default=14)
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = benchmark(args.root, at=args.as_of, since=args.since, max_dates=args.dates, samples=args.samples)
    atomic_bytes(args.output, (json.dumps(report, indent=2, allow_nan=False, default=str) + "\n").encode())


if __name__ == "__main__":
    main()
