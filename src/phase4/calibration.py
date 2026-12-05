"""Chronological research calibration for the published Phase 4 combination menu."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from src.phase1.storage import ParquetStore, atomic_bytes, timestamp, utc_now
from src.phase2.targets import OPERATORS
from src.phase3.distribution import OutcomeDistribution, _prepare, _probability_metrics, history_from_view
from src.phase4.benchmark import SELECTION_MENU, SELECTION_QUALITY, forecast_game, replay_labels, selection_candidates
from src.phase4.joint import DEFAULT_SIMULATIONS, MODEL_VERSIONS, PHASE4_METHOD, JointAnalysis, PropLeg


VERSION = "phase41-selected-joint-calibration-research-v1"
WINDOWS = (("2023-10-24", "2024-04-14"), ("2024-10-22", "2025-04-13"), ("2025-10-21", "2026-04-12"))
RAW = "Phase 4 raw joint"
CANDIDATES = ("Bounded logistic", "Support-aware logistic", "Support-aware joint and marginal logistic")
ARCHIVE_SEED = 42
TAIL_START = .90
REPORT_PATH = Path("phase4/benchmarks/calibration.json")


def _window_time(day):
    return timestamp(f"{day}T10:00:00Z")


def _replay(view, start, end, knowledge_cutoff, queries):
    history = history_from_view(view, knowledge_cutoff)
    donors = history_from_view(view, _window_time(start))
    model = OutcomeDistribution.fit(donors, cutoff=knowledge_cutoff)
    labels, available = replay_labels(_prepare(history), pd.Timestamp(start), pd.Timestamp(end), model.cutoff, queries)
    records = []
    forecasts = 0
    for actual in labels.to_dict("records"):
        try:
            forecast = forecast_game(model, actual)
        except ValueError as error:
            if not str(error).startswith("Insufficient verified history"):
                raise
            continue
        forecasts += 1
        analysis = JointAnalysis(forecast, game_id=actual["game_id"], seed=ARCHIVE_SEED)
        selections = selection_candidates(analysis)
        if not selections:
            continue
        minutes_sd = analysis.forecast.summary("minutes")["standard_deviation"]
        for entry in selections:
            legs = tuple(PropLeg.parse(leg) for leg in entry["legs"])
            leg_hits = tuple(int(OPERATORS[leg.operator](actual[leg.stat], leg.line)) for leg in legs)
            probabilities = tuple(leg["probability"] for leg in entry["leg_details"])
            records.append({"day": actual["day"], "game_id": actual["game_id"], "player_id": actual["player_id"],
                            "legs": legs, "leg_count": len(legs), "leg_hits": leg_hits, "marginals": probabilities,
                            "actual": int(all(leg_hits)), "raw": entry["probability"],
                            "phase3": entry["phase3_joint"], "independence": entry["independence"],
                            "effective_n": entry["effective_n"], "own_games": entry["own_games"],
                            "minutes_sd": minutes_sd})
    sample = {"start": start, "end": end, "label_cutoff": knowledge_cutoff.isoformat(), "available": available,
              "sampled_player_games": len(labels), "forecasted_player_games": forecasts,
              "selected_rows": len(records)}
    return pd.DataFrame.from_records(records), sample


def _check_partitions(*partitions):
    for part in partitions:
        if part.empty or part.actual.nunique() != 2 or part.day.nunique() < 2:
            raise ValueError("Each chronology partition must contain multiple game days and both outcome classes")
    for earlier, later in zip(partitions, partitions[1:]):
        if earlier.day.max() >= later.day.min():
            raise ValueError("Calibration fitting, method choice and holdout must have disjoint ordered game dates")


def _features(p, support=None, minutes_sd=None, leg_count=None):
    p = np.asarray(p, dtype=float)
    if support is None:
        return logit(p.clip(1e-4, 1 - 1e-4)).reshape(-1, 1)
    support = np.asarray(support, dtype=float)
    smooth = (p * support + .5) / (support + 1)
    inputs = [logit(smooth), np.log(support / 30), np.asarray(minutes_sd) / 10]
    if leg_count is not None:
        inputs.extend((np.asarray(leg_count) == 3, np.asarray(leg_count) == 4))
    return np.column_stack(inputs)


def _joint_inputs(frame, support_aware):
    return (_features(frame.raw, frame.effective_n, frame.minutes_sd, frame.leg_count)
            if support_aware else _features(frame.raw))


def _marginal_rows(frame):
    for row in frame.itertuples(index=False):
        for leg, p, observed in zip(row.legs, row.marginals, row.leg_hits, strict=True):
            yield {"game_id": row.game_id, "player_id": row.player_id, "leg": leg, "raw": p,
                   "actual": observed, "effective_n": row.effective_n, "minutes_sd": row.minutes_sd}


def _marginal_inputs(frame):
    return _features(frame.raw, frame.effective_n, frame.minutes_sd)


def _bounds(marginals):
    return max(0.0, sum(marginals) - (len(marginals) - 1)), min(marginals)


@dataclass(frozen=True)
class _Logistic:
    intercept: float
    coefficients: tuple

    @classmethod
    def fit(cls, inputs, actual):
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=ARCHIVE_SEED).fit(inputs, actual)
        return cls(float(model.intercept_[0]), tuple(map(float, model.coef_[0])))

    def predict(self, inputs):
        return expit(inputs @ self.coefficients + self.intercept)

    def as_dict(self):
        return {"intercept": self.intercept, "coefficients": list(self.coefficients), "regularization_c": 1.0}


@dataclass(frozen=True)
class ResearchCalibrator:
    """Fit one candidate on frozen earlier pregame inputs and observed event labels."""
    method: str
    joint: _Logistic
    marginal: _Logistic | None = None

    @classmethod
    def fit(cls, method, fitting):
        if method not in CANDIDATES:
            raise ValueError("Unknown research calibration method")
        joint = _Logistic.fit(_joint_inputs(fitting, method != CANDIDATES[0]), fitting.actual)
        if method != CANDIDATES[-1]:
            return cls(method, joint)
        margins = pd.DataFrame.from_records(_marginal_rows(fitting)).drop_duplicates(["game_id", "player_id", "leg"])
        return cls(method, joint, _Logistic.fit(_marginal_inputs(margins), margins.actual))

    def probabilities(self, frame):
        raw = self.joint.predict(_joint_inputs(frame, self.method != CANDIDATES[0]))
        margins = frame.marginals.tolist()
        if self.marginal is not None:
            expanded = pd.DataFrame.from_records(_marginal_rows(frame))
            predicted = self.marginal.predict(_marginal_inputs(expanded))
            edges = np.cumsum(frame.leg_count.to_numpy())[:-1]
            margins = np.split(predicted, edges)
        limits = np.asarray([_bounds(values) for values in margins])
        return np.clip(raw, limits[:, 0], limits[:, 1]), float(np.mean((raw < limits[:, 0]) | (raw > limits[:, 1])))

    def artifact(self):
        return {"method": self.method, "joint": self.joint.as_dict(),
                "marginal": self.marginal.as_dict() if self.marginal is not None else None,
                "version": VERSION, "base_version": MODEL_VERSIONS[PHASE4_METHOD], "status": "experimental research"}


def _interval(days, values):
    daily = pd.DataFrame({"day": days, "value": values}).groupby("day", sort=True).value.agg(["sum", "count"])
    if len(daily) < 5:
        return {"lower": None, "upper": None, "clusters": len(daily)}
    rng = np.random.default_rng(2026)
    draws = daily.to_numpy()[rng.integers(len(daily), size=(999, len(daily)))].sum(axis=1)
    low, high = np.quantile(draws[:, 0] / draws[:, 1], [.025, .975])
    return {"lower": float(low), "upper": float(high), "clusters": len(daily)}


def _score(frame, predictions, *, paired=False):
    if frame.empty:
        return {"n": 0}
    values = _probability_metrics(list(zip(frame.actual, predictions)))
    values["mean_probability"] = float(np.mean(predictions))
    values["calibration_gap"] = values["mean_probability"] - values["observed_rate"]
    values["game_days"] = int(frame.day.nunique())
    if paired:
        actual = frame.actual.to_numpy()
        raw = frame.raw.to_numpy()
        differences = np.square(predictions - actual) - np.square(raw - actual)
        values["brier_difference_from_raw"] = {"estimate": float(np.mean(differences)),
                                               **_interval(frame.day.to_numpy(), differences)}
        values["gap_interval"] = _interval(frame.day.to_numpy(), predictions - actual)
    return values


def _evaluate(frame, calibrator):
    result, bounded_share = calibrator.probabilities(frame)
    tail = frame.raw.to_numpy() >= TAIL_START
    return {"method": calibrator.method, "bounded_share": bounded_share, "overall": _score(frame, result, paired=True),
            "original_high_probability_cohort": _score(frame.loc[tail], result[tail], paired=True),
            "own_high_probability_cohort": _score(frame.loc[result >= TAIL_START], result[result >= TAIL_START]),
            "by_leg_count": {str(n): _score(frame.loc[frame.leg_count.eq(n)], result[frame.leg_count.eq(n)], paired=True)
                             for n in (2, 3, 4)}}


def _diagnostics(frame):
    support_band = pd.cut(frame.effective_n, [0, 25, 50, np.inf], labels=["≤25", "25–50", ">50"])
    minutes_band = pd.cut(frame.minutes_sd, [-1, 6, 10, np.inf], labels=["≤6 min", "6–10 min", ">10 min"])
    bands = {"effective_donor_support": support_band, "historical_minutes_variability": minutes_band,
             "leg_count": frame.leg_count}
    groups = {name: {str(band): _score(part, part.raw) for band, part in frame.groupby(values, observed=True)}
              for name, values in bands.items()}
    tail = frame.loc[frame.raw.ge(TAIL_START)]
    return groups | {"high_tail_player_games": len(tail[["game_id", "player_id"]].drop_duplicates()),
                     "high_tail_game_clusters": int(tail.game_id.nunique()),
                     "high_tail_median_effective_n": float(tail.effective_n.median()) if len(tail) else None,
                     "high_tail_median_minutes_sd": float(tail.minutes_sd.median()) if len(tail) else None,
                     "high_tail_bounds_already_above_observed_rate": float(np.mean(
                         [_bounds(margins)[0] > tail.actual.mean() for margins in tail.marginals])) if len(tail) else None}


def _original_verification(view, root, cutoff):
    report_path = Path(root) / "phase4/benchmarks/joint.json"
    original = json.loads(report_path.read_text()) if report_path.is_file() else {}
    original_available = (original.get("start"), original.get("end"), original.get("seed"), original.get("simulations"),
                          original.get("sampled")) == (*WINDOWS[-1], ARCHIVE_SEED, DEFAULT_SIMULATIONS, 1600)
    reference = (next((row for row in original["selected"]["all"]["phase4_simulated"]["calibration"] if row["bin"] == 9),
                      None) if original_available else None)
    knowledge = timestamp(original["cutoff"]) if original_available else cutoff
    rows, sample = _replay(view, *WINDOWS[-1], knowledge, 1600)
    tail = rows.loc[rows.raw.ge(TAIL_START)]
    score = _score(tail, tail.raw, paired=True)
    exact = reference is not None and score["n"] == reference["n"] and np.allclose(
        [score["mean_probability"], score["observed_rate"]], [reference["mean_probability"], reference["observed_frequency"]],
        rtol=0, atol=1e-12)
    return {"sample": sample, "saved_benchmark_bin": reference, "reproduced_high_tail": score, "matches_saved": bool(exact)}


def run_research(root, *, fit_queries=3200, choice_queries=3200, holdout_queries=4800, cutoff=None):
    """Fit, choose, and test on three ordered season cohorts with local verified game data."""
    if any(type(n) is not int or n < 20 for n in (fit_queries, choice_queries, holdout_queries)):
        raise ValueError("Each chronology partition requires at least 20 player-game queries")
    cutoff = timestamp(utc_now() if cutoff is None else cutoff)
    if cutoff < _window_time("2026-04-14"):
        raise ValueError("The holdout season must be completed before evaluation")
    start = perf_counter()
    view = ParquetStore(root).view()
    fitting, fit_sample = _replay(view, *WINDOWS[0], _window_time(WINDOWS[1][0]), fit_queries)
    choosing, choice_sample = _replay(view, *WINDOWS[1], _window_time(WINDOWS[2][0]), choice_queries)
    holdout, holdout_sample = _replay(view, *WINDOWS[2], cutoff, holdout_queries)
    _check_partitions(fitting, choosing, holdout)
    methods = [ResearchCalibrator.fit(name, fitting) for name in CANDIDATES]
    choice_results = [_evaluate(choosing, method) for method in methods]
    index = min(range(len(methods)), key=lambda i: (choice_results[i]["overall"]["brier"],
                                                    choice_results[i]["overall"]["log_loss"]))
    candidate = methods[index]
    tail = holdout.loc[holdout.raw.ge(TAIL_START)]
    comparisons = [_evaluate(holdout, method) for method in methods]
    return {"version": VERSION, "state": "historical experimental research", "generated_at": cutoff.isoformat(),
            "validation_status": "shadow", "promoted": False, "base_model": MODEL_VERSIONS[PHASE4_METHOD],
            "scope": "published fixed-menu selected combinations, conditional on participation",
            "selection_menu": [PropLeg.parse(leg).to_dict() for leg in SELECTION_MENU], "draws": DEFAULT_SIMULATIONS,
            "seed": ARCHIVE_SEED, "selection_quality": dict(SELECTION_QUALITY), "top_bin_start": TAIL_START,
            "original_verification": _original_verification(view, root, cutoff),
            "fitting": fit_sample, "method_choice": choice_sample | {"raw": _score(choosing, choosing.raw),
                                                                     "candidates": choice_results},
            "holdout": holdout_sample | {"raw": _score(holdout, holdout.raw, paired=True), "raw_high_tail": _score(tail, tail.raw, paired=True),
                                        "phase3": _score(holdout, holdout.phase3),
                                        "independence": _score(holdout, holdout.independence),
                                        "chosen": comparisons[index], "candidates": comparisons,
                                        "diagnostics": _diagnostics(holdout)},
            "chosen_artifact": candidate.artifact(), "elapsed_seconds": perf_counter() - start,
            "limitations": ["Generated fixed-menu selections differ from the live adaptive threshold menu.",
                            "Labels are conditional on appearing and no market prices or settlement rules are used.",
                            "Historical advanced role, injuries, lineups and approved minutes forecasts are unavailable for this replay.",
                            "Whole-day resampling preserves within-day dependencies; repeating players may still correlate across days.",
                            "Chronological method choice uses no holdout labels. The earlier Phase 4 audit used the holdout season.",
                            "Calibrated research estimates do not modify simulation draws, fair prices, picks, or model deployment."]}


def read_calibration_report(root):
    """Read the optional historical research report without running calibration."""
    try:
        report = json.loads((Path(root) / REPORT_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return report if isinstance(report, dict) and report.get("version") == VERSION else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/phase1"))
    parser.add_argument("--fit-queries", type=int, default=3200)
    parser.add_argument("--choice-queries", type=int, default=3200)
    parser.add_argument("--holdout-queries", type=int, default=4800)
    parser.add_argument("--output", type=Path, help="Store the research report only, with no deployment effect")
    options = parser.parse_args(argv)
    try:
        result = run_research(options.root, fit_queries=options.fit_queries, choice_queries=options.choice_queries,
                              holdout_queries=options.holdout_queries)
        destination = options.output or options.root / REPORT_PATH
        atomic_bytes(destination, json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2).encode())
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps({"report": str(destination), "original_matches": result["original_verification"]["matches_saved"],
                      "holdout": result["holdout"]["chosen"], "state": result["state"],
                      "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
