"""Gate the joint recipe on paired historical and genuine prospective outcomes."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase1.storage import atomic_bytes, timestamp, utc_now
from src.phase3.deployment import paired_day_bootstrap
from src.phase4.config import PromotionPolicy
from src.phase4.joint import MODEL_VERSIONS, OWN_HISTORY_MIX, PHASE3_METHOD, PHASE4_METHOD

CANDIDATE = MODEL_VERSIONS[PHASE4_METHOD]
REFERENCE = MODEL_VERSIONS[PHASE3_METHOD]
LENGTHS = ("2", "3", "4")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _write(path, result):
    atomic_bytes(path, json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode())


def _fingerprint(payload):
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _scores(actual, probabilities):
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(actual, dtype=float)
    clipped = p.clip(1e-15, 1 - 1e-15)
    error = (p - y) ** 2
    bins = (p * 10).astype(int).clip(0, 9)
    calibration = [dict(bin=int(group), n=int(sum(mask)), mean_probability=float(p[mask].mean()),
                        observed_frequency=float(y[mask].mean()))
                   for group in np.unique(bins) if (mask := bins == group).any()]
    return {"n": len(y), "brier": float(error.mean()),
            "log_loss": float(np.mean(-y * np.log(clipped) - (1 - y) * np.log1p(-clipped))),
            "ece": float(sum(row["n"] * abs(row["mean_probability"] - row["observed_frequency"])
                             for row in calibration) / len(y)), "calibration": calibration}, error


class JointRegistry:
    """Immutable benchmark inputs and deployment events with one atomic active state."""

    def __init__(self, root, *, environment="production", now=utc_now, policy=None):
        if environment not in {"production", "simulation"}:
            raise ValueError("Unknown joint model environment")
        self.root = Path(root) / ("phase4" if environment == "production" else "phase4/simulation")
        self.environment, self.now = environment, now
        self.policy = policy or PromotionPolicy()

    def _state(self):
        return _read(self.root / "deployment.json")

    def active(self):
        active = self._state().get("active")
        return active if active in set(MODEL_VERSIONS.values()) else None

    def benchmark(self):
        return _read(self.root / "benchmarks" / "joint.json")

    def save_benchmark(self, result):
        path = self.root / "benchmarks"
        digest = _fingerprint(result)
        _write(path / "history" / f"{digest}.json", result)
        _write(path / "joint.json", result)
        return digest

    def _historical(self, report):
        reasons = []
        if (report.get("evaluation_scope") != "chronological_historical_player_games"
                or report.get("donor_revision_policy") != "separate_as_of_snapshot"
                or report.get("model_versions", {}).get(PHASE4_METHOD) != CANDIDATE
                or report.get("model_versions", {}).get(PHASE3_METHOD) != REFERENCE):
            return ["A point-in-time verified historical benchmark for this version is required"]
        for size in LENGTHS:
            results = report.get("by_leg_count", {}).get(size, {})
            candidate = results.get("phase4_simulated", {})
            reference = results.get(PHASE3_METHOD, {})
            interval = report.get("joint_brier_differences", {}).get(size, {}).get(PHASE3_METHOD, {})
            if (candidate.get("n", 0) < self.policy.min_historical_per_length
                    or interval.get("clusters", 0) < self.policy.min_game_days):
                reasons.append(f"Insufficient historical {size}-leg outcomes or game days")
            elif (interval.get("high") is None or interval["high"] >= 0
                    or -interval["estimate"] < self.policy.min_brier_improvement):
                reasons.append(f"Historical {size}-leg Brier improvement is insufficient")
            elif (candidate["ece"] > reference["ece"] + self.policy.max_calibration_regression
                    or candidate["log_loss"] > reference["log_loss"] + self.policy.max_calibration_regression):
                reasons.append(f"Historical {size}-leg calibration or log loss regressed")
        return reasons

    def _prospective(self, paper, benchmark):
        paired = paper.paired_evidence(CANDIDATE, REFERENCE, mode="shadow") if paper else []
        last_date = benchmark.get("end", "")
        pairs = [(timestamp(row["scheduled_tipoff_at"]).tz_convert("America/New_York").date().isoformat(), row)
                 for row in paired]
        eligible = [(day, row) for day, row in pairs if day > last_date]
        reports, reasons = {}, []
        for size in LENGTHS:
            records = [(day, row) for day, row in eligible if len(row["legs"]) == int(size)]
            days = [day for day, _ in records]
            groups = len(set(days))
            labels = [row["outcome"] for _, row in records]
            result = {"n": len(records), "game_days": groups, "player_games": len({
                (row["game_id"], row["player_id"]) for _, row in records})}
            if records:
                candidate, cand_error = _scores(labels, [row["candidate_probability"] for _, row in records])
                reference, ref_error = _scores(labels, [row["champion_probability"] for _, row in records])
                improvement = ref_error - cand_error
                result |= {"candidate": candidate, "reference": reference, "date_range": [min(days), max(days)],
                           "brier_improvement": float(improvement.mean()),
                           "interval": paired_day_bootstrap(days, improvement)}
            if (len(records) < self.policy.min_prospective_per_length or groups < self.policy.min_game_days
                    or len(set(labels)) < 2):
                reasons.append(f"Insufficient prospective {size}-leg outcomes or game days")
            elif (result["interval"]["lower"] is None or result["interval"]["lower"] <= 0
                    or result["brier_improvement"] < self.policy.min_brier_improvement):
                reasons.append(f"Prospective {size}-leg Brier improvement is insufficient")
            elif (candidate["ece"] > reference["ece"] + self.policy.max_calibration_regression
                    or candidate["log_loss"] > reference["log_loss"] + self.policy.max_calibration_regression):
                reasons.append(f"Prospective {size}-leg calibration or log loss regressed")
            reports[size] = result
        return reports, reasons

    def evidence(self, paper=None):
        benchmark = self.benchmark()
        prospective, shortfalls = self._prospective(paper, benchmark)
        reasons = self._historical(benchmark) + shortfalls
        if self.environment != "production":
            reasons.append("Simulations are ineligible for production promotion")
        return {"candidate": CANDIDATE, "reference": REFERENCE, "ready": not reasons, "reasons": reasons,
                "benchmark_id": _fingerprint(benchmark) if benchmark else None, "prospective": prospective}

    def _transition(self, active, reason, evidence=None, *, hold=False):
        state = self._state()
        previous = state.get("active")
        event = {"at": timestamp(self.now()).isoformat(), "previous": previous, "active": active, "reason": reason,
                 "evidence_id": _fingerprint(evidence) if evidence is not None else None}
        # Store the evidence first. The final atomic pointer includes its own history entry.
        if evidence is not None:
            _write(self.root / "reviews" / f"{event['evidence_id']}.json", evidence)
        _write(self.root / "deployment.json", {"active": active, "hold": hold,
                                                "history": [*state.get("history", []), event]})
        return event

    def review(self, paper, *, promote=False):
        evidence = self.evidence(paper)
        previous = _read(self.root / "validation.json")
        if previous.get("evidence") != evidence:
            _write(self.root / "validation.json", {"at": timestamp(self.now()).isoformat(), "evidence": evidence})
        allow = promote or (self.policy.auto_promote and not self._state().get("hold"))
        if evidence["ready"] and allow and self.active() != CANDIDATE:
            self._transition(CANDIDATE, "paired_historical_and_prospective_gates_passed", evidence)
        return evidence

    def rollback(self, reason, expected_version):
        current = self.active()
        if not reason.strip() or not current or current != expected_version:
            raise ValueError("A rollback needs a reason and the exact active joint version")
        prior = next((event["previous"] for event in reversed(self._state().get("history", []))
                      if event["active"] == current), None)
        return self._transition(prior, reason.strip(), hold=True)

    def status(self, paper=None):
        report = self.benchmark()
        historical = {key: report.get(key) for key in ("start", "end", "game_days", "forecasted", "coverage", "all",
                                                       "by_leg_count", "joint_brier_differences", "minutes")}
        return self._state() | {"active": self.active(), "historical": historical if report else None,
                                "versions": {REFERENCE: "reference", CANDIDATE: (
                                    "champion" if self.active() == CANDIDATE else "shadow")},
                                "methodology": {"parameters": {"own_history_mix": OWN_HISTORY_MIX},
                                                "features": ["prior_minutes", "venue", "opponent", "elapsed_appearances"],
                                                "sampling": "seeded_whole_player_game_box_rows",
                                                "validation_cutoff": report.get("cutoff"),
                                                "historical_window": [report.get("start"), report.get("end")],
                                                "calibration": "ten_reliability_bins_and_game_day_clustered_comparison",
                                                "training": "weights_updated_from_eligible_box_history_at_each_cutoff"},
                                "validation": self.evidence(paper) if paper else _read(self.root / "validation.json").get("evidence")}
