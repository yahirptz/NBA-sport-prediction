"""Rank genuine saved individual forecasts and separately labeled local research estimates."""
from bisect import bisect_right
from collections import defaultdict
from contextlib import suppress
from csv import DictReader
from dataclasses import asdict, dataclass
from datetime import timedelta
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from math import ceil, floor, isfinite, sqrt
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase1.storage import timestamp
from src.phase2.ledger import Ledger
from src.phase2.prediction import FEATURE_SCHEMA
from src.phase2.targets import OPERATORS
from src.phase3.deployment import ModelStore
from src.phase3.distribution import JointForecast
from src.phase4.config import DEFAULT_LEGS, RECOMMENDATION_POLICY_VERSION, RecommendationPolicy
from src.phase4.joint import MODEL_VERSIONS, PHASE3_METHOD, PropLeg
from src.preprocess import TARGETS

STATUS_PRIORITY = {"champion": 0, "frozen_reference": 1, "shadow": 2, "empirical_research": 3, "unverified": 4}
STALE_WARNINGS = {"stale_roster": "Roster information was stale at the prediction cutoff.",
                  "stale_player_history": "The player's most recent verified appearance was stale.",
                  "stale_injury_report": "The most recent available injury report was stale.",
                  "stale_lineup": "The available lineup information was stale."}
METRICS = ("n", "brier", "ece", "log_loss")


def policy_record(policy):
    options = asdict(policy)
    digest = sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()[:12]
    return {"version": f"{RECOMMENDATION_POLICY_VERSION}:{digest}", "settings": options}


def _number(value, *, minimum=0, maximum=None):
    return (isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)
            and value >= minimum and (maximum is None or value <= maximum))


def _file_signature(path):
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _csv_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(DictReader(handle))


@lru_cache(maxsize=4)
def _frozen_reports(root, _signatures):
    tables = root / "results" / "tables"
    performance = {row["target"]: row for row in _csv_rows(tables / "test_results.csv") if row["model"] == "selected"}
    coverage = {row["target"]: row for row in _csv_rows(tables / "class_distribution.csv") if row["split"] == "test"}
    calibration = defaultdict(list)
    for row in _csv_rows(tables / "calibration_results.csv"):
        if row["model"] == "selected":
            calibration[row["target"]].append(row)
    reports = {}
    for stat in TARGETS.keys() & performance.keys() & coverage.keys():
        model = root / "models" / f"{stat}_selected.joblib"
        with suppress(ValueError, KeyError, OSError):
            with model.open("rb") as handle:
                version = file_digest(handle, "sha256").hexdigest()
            selected, sample, bins = performance[stat], coverage[stat], calibration[stat]
            n = sum(int(row["n"]) for row in bins)
            reports[(stat, version)] = {"source": "frozen_chronological_holdout", "n": int(sample["rows"]),
                "brier": float(selected["brier"]), "log_loss": float(selected["log_loss"]),
                "ece": sum(int(row["n"]) * abs(float(row["predicted"]) - float(row["observed"])) for row in bins) / n if n else None,
                "end": sample["last"], "coverage": n / int(sample["rows"]) if n else None,
                "observed_rate": float(sample["proportion"])}
    return reports


def _frozen_evidence():
    # Resolve the preserved academic assessments relative to the repository, not the working directory.
    root = Path(__file__).resolve().parents[2]
    tables = root / "results" / "tables"
    artifacts = [tables / f"{name}.csv" for name in ("test_results", "calibration_results", "class_distribution")]
    artifacts.extend(root / "models" / f"{stat}_selected.joblib" for stat in TARGETS)
    return _frozen_reports(root, tuple(_file_signature(path) for path in artifacts))


def prediction_key(prediction):
    return (prediction.get("model_version"), prediction.get("target", prediction.get("stat")),
            prediction.get("operator", ">="), prediction.get("threshold"))


def _calibration(rows):
    labels = np.asarray([row["outcome"] for row in rows], dtype=float)
    forecasts = np.asarray([row["probability"] for row in rows], dtype=float)
    bins = np.minimum((forecasts * 10).astype(int), 9)
    errors = [abs((forecasts - labels)[bins == index].sum()) for index in np.unique(bins)]
    return {"source": "genuine_prospective", "n": len(rows), "game_days": len({row["game_date"] for row in rows}),
            "brier": float(np.mean((forecasts - labels) ** 2)), "ece": float(sum(errors) / len(rows)),
            "observed_rate": float(labels.mean())}


def _frozen_prediction_evidence(prediction, cutoff, reports):
    version, stat, operator, threshold = prediction_key(prediction)
    if prediction.get("feature_schema") != FEATURE_SCHEMA or operator != ">=" or TARGETS.get(stat) != threshold:
        return {}
    report = reports.get((stat, version))
    return report if report and str(cutoff.date()) > report["end"] else {}


class RecommendationEvidence:
    """Read recent official outcomes and model artifacts with cutoff and version alignment."""

    def __init__(self, root, environment, policy):
        self.ledger = Ledger(root, environment=environment)
        self.models = ModelStore(root, environment=environment)
        self.policy, self.environment = policy, environment
        self._evaluations = None
        self._recent_summary = None
        self._manifests = {}
        self._frozen = _frozen_evidence()

    def historical(self, prediction, cutoff):
        if report := _frozen_prediction_evidence(prediction, cutoff, self._frozen):
            return report
        version, stat, operator, threshold = prediction_key(prediction)
        if not version:
            return {}
        if version not in self._manifests:
            with suppress(ValueError, KeyError, OSError):
                self._manifests[version] = self.models.manifest(version)
        artifact = self._manifests.get(version, {})
        if (artifact.get("task") != "classification" or artifact.get("target") != stat or operator != ">="
                or artifact.get("threshold") != threshold or not artifact.get("test_end")
                or timestamp(artifact["test_end"]) >= cutoff):
            return {}
        test = artifact.get("metrics", {}).get("test", {})
        bins = test.get("reliability", ())
        observed = (sum(row["actual"] * row["n"] for row in bins) / sum(row["n"] for row in bins)) if bins else None
        return {"source": "phase3_chronological_holdout", "end": artifact["test_end"],
                "coverage": artifact.get("validation_coverage"), "observed_rate": observed} | {
                    key: test.get(key) for key in METRICS}

    def recent(self, cutoff):
        if self.environment != "production":
            return {}
        start = cutoff.date() - timedelta(days=self.policy.calibration_days)
        signature = start, tuple(sorted(self.ledger.evaluation_revisions().items()))
        if self._evaluations is None or self._evaluations[0] != signature:
            rows = self.ledger.evaluations(official_only=True, since=start, history=True, model_only=True)
            ordered = [(timestamp(row["evaluated_at"]), row) for row in rows if row.get("evaluated_at")]
            ordered.sort(key=lambda pair: pair[0])
            self._evaluations = signature, tuple(pair[0] for pair in ordered), tuple(pair[1] for pair in ordered)
            self._recent_summary = None
        _, observed, rows = self._evaluations
        prefix = bisect_right(observed, cutoff)
        if self._recent_summary is not None and self._recent_summary[0] == prefix:
            return self._recent_summary[1]
        latest = {}
        for row in rows[:prefix]:
            latest[(row["snapshot_id"], row["prediction_id"])] = row
        groups = defaultdict(list)
        for row in latest.values():
            if (row.get("outcome") in (0, 1) and row.get("evaluation_status") == "evaluated"
                    and _number(row.get("probability"), maximum=1)):
                groups[prediction_key(row)].append(row)
        summary = {key: _calibration(group) for key, group in groups.items() if len(group) >= self.policy.min_calibration_sample}
        self._recent_summary = prefix, summary
        return summary


def _role(prediction, freshness):
    if prediction.get("kind") == "shadow":
        return "shadow"
    version, stat, operator, threshold = prediction_key(prediction)
    for row in freshness.get("phase3_models", ()):
        if (row.get("version") == version and row.get("role") == "champion" and operator == ">="
                and row.get("target_key") == f"classification:{stat}:{threshold:g}"):
            return "champion"
    reference = freshness.get("models", {}).get(stat, {})
    if (operator == ">=" and TARGETS.get(stat) == threshold and reference.get("version") == version
            and prediction.get("feature_schema") == FEATURE_SCHEMA):
        return "frozen_reference"
    return "unverified"


def validated_projections(player):
    valid = {}
    for key, entries in player.get("context_features", {}).get("phase3_projections", {}).items():
        stat = key.removeprefix("regression:")
        approved = next((row for row in entries if row.get("role") == "champion"
                         and _number(row.get("expected"))), None)
        if approved:
            valid[stat] = approved
    return valid


def _support_interval(hits, count):
    if not count:
        return None
    rate = hits / count
    adjustment = 1.96**2 / count
    center = (rate + adjustment / 2) / (1 + adjustment)
    radius = sqrt((rate * (1 - rate) + adjustment / 4) * adjustment) / (1 + adjustment)
    return [max(0., center - radius), min(1., center + radius)]


def _event_key(leg):
    stat, op, line = leg.stat, leg.operator, leg.line
    if stat == "minutes":
        return stat, op, line
    if op in {">", ">="}:
        return stat, ">=", floor(line) + 1 if op == ">" else ceil(line)
    return stat, "<=", ceil(line) - 1 if op == "<" else floor(line)


def ranked(rows, *, by_reliability=False):
    """Return validated tiers first, then the configured evidence score within each tier."""
    priority = "reliability_score" if by_reliability else "ranking_score"
    return sorted(rows, key=lambda row: (STATUS_PRIORITY.get(row.get("validation_status"), 4),
                                         -(row.get(priority) or 0), -(row.get("ranking_score") or 0), str(row.get("tipoff_at", "")),
                                         str(row.get("player_id", "")), row.get("stat", ""),
                                         float(row.get("threshold", 0)), row.get("operator", "")))


def _freshness(player, game_freshness, policy, minutes_cv):
    availability = player.get("availability_evidence") or player.get("availability")
    warnings = set(player.get("data_warnings") or ())
    missing = set(player.get("missing_inputs") or ())
    context = player.get("context_features", player.get("context", {}))
    cautions = [message for code, message in STALE_WARNINGS.items() if code in warnings]
    scope = game_freshness.get("model_validation_scope")
    if scope == "regular_season" and game_freshness.get("game_type") != scope:
        cautions.insert(0, "This forecast uses models validated on regular-season games.")
    reasons = [code for code in ("stale_roster", "stale_player_history") if code in warnings]
    quality = 1.
    if game_freshness.get("schedule_is_stale"):
        cautions.append("The game schedule was stale at the prediction cutoff.")
        reasons.append("stale_schedule")
    if availability in {"uncertain", "questionable", "probable", "doubtful"}:
        cautions.append("Participation was uncertain at the prediction cutoff.")
        reasons.append("participation_uncertain")
    if availability in {None, "unknown", "missing", "unreported"} or "stale_injury_report" in warnings:
        quality -= .24
        if "stale_injury_report" not in warnings:
            cautions.append("No current explicit availability evidence was saved.")
        if policy.require_availability_evidence:
            reasons.append("insufficient_availability_evidence")
    if "pregame_lineup" in missing or "stale_lineup" in warnings:
        quality -= .08
        if "stale_lineup" not in warnings:
            cautions.append("A verified pregame lineup was unavailable.")
    if context.get("recent_team_change"):
        quality -= .16
        cautions.append("Recent verified appearances may predate the player's roster change.")
    if unavailable := context.get("confirmed_unavailable_teammate_ids"):
        count = len(unavailable)
        cautions.append(f"The saved report listed {count} {'teammate' if count == 1 else 'teammates'} as unavailable.")
    if minutes_cv is not None:
        quality -= min(.35, .45 * minutes_cv)
        if minutes_cv > policy.max_recent_minutes_cv:
            cautions.append("Minutes varied substantially across the recent appearances.")
            reasons.append("unstable_recent_minutes")
    quality -= .15 * len(set(reasons) & {"stale_roster", "stale_player_history", "stale_schedule"})
    return max(0., quality), cautions, reasons


@dataclass(frozen=True)
class _PlayerEvidence:
    identity: dict
    cutoff: pd.Timestamp
    policy: RecommendationPolicy
    own: pd.DataFrame
    dates: np.ndarray
    projections: dict
    context: dict
    minutes: float | None
    minutes_cv: float | None
    quality: float
    cautions: list
    exclusions: list


def _assess(leg, p, role, model_version, historical, recent_calibration, player):
    own, dates, policy = player.own, player.dates, player.policy
    values = np.asarray(own[leg.stat], dtype=float) if leg.stat in own else np.array([])
    valid = np.isfinite(values)
    values, known_dates = values[valid], dates[valid]
    hits = OPERATORS[leg.operator](values, leg.line)
    size, hit_count = len(values), int(hits.sum())
    recent = hits[-policy.recent_games:]
    recent_size, recent_hits = len(recent), int(recent.sum())
    recent_rate = recent_hits / recent_size if recent_size else None
    interval = _support_interval(hit_count, size)
    width = interval[1] - interval[0] if interval else 1.
    active_evidence = recent_calibration or historical
    ece, brier = active_evidence.get("ece"), active_evidence.get("brier")
    evidence_score = .25 if role == "empirical_research" else .35
    if _number(ece, maximum=1):
        evidence_score = 1 - min(1., ece / max(policy.max_calibration_error, 1e-3))
    observed_rate = active_evidence.get("observed_rate")
    if _number(brier, maximum=1) and _number(observed_rate, maximum=1) and 0 < observed_rate < 1:
        skill = 1 - brier / (observed_rate * (1 - observed_rate))
        evidence_score = (evidence_score + np.clip((skill + 1) / 2, 0., 1.)) / 2
    coverage = historical.get("coverage")
    if _number(coverage, maximum=1):
        evidence_score *= coverage
    support = min(1., size / max(30, policy.min_history)) * (1 - width)
    factors = (p, recent_rate or 0., evidence_score, player.quality, support)
    score = sum(weight * value for weight, value in zip(policy.weights, factors, strict=True)) / sum(policy.weights)
    checks = (*player.exclusions, *(reason for condition, reason in (
        (role == "unverified", "unverified_model_role"), (p < policy.min_probability, "below_probability_floor"),
        (size < policy.min_history, "insufficient_history"), (recent_size < policy.min_recent_games, "insufficient_recent_history"),
        (recent_rate is None or recent_rate < policy.min_recent_hit_rate, "weak_recent_support"),
        (width > policy.max_support_width, "wide_historical_support"),
        (role == "empirical_research" and hit_count in (0, size), "one_sided_empirical_support"),
        (_number(ece, maximum=1) and ece > policy.max_calibration_error, "poor_model_calibration"),
    ) if condition))
    reasons = [f"This threshold was reached in {recent_hits} of {recent_size} recent verified appearances."] if recent_size else []
    if player.minutes is not None:
        reasons.append(f"The player averaged {player.minutes:.1f} minutes across those recent appearances.")
    if _number(player.context.get("opponent_points_allowed_10")) and leg.stat == "pts":
        reasons.append(f"The saved matchup feature shows {player.context['opponent_points_allowed_10']:.1f} recent points allowed per game by the opponent.")
    if _number(ece, maximum=1):
        method = "Recent prospective" if recent_calibration else "Held-out historical"
        reasons.append(f"{method} calibration error was {ece:.1%} for this model and threshold.")
    gentle = list(player.cautions)
    if role in {"shadow", "empirical_research", "unverified"}:
        gentle.append("This is an experimental probability conditional on playing.")
    if role == "frozen_reference":
        gentle.append("Live calibration can differ from the frozen model's historical results." if historical else
                      "A version-matched holdout assessment was unavailable for this snapshot.")
    if role == "empirical_research":
        gentle.append("The statistical distribution has no validated classifier at this exact threshold.")
    if width > min(.35, policy.max_support_width):
        gentle.append("The interval around the observed historical hit rate is wide.")
    if size < policy.min_history:
        gentle.append("Too few verified player appearances support this threshold.")
    if recent_rate is not None and recent_rate < policy.min_recent_hit_rate:
        gentle.append("The threshold has been inconsistent across recent appearances.")
    if _number(ece, maximum=1) and ece > policy.max_calibration_error:
        gentle.append("The probability model exceeded the configured calibration-error limit.")
    return player.identity | leg.to_dict() | {
        "cutoff_at": player.cutoff.isoformat(),
        "probability": p, "conditional_on_participation": True, "validation_status": role,
        "model_version": model_version, "ranking_score": round(float(score), 6), "quality_score": round(player.quality, 6),
        "reliability_score": round(evidence_score, 6), "sample_size": size, "historical_hits": hit_count,
        "historical_hit_rate": hit_count / size if size else None, "recent_hits": recent_hits,
        "recent_sample_size": recent_size, "recent_hit_rate": recent_rate,
        "recent_values": [{"date": day, "value": float(value), "hit": bool(hit)} for day, value, hit in
                          zip(known_dates[-recent_size:], values[-recent_size:], recent, strict=True)] if recent_size else [],
        "uncertainty_interval": interval, "uncertainty_kind": "historical_hit_rate_wilson_95", "recent_minutes": player.minutes,
        "recent_minutes_cv": player.minutes_cv, "projection": player.projections.get(leg.stat),
        "evidence": {"historical": historical or None, "recent": recent_calibration or None},
        "reasons": reasons, "cautions": gentle, "eligible": not checks, "selection_reasons": list(checks),
    }


def assess_player(player, source, forecast, game, cutoff, freshness, policy, thresholds, *, evidence=None, recent=None):
    """Assess the exact saved model thresholds and the configured empirical research alternatives."""
    if (not policy.enabled or player.get("state") != "analyzed" or player.get("availability") in
            {"confirmed_unavailable", "out"}):
        return []
    own = forecast.draws.iloc[:forecast.own_games]
    dates = own["day"].astype(str).str.slice(0, 10).to_numpy()
    recent_minutes = own.minutes.tail(policy.recent_games).to_numpy(dtype=float)
    recent_minutes = recent_minutes[np.isfinite(recent_minutes)]
    minutes = float(recent_minutes.mean()) if len(recent_minutes) else None
    minutes_cv = float(recent_minutes.std() / minutes) if minutes else None
    quality, cautions, exclusions = _freshness(player | source, freshness, policy, minutes_cv)
    projections = validated_projections(source) or player.get("validated_projections", {})
    context = source.get("context_features", player.get("context", {}))
    identity = {key: player.get(key) for key in ("player_id", "player_name", "team", "team_id", "opponent", "opponent_id",
                                                "availability", "availability_evidence", "data_warnings")} | {
        "game_id": game["game_id"], "tipoff_at": game["tipoff_at"]}
    statistics = _PlayerEvidence(identity, cutoff, policy, own, dates, projections, context, minutes, minutes_cv,
                                 quality, cautions, exclusions)
    seen = set()
    output = []

    def assess(leg, probability, role, version, historical=None, evaluated=None):
        return _assess(leg, float(probability), role, version, historical or {}, evaluated or {}, statistics)

    for prediction in source.get("predictions", ()):
        if prediction.get("kind", "model") not in {"model", "shadow"}:
            continue
        if prediction.get("kind") == "shadow" and prediction.get("paired_model_version") and prediction.get("distribution"):
            # Exact paired distribution trials are displayed with their saved line.
            # They enter automatic ranking only after comparable prospective review.
            continue
        version, stat, operator, line = prediction_key(prediction)
        p = prediction.get("probability")
        if not version or not _number(p, maximum=1) or stat not in own or operator not in OPERATORS or not _number(line):
            continue
        leg = PropLeg(stat, operator, line)
        role = _role(prediction, freshness)
        if role == "shadow" and not policy.include_shadows:
            continue
        historical = (evidence.historical(prediction, cutoff) if evidence else
                      _frozen_prediction_evidence(prediction, cutoff, _frozen_evidence()) if role == "frozen_reference" else {})
        output.append(assess(leg, p, role, version, historical, (recent or {}).get(prediction_key(prediction))))
        if role != "unverified":
            seen.add(_event_key(leg))
    if policy.empirical_research:
        for stat, lines in thresholds.items():
            if stat not in own:
                continue
            options = []
            for line in lines:
                for op in (">", "<"):
                    leg = PropLeg(stat, op, line)
                    if _event_key(leg) not in seen:
                        p = forecast.threshold(stat, line, op)["probability"]
                        options.append(assess(leg, p, "empirical_research", MODEL_VERSIONS[PHASE3_METHOD]))
            if options:
                qualifying = [row for row in options if row["eligible"]]
                output.append(ranked(qualifying or options)[0])
    return ranked(output)


def select_recommendations(players, policy):
    choices = []
    for player in players:
        unique = {}
        for row in ranked(player.get("individual_predictions", ()), by_reliability=True):
            if row["eligible"]:
                leg = PropLeg(row["stat"], row["operator"], row["threshold"])
                unique.setdefault(_event_key(leg), row)
        choices.extend(list(unique.values())[:policy.max_candidates_per_player])
    return ranked(choices, by_reliability=True)[:policy.max_per_game]


def snapshot_recommendations(record, policy=None, predictions=()):
    """Read immutable recommendations or recover a local retrospective view of an older snapshot."""
    if "recommendations" in record:
        return record["recommendations"]
    policy = policy or RecommendationPolicy()
    groups = defaultdict(list)
    for row in predictions:
        if row.get("snapshot_id") == record.get("snapshot_id") and row.get("game_id") == record["game"]["game_id"]:
            groups[row["player_id"]].append(row)
    candidates = []
    cutoff = timestamp(record["cutoff_at"])
    for player in record["players"]:
        donors = player.get("donors")
        if not donors or not donors["own_games"]:
            continue
        draws = pd.DataFrame(donors["data"], columns=donors["columns"])
        forecast = JointForecast(draws, np.asarray(donors["weights"]), cutoff.isoformat(), player["player_id"],
                                 donors["own_games"], donors["pooled_games"])
        rows = assess_player(player, {"predictions": groups[player["player_id"]]}, forecast, record["game"], cutoff,
                             record.get("freshness", {}), policy, DEFAULT_LEGS)
        candidates.append({"individual_predictions": [row | {"retrospective_display": True} for row in rows]})
    return select_recommendations(candidates, policy)
