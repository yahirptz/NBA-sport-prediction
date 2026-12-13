"""Serve Phase 3 champions and bounded shadow models alongside the academic fallback."""
from collections import defaultdict
from copy import deepcopy
from math import isfinite
import logging
from threading import RLock

import numpy as np
import pandas as pd

from src.phase1.features import LEGACY_FINAL_HOUR
from src.phase1.storage import timestamp
from src.phase2.prediction import ForecastBatch, _digest
from src.phase2.targets import SPECIALIZED_CLASSIFICATION_THRESHOLDS
from src.phase3.dataset import FEATURE_SCHEMA, forecast_features, published_history, regular_box_coordinates
from src.phase3.evidence import BINARY_BASELINE, RECENT_BASELINE, slot
from src.phase44.shadow_minutes import MinutesShadow
from src.phase45.shadow import OpportunityShadow
from src.phase46.distribution_shadow import DistributionShadow

LOG = logging.getLogger(__name__)


def _vector(frame, columns):
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"Runtime features unavailable: {', '.join(sorted(missing))}")
    return frame.loc[:, columns]


def _values(frame):
    return frame.astype(object).where(pd.notna(frame), None).to_dict("records")


def _version_time(manifest):
    return timestamp(manifest["registered_at"])


class AdaptivePredictor:
    """Keep a stable base predictor and atomically observe new approved versions per batch."""

    def __init__(self, reference, models, *, max_shadows=6, build_features=None, now=None):
        self.reference, self.models, self.max_shadows = reference, models, max_shadows
        self.override_features = build_features
        self.now = now
        self.minutes_shadow = MinutesShadow(models)
        self.opportunity_shadow = OpportunityShadow(models)
        self.distribution_shadow = DistributionShadow(models)
        self._history_key = None
        self._history_cutoff = None
        self._history = None
        self._coordinates = None
        self._features = {}
        self._selection = None
        self._mutex = RLock()

    def _model_selection(self, cutoff, *, explicit=False):
        champions = self.models.champions(as_of=cutoff)
        paths = tuple((self.models.root / "decisions").glob("*.json"))
        # Decisions are immutable. Rebuild the selection at their observed cutoff.
        cache_key = tuple(sorted(champions.items())), frozenset(paths), cutoff.isoformat() if explicit else None
        if self._selection is None or self._selection[0] != cache_key:
            current, by_slot = {}, {}
            for key, version in champions.items():
                try:
                    current[key] = self.models.manifest(version)
                except (ValueError, OSError, KeyError) as error:
                    LOG.warning("Phase 3 failed to read active manifest %s: %s", key, error)
                    self.models.rollback(key, "Active manifest could not be read", {"error": str(error)},
                                         expected_version=version)
            decisions = {}
            for decision in self.models.decisions():
                if timestamp(decision["recorded_at"]) <= cutoff:
                    decisions.setdefault(decision["version"], decision)
            for key in sorted({item["target_key"] for item in decisions.values()}):
                choices = sorted((item for item in decisions.values() if item["target_key"] == key),
                                 key=lambda row: (row["recorded_at"], row["version"]))
                for decision in choices:
                    if (not decision["historical_qualified"] or decision["version"] == champions.get(key)
                            or decision.get("active_version") != champions.get(key) or not decision.get("shadow_required")):
                        continue
                    if (decision["shadow"].get("dates", 0) >= 3 * decision["policy"]["min_shadow_dates"]
                            and not decision["qualified"]):
                        continue
                    try:
                        candidate = self.models.manifest(decision["version"])
                    except (ValueError, OSError, KeyError) as error:
                        LOG.warning("Phase 3 failed to read candidate manifest %s: %s", key, error)
                        continue
                    by_slot[key] = candidate
                    break
            self._selection = cache_key, current, by_slot
        _, current, candidates = self._selection
        current = {key: manifest for key, manifest in current.items() if _version_time(manifest) <= cutoff}
        candidates = [manifest for manifest in candidates.values() if _version_time(manifest) <= cutoff]
        # Prefer small coverage of the existing classification and minutes features.
        candidates.sort(key=lambda row: (row["task"] != "classification", row["target"] != "minutes",
                                         row["registered_at"], row["target_key"]))
        return [("champion", row) for row in current.values()] + [("shadow", row) for row in candidates[:self.max_shadows]]

    def _frame(self, view, game, players, cutoff):
        if self.override_features is not None:
            return self.override_features(view, game, players, cutoff)
        from src.phase3.dataset import CONTEXT_FEATURES, context_values, prepare_history

        commits = getattr(view, "commits", None)
        marks = tuple(path / field for field in ("players.parquet", "box_versions.parquet", "games.parquet")
                      for path in commits if (path / field).exists()) if commits is not None else None
        eastern = cutoff.tz_convert("America/New_York")
        date = cutoff.tz_convert("America/Chicago").date()
        boundary = (eastern.tz_localize(None) - pd.Timedelta(hours=LEGACY_FINAL_HOUR)).date()
        if marks is None or self._history_key is None or self._history_key[0] != marks:
            self._coordinates = regular_box_coordinates(view)
        key = marks, date, boundary
        if marks is None or key != self._history_key or cutoff < self._history_cutoff:
            self._history = published_history(view, cutoff, coordinates=self._coordinates)
            self._prepared = prepare_history(self._history)
            self._history_key = key
            self._history_cutoff = cutoff
            self._features.clear()
        group_key = game["game_id"], game["tipoff_at"], tuple(row["player_id"] for row in players)
        if group_key not in self._features:
            sides = []
            for side in ("home", "away"):
                roster = [row for row in players if row["team_id"] == game[f"{side}_team_id"]]
                if roster:
                    sides.append(forecast_features(self._history, game, side, roster, cutoff, prepared=self._prepared))
            frame = pd.concat(sides, ignore_index=True).set_index("player_id") if sides else pd.DataFrame()
            if len(self._features) >= 30:
                self._features.clear()
            self._features[group_key] = frame
        frame = self._features[group_key].copy()
        for player in players:
            for name, value in context_values(player).items():
                frame.at[player["player_id"], name] = np.nan if value is None else value
        return frame.reindex(columns=list(dict.fromkeys([*frame.columns, *CONTEXT_FEATURES])))

    def _failed_model(self, manifest, role, error):
        LOG.warning("Phase 3 %s %s failed: %s", role, manifest["target_key"], error)
        if role == "champion":
            try:
                self.models.rollback(manifest["target_key"], "Production inference health check failed",
                                     {"error": str(error)}, expected_version=manifest["version"])
            except (ValueError, RuntimeError, OSError) as rollback_error:
                LOG.warning("Could not record model rollback. This batch will use the fallback: %s", rollback_error)

    def build_for_window(self, view, game, now, *, deadline=None):
        return self.build(view, game, now, deadline=deadline)

    def build(self, view, game, now, *, deadline=None, **kwargs):
        from src.phase3.training import predict_bundle, projection

        requested = timestamp(now)
        cutoff = timestamp(kwargs.get("data_cutoff") or requested)
        initial = self.reference.build(view, game, now, **kwargs)
        end = timestamp(deadline) if deadline is not None else timestamp(game["tipoff_at"])
        if self.now is not None and deadline is not None and end - timestamp(self.now()) <= pd.Timedelta(seconds=18):
            return initial
        with self._mutex:
            try:
                selections = self._model_selection(cutoff, explicit="data_cutoff" in kwargs)
            except (ValueError, RuntimeError, OSError, KeyError) as error:
                LOG.warning("Phase 3 could not select models. Using academic forecasts: %s", error)
                return initial
            shadow = None
            try:
                if self.max_shadows:
                    shadow = self.minutes_shadow.ready(cutoff)
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
                LOG.warning("Phase 4.4 minutes shadow could not be selected: %s", error)
            opportunity = None
            distribution = None
            # Opportunity trials get two bounded slots beside the existing registry
            # selections, so ordinary nightly challengers retain their evidence.
            capacity = min(2, self.max_shadows)
            if capacity > 0 and requested < timestamp(game["tipoff_at"]):
                try:
                    opportunity = self.opportunity_shadow.ready(cutoff)
                except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
                    LOG.warning("Phase 4.5 opportunity shadow could not be selected: %s", error)
                try:
                    distribution = self.distribution_shadow.ready(cutoff)
                except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
                    LOG.warning("Phase 4.6 player distribution shadow could not be selected: %s", error)
            if not selections and shadow is None and opportunity is None and distribution is None:
                return initial
            players = deepcopy(initial.players)
            eligible = [player for player in players if player["eligibility"] == "eligible"]
            if not eligible:
                return initial
            try:
                frame = self._frame(view, game, eligible, cutoff).reindex(
                    [player["player_id"] for player in eligible])
            except (ValueError, RuntimeError, OSError, KeyError) as error:
                LOG.warning("Phase 3 historical features are unavailable. Using academic forecasts: %s", error)
                return initial
            models_used = []
            for role, manifest in selections:
                if self.now is not None and end - timestamp(self.now()) < pd.Timedelta(seconds=6):
                    break
                if manifest["feature_schema"] != FEATURE_SCHEMA:
                    self._failed_model(manifest, role, ValueError("runtime feature schema mismatch"))
                    continue
                try:
                    bundle = self.models.load(manifest["version"])
                    features = _vector(frame, manifest["feature_columns"])
                    if manifest["task"] == "classification":
                        values = np.asarray(predict_bundle(bundle, features), dtype=float)
                        raw = np.asarray(predict_bundle(bundle, features, raw=True), dtype=float)
                        if (values.shape != (len(eligible),) or raw.shape != values.shape or not np.isfinite(values).all()
                                or not np.isfinite(raw).all() or ((values < 0) | (values > 1)).any()
                                or ((raw < 0) | (raw > 1)).any()):
                            raise ValueError("invalid classification probabilities")
                        self._classification(eligible, manifest, role, frame, _values(features), values, raw)
                    else:
                        estimates = projection(bundle, features)
                        self._regression(eligible, manifest, role, frame, _values(features), estimates)
                    models_used.append({"version": manifest["version"], "target_key": manifest["target_key"], "role": role})
                except (ValueError, TypeError, RuntimeError, OSError, KeyError, ImportError) as error:
                    self._failed_model(manifest, role, error)
            if shadow is not None and (self.now is None or end - timestamp(self.now()) >= pd.Timedelta(seconds=6)):
                try:
                    features = _vector(frame, shadow["feature_columns"])
                    estimates = self.minutes_shadow.project(shadow, features)
                    self._regression(eligible, shadow, "shadow", frame, _values(features), estimates)
                    models_used.append({"version": shadow["version"], "target_key": shadow["target_key"], "role": "shadow"})
                except (ValueError, TypeError, RuntimeError, OSError, KeyError, ImportError) as error:
                    self._failed_model(shadow, "shadow", error)
            if opportunity is not None and end - (timestamp(self.now()) if self.now is not None else requested) >= pd.Timedelta(seconds=10):
                try:
                    projected = self.opportunity_shadow.project(
                        opportunity, view, game, eligible, frame, cutoff, limit=capacity)
                    if self.now is None or timestamp(self.now()) < min(end, timestamp(game["tipoff_at"])):
                        by_id = {player["player_id"]: player for player in eligible}
                        for manifest, features, values, raw in projected:
                            matched = [by_id[key] for key in features.index]
                            self._classification(matched, manifest, "shadow", frame, _values(features), values, raw)
                            models_used.append({"version": manifest["version"], "target_key": manifest["target_key"], "role": "shadow"})
                except (ValueError, TypeError, RuntimeError, OSError, KeyError, ImportError) as error:
                    LOG.warning("Phase 4.5 opportunity shadow could not be scored: %s", error)
            if distribution is not None and end - (timestamp(self.now()) if self.now is not None else requested) >= pd.Timedelta(seconds=10):
                try:
                    projected = self.distribution_shadow.project(distribution, view, game, eligible, frame, cutoff)
                    if self.now is None or timestamp(self.now()) < min(end, timestamp(game["tipoff_at"])):
                        by_id = {player["player_id"]: player for player in eligible}
                        for manifest, features, values, raw, comparison, summary in projected:
                            matched = [by_id[key] for key in features.index]
                            self._distribution(matched, manifest, _values(features), values, raw, comparison, summary)
                            models_used.append({"version": manifest["version"], "target_key": manifest["target_key"], "role": "shadow"})
                except (ValueError, TypeError, RuntimeError, OSError, KeyError, ImportError) as error:
                    LOG.warning("Phase 4.6 player distribution shadow could not be scored: %s", error)
            if not models_used:
                return initial
            context = initial.context | {"phase3_models": models_used}
            return ForecastBatch(players, _digest({"reference": initial.input_hash, "phase3": players}), context)

    @staticmethod
    def _distribution(players, manifest, features, calibrated, raw, comparator, summary):
        summary_fields = ("expected", "lower", "median", "upper", "under", "push", "over")
        for player, inputs, probability, uncalibrated, paired, stats in zip(
                players, features, calibrated, raw, comparator, summary, strict=True):
            condition = {"target": manifest["target"], "threshold": manifest["threshold"], "operator": ">=",
                         "classification_cutoff": .5, "feature_schema": manifest["feature_schema"],
                         "feature_columns": list(inputs), "features": inputs,
                         "missing_features": [name for name, value in inputs.items() if value is None]}
            candidate = condition | {"kind": "shadow", "model_name": manifest["algorithm"],
                                     "model_version": manifest["version"], "probability": float(probability),
                                     "raw_probability": float(uncalibrated), "predicted_class": int(probability >= .5),
                                     "paired_model_version": manifest["paired_model_version"],
                                     "model_family": manifest["model_family"],
                                     "calibration_method": manifest["calibration_method"],
                                     "distribution": dict(zip(summary_fields, map(float, stats), strict=True))}
            baseline = condition | {"kind": "baseline", "model_name": manifest["paired_model_name"],
                                    "model_version": manifest["paired_model_version"], "probability": float(paired),
                                    "predicted_class": int(paired >= .5)}
            player["predictions"].extend((candidate, baseline))

    @staticmethod
    def _classification(players, manifest, role, frame, features, values, raw):
        key = manifest["target_key"]
        target, threshold = manifest["target"], manifest["threshold"]
        baseline_field = (f"ewm_{target}_10" if target in {"double_double", "triple_double"} and threshold == 1 else
                          f"hit_{target}_10" if SPECIALIZED_CLASSIFICATION_THRESHOLDS.get(target) == threshold else None)
        for player, inputs, probability, uncalibrated in zip(players, features, values, raw, strict=True):
            existing = player["predictions"]
            match = next((row for row in existing if row.get("kind", "model") == "model" and
                          slot("classification", row["target"], row["threshold"]) == key), None)
            # Additional targets can run in shadow. Production requires a recorded deployment.
            record = dict(target=manifest["target"], threshold=manifest["threshold"], probability=float(probability),
                          raw_probability=float(uncalibrated), model_name=manifest["algorithm"],
                          model_version=manifest["version"], kind="shadow" if role == "shadow" else "model",
                          classification_cutoff=.5, predicted_class=int(probability >= .5),
                          feature_schema=manifest["feature_schema"], feature_columns=list(inputs), features=inputs,
                          missing_features=[name for name, value in inputs.items() if value is None])
            if role == "champion" and match is not None:
                record["baselines"] = match.get("baselines", {})
                existing.remove(match)
            elif (baseline_field is not None and not any(row["target"] == target and row.get("threshold") == threshold
                                                        and row.get("model_version") == BINARY_BASELINE
                              for row in existing)):
                historical = frame.loc[player["player_id"]].get(baseline_field)
                if historical is not None and pd.notna(historical) and 0 <= historical <= 1:
                    existing.append(dict(target=target, threshold=threshold, probability=float(historical),
                                         kind="baseline", model_name="weighted historical hit rate",
                                         model_version=BINARY_BASELINE, classification_cutoff=.5,
                                         predicted_class=int(historical >= .5)))
            existing.append(record)

    @staticmethod
    def _regression(players, manifest, role, frame, features, estimates):
        key, target = manifest["target_key"], manifest["target"]
        columns = ("expected", "median", "lower", "upper")
        try:
            values = np.column_stack([np.asarray(estimates[column], dtype=float) for column in columns])
        except (TypeError, KeyError) as error:
            raise ValueError("The model did not return an interval") from error
        if (values.shape != (len(players), len(columns)) or not np.isfinite(values).all()
                or (values < 0).any() or (values[:, 2] > values[:, 1]).any() or (values[:, 1] > values[:, 3]).any()):
            raise ValueError("invalid projected outcome interval")
        for player, inputs, numbers in zip(players, features, values, strict=True):
            context = player.setdefault("context_features", {})
            target_records = context.setdefault("phase3_projections", defaultdict(list))[key]
            target_records.append(dict(zip(columns, map(float, numbers), strict=True)) |
                                  {"role": role, "version": manifest["version"], "algorithm": manifest["algorithm"],
                                   "feature_schema": manifest["feature_schema"], "features": inputs,
                                   "point_statistic": manifest.get("point_statistic", "mean"), "interval_level": manifest.get("training_configuration", {}).get("interval_coverage", .8)})
            baseline_column = f"mean_{target}_10"
            current = frame.loc[player["player_id"]]
            baseline = current.get(baseline_column, current.get(f"ewm_{target}_10"))
            if baseline is not None and not pd.isna(baseline) and isfinite(float(baseline)) and not any(
                    item["role"] == "baseline" for item in target_records):
                target_records.append({"role": "baseline", "version": RECENT_BASELINE, "expected": float(baseline)})
