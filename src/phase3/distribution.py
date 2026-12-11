"""Point-in-time empirical joint distributions from observed NBA box scores."""
from dataclasses import dataclass
from numbers import Integral, Real
from time import perf_counter

import numpy as np
import pandas as pd

from src.evaluate import bootstrap
from src.phase1.features import LEGACY_FINAL_HOUR
from src.phase1.storage import timestamp
from src.phase2.targets import DOUBLE_FIELDS, OPERATORS
from src.phase3.dataset import regular_box_coordinates

EASTERN = "America/New_York"
BOX_COLUMNS = ("minutes", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov",
               "fgm", "fga", "fg3a", "ftm", "fta")
REBOUND_COMPONENTS = ("oreb", "dreb")
COMBINATIONS = {
    "pts_reb": ("pts", "reb"), "pts_ast": ("pts", "ast"), "reb_ast": ("reb", "ast"),
    "pts_reb_ast": ("pts", "reb", "ast"), "stl_blk": ("stl", "blk"),
}
SUPPORTED_TARGETS = (*BOX_COLUMNS, *REBOUND_COMPONENTS, *COMBINATIONS, "double_double", "triple_double")
CORRELATION_STATS = ("minutes", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov")
DEFAULT_EVENTS = {
    "pts20_reb5": (("pts", ">=", 20), ("reb", ">=", 5)),
    "pts25_ast5": (("pts", ">=", 25), ("ast", ">=", 5)),
    "pts20_reb5_ast3": (("pts", ">=", 20), ("reb", ">=", 5), ("ast", ">=", 3)),
    "threes3_points20": (("fg3m", ">=", 3), ("pts", ">=", 20)),
}
DEFAULT_THRESHOLDS = (("pts", ">", 19.5), ("pts", ">=", 25), ("reb", ">", 7.5),
                      ("ast", "<", 4.5), ("fg3m", ">=", 3), ("pts_reb_ast", ">", 34.5))


def _stamp_series(values):
    # Offset-free clocks cannot establish that the outcome was available before the cutoff.
    explicit = values.astype("string").str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    return pd.to_datetime(values.where(explicit), utc=True, format="mixed", errors="coerce")


def _local_day(cutoff):
    return cutoff.tz_convert(EASTERN).tz_localize(None).normalize()


def history_from_view(view, cutoff):
    """Use only the most recent complete box revision known by this cutoff."""
    cutoff = timestamp(cutoff)
    players, versions = regular_box_coordinates(view)
    if players.empty or versions.empty:
        return players
    available = versions.loc[versions.revision.eq("seed") | _stamp_series(versions.retrieved_at).le(cutoff)]
    keys = available.drop_duplicates("game_id", keep="last")[["game_id", "revision"]]
    return players.merge(keys, on=["game_id", "revision"], how="inner", validate="many_to_one")


def _prepare(history):
    required = {"game_id", "game_date", "player_id", *BOX_COLUMNS}
    if missing := sorted(required - set(history.columns)):
        raise ValueError(f"Joint box score columns are unavailable: {', '.join(missing)}")
    optional = (*REBOUND_COMPONENTS, "home", "opponent_id", "opponent", "played", "observed_at", "completed_at", "published_at")
    columns = ["game_id", "game_date", "player_id", *BOX_COLUMNS, *(col for col in optional if col in history)]
    data = history.loc[:, columns].copy()
    if "played" in data:
        data = data.loc[data.played.eq(True)].copy()
    game_days = pd.to_datetime(data.game_date.astype("string").str[:10], format="%Y-%m-%d", errors="coerce")
    data["day"] = game_days
    evidence = [col for col in ("observed_at", "completed_at", "published_at") if col in data]
    clock = pd.DataFrame({col: _stamp_series(data[col]) for col in evidence}, index=data.index)
    invalid_clock = pd.Series(False, index=data.index)
    if evidence:
        invalid_clock = (data[evidence].notna() & clock.isna()).any(axis=1)
    data["available_at"] = clock.max(axis=1) if evidence else pd.Series(pd.NaT, index=data.index, dtype="datetime64[ns, UTC]")
    data["available_at"] = _stamp_series(data.available_at)
    data = data.loc[~invalid_clock & data.day.notna() & data.game_id.notna() & data.player_id.notna()].copy()
    data[list(BOX_COLUMNS)] = data[list(BOX_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    values = data[list(BOX_COLUMNS)].to_numpy(dtype=float, na_value=np.nan)
    valid = np.all(np.isfinite(values) & (values >= 0), axis=1)
    valid &= np.all(np.floor(values[:, 1:]) == values[:, 1:], axis=1)
    valid &= (data.fg3m.le(data.fgm) & data.fgm.le(data.fga) & data.fg3m.le(data.fg3a)
              & data.fg3a.le(data.fga) & data.ftm.le(data.fta)
              & data.pts.eq(2 * data.fgm + data.fg3m + data.ftm)).fillna(False).to_numpy(dtype=bool)
    data = data.loc[valid].sort_values(["day", "game_id", "player_id"], kind="stable").reset_index(drop=True)
    if data.duplicated(["game_id", "player_id"]).any():
        raise ValueError("Select exactly one verified box score revision before fitting a joint distribution")
    for name, fields in COMBINATIONS.items():
        data[name] = data[list(fields)].sum(axis=1)
    if set(REBOUND_COMPONENTS) <= set(data):
        rebounds = data[list(REBOUND_COMPONENTS)].apply(pd.to_numeric, errors="coerce")
        known = np.isfinite(rebounds).all(axis=1) & rebounds.ge(0).all(axis=1) & rebounds.mod(1).eq(0).all(axis=1)
        data[list(REBOUND_COMPONENTS)] = rebounds.where(known & rebounds.sum(axis=1).eq(data.reb), np.nan)
    else:
        data[list(REBOUND_COMPONENTS)] = np.nan
    counts = data[list(DOUBLE_FIELDS)].ge(10).sum(axis=1)
    data["double_double"], data["triple_double"] = counts.ge(2).astype("int8"), counts.ge(3).astype("int8")
    return data


def _event(event):
    stat, operator, line = event
    if stat not in SUPPORTED_TARGETS:
        raise ValueError(f"Statistical target is unavailable: {stat}")
    if operator not in OPERATORS:
        raise ValueError(f"Comparison must be one of {', '.join(OPERATORS)}")
    if isinstance(line, (bool, np.bool_)) or not isinstance(line, Real) or not np.isfinite(line) or line < 0:
        raise ValueError("Threshold must be a finite nonnegative number")
    return stat, operator, float(line)


def _weights(values):
    weights = np.asarray(values, dtype=float)
    return weights / weights.sum()


@dataclass(frozen=True)
class JointForecast:
    """A weighted empirical measure over intact observed player-game outcomes."""

    draws: pd.DataFrame
    weights: np.ndarray
    cutoff: str
    player_id: int
    own_games: int
    pooled_games: int

    @property
    def effective_sample_size(self):
        return float(1 / np.square(self.weights).sum())

    @property
    def quality(self):
        return {"as_of": self.cutoff, "own_games": self.own_games, "pooled_games": self.pooled_games,
                "effective_sample_size": self.effective_sample_size,
                "method": "weighted_observed_box_scores", "conditional_on_participation": True}

    @property
    def available_targets(self):
        return tuple(name for name in SUPPORTED_TARGETS if name in self.draws and
                     (name not in REBOUND_COMPONENTS or self.draws[name].notna().all()))

    def _array(self, statistic):
        if statistic not in self.available_targets:
            raise ValueError(f"Statistical target is unavailable: {statistic}")
        return self.draws[statistic].to_numpy(dtype=float)

    def _mass(self, mask):
        return float(np.clip(self.weights[mask].sum(), 0, 1))

    def threshold(self, stat, line, operator=None):
        """Return strict over, strict under and exact-line mass with optional comparison."""
        stat, comparator, line = _event((stat, ">" if operator is None else operator, line))
        values = self._array(stat)
        below, exact = values < line, values == line
        under, push, over = (self._mass(mask) for mask in (below, exact, values > line))
        result = {"stat": stat, "line": line, "over": over, "under": under, "push": push}
        if operator is not None:
            result.update(operator=comparator, probability=self._mass(OPERATORS[comparator](values, line)))
        return result

    def summary(self, stat=None, *, interval=.8):
        """Report expectation, median and central weighted prediction interval."""
        if not 0 < interval < 1:
            raise ValueError("Interval mass must be strictly between zero and one")
        if stat is None:
            return {name: self.summary(name, interval=interval) for name in self.available_targets}
        values = self._array(stat)
        order = values.argsort(kind="stable")
        mass = self.weights[order].cumsum()
        quantiles = ((1 - interval) / 2, .5, (1 + interval) / 2)
        lower, median, upper = values[order[np.searchsorted(mass, quantiles).clip(0, len(values) - 1)]]
        mean = float(np.dot(values, self.weights))
        deviation = float(np.sqrt(np.dot((values - mean) ** 2, self.weights)))
        return {"mean": mean, "median": float(median), "lower": float(lower), "upper": float(upper),
                "standard_deviation": deviation, "interval": float(interval), "as_of": self.cutoff}

    def joint(self, events):
        conditions = [_event(event) for event in events]
        if len(conditions) < 2:
            raise ValueError("Joint analysis requires at least two conditions")
        hits = np.logical_and.reduce([OPERATORS[op](self._array(stat), line) for stat, op, line in conditions])
        return self._mass(hits)

    def correlations(self, stats=CORRELATION_STATS):
        values = np.column_stack([self._array(stat) for stat in stats])
        centered = values - self.weights @ values
        covariance = (centered.T * self.weights) @ centered
        deviation = np.sqrt(covariance.diagonal().clip(min=0))
        nonconstant = np.ptp(values, axis=0) > 0
        deviation = np.where(nonconstant, deviation, 0)
        denominator = deviation[:, None] * deviation
        correlations = np.divide(covariance, denominator, out=np.full_like(covariance, np.nan), where=denominator > 0)
        return pd.DataFrame(correlations.clip(-1, 1), index=stats, columns=stats)

    def simulate(self, n=10_000, seed=42):
        """Sample coherent box-score vectors using a reproducible local generator."""
        if isinstance(n, bool) or not isinstance(n, Integral) or not 1 <= n <= 100_000:
            raise ValueError("Choose between 1 and 100,000 simulations")
        sampled = np.random.default_rng(seed).choice(len(self.draws), size=n, p=self.weights)
        return self.draws.iloc[sampled][list(self.available_targets)].reset_index(drop=True)


class OutcomeDistribution:
    """Condition observed outcomes on recent player role and known pregame context."""

    def __init__(self, history, cutoff, *, min_history=5, own_limit=75, pool_size=60, pooled_search=6_000):
        if not 2 <= min_history <= own_limit or pool_size < 1 or pooled_search < pool_size:
            raise ValueError("Invalid limits for joint outcome history")
        self.cutoff = timestamp(cutoff)
        self._data = _prepare(history)
        self.min_history, self.own_limit = min_history, own_limit
        self.pool_size, self.pooled_search = pool_size, pooled_search
        self._by_player = {key: rows for key, rows in self._data.groupby("player_id", sort=False)}

    @classmethod
    def fit(cls, history, *, cutoff, **options):
        return cls(history, cutoff, **options)

    @staticmethod
    def _eligible(frame, cutoff):
        day = _local_day(cutoff)
        legacy_day = (cutoff.tz_convert(EASTERN).tz_localize(None) - pd.Timedelta(hours=LEGACY_FINAL_HOUR)).normalize()
        known = frame.available_at.le(cutoff) | (frame.available_at.isna() & frame.day.lt(legacy_day))
        return frame.loc[frame.day.lt(day) & known]

    def _own(self, player_id, cutoff):
        own = self._by_player.get(player_id)
        return self._eligible(own, cutoff).tail(self.own_limit) if own is not None else self._data.iloc[:0]

    def forecast(self, player_id, *, cutoff=None, context=None, projections=None, empirical=False):
        cutoff = self.cutoff if cutoff is None else timestamp(cutoff)
        if cutoff > self.cutoff:
            raise ValueError("Forecast cutoff follows the fitted knowledge boundary")
        own = self._own(player_id, cutoff)
        if len(own) < self.min_history:
            raise ValueError(f"Insufficient verified history for player {player_id}: {len(own)} usable prior games")
        if empirical:
            return JointForecast(own, _weights(np.ones(len(own))), cutoff.isoformat(), int(player_id), len(own), 0)

        context = context or {}
        anchors = {"minutes": float(own.minutes.tail(10).mean())}
        for stat, projection in (projections or {}).items():
            if stat not in BOX_COLUMNS or isinstance(projection, (bool, np.bool_)):
                raise ValueError(f"Unsupported projection anchor: {stat}")
            if not isinstance(projection, Real) or not np.isfinite(projection) or projection < 0:
                raise ValueError(f"Invalid projection anchor for {stat}")
            anchors[stat] = float(projection)

        scales = {stat: max(float(own[stat].std(ddof=0)) * 1.5, 8.0 if stat == "minutes" else 2.0) for stat in anchors}

        def similarities(frame):
            distance = sum(((frame[stat].to_numpy(dtype=float) - center) / scales[stat]) ** 2
                           for stat, center in anchors.items()) / len(anchors)
            weights = np.exp(-.5 * np.minimum(distance, 16))
            for field, boost in (("home", 1.25), ("opponent_id", 1.2), ("opponent", 1.2)):
                if field in frame and pd.notna(context.get(field)):
                    weights *= np.where(frame[field].eq(context[field]).fillna(False), boost, 1.0)
                    if field == "opponent_id":
                        break
            return weights

        evidence = _weights(similarities(own) * np.exp2(-np.arange(len(own) - 1, -1, -1) / 35))
        # For limited-history players, blend with recent peers having a similar minutes profile.
        # Never use observed outcome fragments or assemble invalid shooting lines.
        if len(own) >= 20:
            return JointForecast(own, evidence, cutoff.isoformat(), int(player_id), len(own), 0)
        stop = int(self._data.day.searchsorted(_local_day(cutoff), side="left"))
        pool = self._eligible(self._data.iloc[max(0, stop - self.pooled_search):stop], cutoff)
        pool = pool.loc[pool.player_id.ne(player_id)]
        if pool.empty:
            return JointForecast(own, evidence, cutoff.isoformat(), int(player_id), len(own), 0)
        pool_weights = similarities(pool)
        selected = np.argsort(-pool_weights, kind="stable")[:self.pool_size]
        borrowed_weight = (20 - len(own)) / 40
        combined = pd.concat([own, pool.iloc[selected]], ignore_index=True)
        weights = np.concatenate([evidence * (1 - borrowed_weight), _weights(pool_weights[selected]) * borrowed_weight])
        return JointForecast(combined, _weights(weights), cutoff.isoformat(), int(player_id), len(own), len(selected))


def _probability_metrics(entries):
    if not entries:
        return {"n": 0}
    actual = np.asarray([entry[0] for entry in entries], dtype=float)
    estimates = np.asarray([entry[1] for entry in entries])
    bounded = estimates.clip(1e-12, 1 - 1e-12)
    bins = []
    groups = np.minimum((estimates * 10).astype(int), 9)
    for group in np.unique(groups):
        selected = groups == group
        bins.append({"bin": int(group), "n": int(selected.sum()), "mean_probability": float(estimates[selected].mean()),
                     "observed_frequency": float(actual[selected].mean())})
    return {"n": len(entries), "observed_rate": float(actual.mean()), "brier": float(np.mean((estimates - actual) ** 2)),
            "log_loss": float(np.mean(-actual * np.log(bounded) - (1 - actual) * np.log1p(-bounded))),
            "ece": sum(item["n"] * abs(item["mean_probability"] - item["observed_frequency"]) for item in bins) / len(entries),
            "calibration": bins}


def _projection_metrics(entries):
    actual, mean, lower, upper = np.asarray(entries).T
    error = mean - actual
    variation = np.square(actual - actual.mean()).sum()
    return {"n": len(entries), "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "median_absolute_error": float(np.median(np.abs(error))), "bias": float(error.mean()),
            "r2": None if variation == 0 else float(1 - np.square(error).sum() / variation),
            "interval_coverage": float(((lower <= actual) & (actual <= upper)).mean()),
            "mean_interval_width": float((upper - lower).mean())}


def benchmark_joint(history, *, start, end, cutoff, max_queries=1_200, min_history=5,
                    events=None, thresholds=DEFAULT_THRESHOLDS):
    """Walk forward by Eastern game day, evaluating only labels with prior donor history."""
    if max_queries < 1:
        raise ValueError("Benchmark query count must be positive")
    began = perf_counter()
    events = {name: tuple(_event(event) for event in conditions)
              for name, conditions in (DEFAULT_EVENTS if events is None else events).items()}
    if any(len(conditions) < 2 for conditions in events.values()):
        raise ValueError("Each joint benchmark needs at least two conditions")
    thresholds = tuple(_event(event) for event in thresholds)
    model = OutcomeDistribution.fit(history, cutoff=cutoff, min_history=min_history)
    last_day = _local_day(model.cutoff)
    if pd.Timestamp(start) > pd.Timestamp(end) or pd.Timestamp(end) >= last_day:
        raise ValueError("Benchmark dates must be ordered and prior to the verified dataset cutoff")
    source_days = pd.to_datetime(history.game_date.astype("string").str[:10], format="%Y-%m-%d", errors="coerce")
    source_matches = source_days.between(start, end)
    if "played" in history:
        source_matches &= history.played.eq(True)
    labels = model._data.loc[model._data.day.between(start, end) &
                             (model._data.available_at.isna() | model._data.available_at.le(model.cutoff))]
    valid_outcomes = len(labels)
    if valid_outcomes > max_queries:
        labels = labels.iloc[np.linspace(0, len(labels) - 1, max_queries, dtype=int)]
    threshold_scores = {f"{stat}{op}{line}": [] for stat, op, line in thresholds}
    event_scores = {name: {method: [] for method in ("conditioned", "historical_joint", "independence_reference")}
                    for name in events}
    projections = {stat: [] for stat in CORRELATION_STATS}
    forecasted = 0
    forecast_days = []
    for row in labels.to_dict("records"):
        # Same-day results are embargoed. The fallback formalizes date-only archives.
        as_of = (row["day"] + pd.Timedelta(hours=LEGACY_FINAL_HOUR)).tz_localize(EASTERN).tz_convert("UTC")
        try:
            modeled = model.forecast(row["player_id"], cutoff=as_of, context=row)
        except ValueError:
            continue
        forecasted += 1
        forecast_days.append(row["day"])
        empirical = model.forecast(row["player_id"], cutoff=as_of, empirical=True)
        for name, joint_event in events.items():
            actual = int(all(OPERATORS[op](row[stat], line) for stat, op, line in joint_event))
            marginals = [modeled.threshold(stat, line, op)["probability"] for stat, op, line in joint_event]
            for method, p in (("conditioned", modeled.joint(joint_event)),
                              ("historical_joint", empirical.joint(joint_event)),
                              ("independence_reference", float(np.prod(marginals)))):
                event_scores[name][method].append((actual, p))
        for stat, op, line in thresholds:
            actual = int(OPERATORS[op](row[stat], line))
            threshold_scores[f"{stat}{op}{line}"].append((actual, modeled.threshold(stat, line, op)["probability"]))
        for stat in projections:
            values = modeled.summary(stat)
            projections[stat].append((row[stat], values["mean"], values["lower"], values["upper"]))
    uncertainty = {}
    if len(set(forecast_days)) >= 5:
        for name, methods in event_scores.items():
            actual, chosen = np.asarray(methods["conditioned"]).T
            comparisons = {}
            for method in ("historical_joint", "independence_reference"):
                estimates = np.asarray(methods[method])[:, 1]
                bootstrap_rows = bootstrap(forecast_days, actual, chosen, estimates, repetitions=399)
                difference = next(row for row in bootstrap_rows if row["metric"] == "brier"
                                  and row["comparison"] == "model_minus_baseline")
                comparisons[method] = {key: value for key, value in difference.items() if key != "comparison"}
            uncertainty[name] = comparisons
    return {"start": str(start), "end": str(end), "source_outcomes": int(source_matches.sum()),
            "valid_outcomes": valid_outcomes, "sampled": len(labels), "forecasted": forecasted,
            "coverage": forecasted / len(labels) if len(labels) else None, "seconds": perf_counter() - began,
            "joint": {name: {method: _probability_metrics(entries) for method, entries in methods.items()}
                      for name, methods in event_scores.items()},
            "joint_brier_differences": uncertainty,
            "thresholds": {name: _probability_metrics(entries) for name, entries in threshold_scores.items()},
            "projections": {stat: _projection_metrics(entries) if entries else {"n": 0}
                            for stat, entries in projections.items()}}
