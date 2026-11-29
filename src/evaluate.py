"""Scoring, calibration, and paired date-cluster bootstrap."""
import numpy as np
import pandas as pd
from sklearn import metrics


def score(y, labels, probability):
    tn, fp, fn, tp = metrics.confusion_matrix(y, labels, labels=[0, 1]).ravel()
    results = dict(accuracy=metrics.accuracy_score(y, labels),
                   balanced_accuracy=metrics.balanced_accuracy_score(y, labels),
                   precision=metrics.precision_score(y, labels, zero_division=0),
                   recall=metrics.recall_score(y, labels, zero_division=0),
                   f1=metrics.f1_score(y, labels, zero_division=0),
                   tn=tn, fp=fp, fn=fn, tp=tp)
    if probability is not None:
        results.update(roc_auc=metrics.roc_auc_score(y, probability),
                       average_precision=metrics.average_precision_score(y, probability),
                       brier=metrics.brier_score_loss(y, probability),
                       log_loss=metrics.log_loss(y, probability))
    return results


def reliability(y, p):
    data = pd.DataFrame({"outcome": y, "probability": p, "confidence": np.maximum(p, 1-p),
                         "correct": (p >= .5) == y})
    data["probability_bin"] = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
    data["confidence_bin"] = pd.cut(data.confidence, np.linspace(.5, 1, 6), include_lowest=True)
    return (
        data.groupby("probability_bin", observed=True).agg(
            n=("outcome", "size"), predicted=("probability", "mean"), observed=("outcome", "mean")).reset_index(),
        data.groupby("confidence_bin", observed=True).agg(
            n=("outcome", "size"), confidence=("confidence", "mean"), accuracy=("correct", "mean")).reset_index(),
    )


def bootstrap(dates, y, model, baseline, repetitions=1500):
    values = pd.DataFrame({"date": dates, "n": 1, "model_accuracy": (model >= .5) == y,
                           "baseline_accuracy": (baseline >= .5) == y,
                           "model_brier": (model-y)**2, "baseline_brier": (baseline-y)**2})
    totals = values.groupby("date").sum().to_numpy()
    rng = np.random.default_rng(42)
    sums = totals[rng.integers(len(totals), size=(repetitions, len(totals)))].sum(axis=1)
    samples = sums[:, 1:] / sums[:, :1]
    point = totals.sum(axis=0)[1:] / totals[:, 0].sum()
    result = []
    for metric, offset in [("accuracy", 0), ("brier", 2)]:
        for comparison, estimate, draws in [
            ("model", point[offset], samples[:, offset]),
            ("historical_hit_rate", point[offset+1], samples[:, offset+1]),
            ("model_minus_baseline", point[offset]-point[offset+1], samples[:, offset]-samples[:, offset+1]),
        ]:
            low, high = np.quantile(draws, [.025, .975])
            result.append(dict(metric=metric, comparison=comparison, estimate=estimate,
                               low=low, high=high, clusters=len(totals), repetitions=repetitions))
    return result


def errors(data, y, p, stat):
    def present_bins(values, bins, labels):
        return pd.cut(values, bins, labels=labels, include_lowest=True).astype("string").fillna("unknown")

    dimensions = {
        "history": present_bins(data.games_prior, [-1, 0, 9, np.inf], ["none", "1–9", "10+"]),
        "minutes": present_bins(data.mean_minutes_10, [0, 15, 28, np.inf], ["0–15", ">15–28", ">28"]),
        "venue": data.home.map({0: "away", 1: "home"}),
        "rest": present_bins(data.days_rest, [0, 0.5, 6, np.inf], ["back-to-back", "1–6 days", "7+ days"]),
        "variability": present_bins(data[f"std_{stat}_10"], [0, {"pts": 6, "reb": 2, "ast": 2}[stat], np.inf],
                                    ["lower", "higher"]),
    }
    rows = []
    for dimension, groups in dimensions.items():
        for label in groups.unique():
            mask = groups.eq(label).to_numpy()
            rows.append(dict(target=stat, dimension=dimension, group=label, n=int(mask.sum()),
                             frequency=y[mask].mean(), accuracy=((p[mask]>=.5)==y[mask]).mean(),
                             brier=((p[mask]-y[mask])**2).mean()))
    return rows
