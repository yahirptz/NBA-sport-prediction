"""Publication figures from generated evaluation tables and predictions."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.tree import plot_tree

from src.preprocess import TARGETS

LABELS = {"pts": "20+ points", "reb": "5+ rebounds", "ast": "3+ assists"}
COLORS = ["#c54e28", "#225578", "#51825b"]


def style():
    sns.set_theme(style="whitegrid", context="notebook", palette=COLORS)


def save(fig, results, name):
    directory = results / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def compare(data, x, metric, title, xlabel, results, filename):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=data.assign(Threshold=data.target.map(LABELS)), x=x, y=metric,
                hue="Threshold", ax=ax, errorbar=None)
    ax.set(title=title, xlabel=xlabel, ylabel=metric.upper() if metric in {"f1", "roc_auc"} else metric.title(),
           ylim=(0, 1))
    ax.tick_params(axis="x", labelrotation=20)
    save(fig, results, filename)


def figures(results, models):
    style()
    tables = results / "tables"

    def read(name):
        return pd.read_csv(tables / f"{name}.csv")

    test = read("test_results")
    algorithms = test.loc[test.model.isin(["logistic", "tree", "forest", "boosting", "mlp"])]
    for metric in ["accuracy", "f1", "roc_auc"]:
        compare(algorithms, "model", metric, f"2025–26 algorithm comparison by {metric.replace('_', ' ')}",
                "Classifier", results, f"model_{metric}")
    compare(test.loc[test.model.isin(["selected", "majority", "historical_average", "historical_hit_rate"])],
            "model", "accuracy", "Selected models and baselines on the test season", "Prediction method",
            results, "baseline_comparison")
    compare(read("lookback_comparison"), "window", "roc_auc", "Validation ROC-AUC by lookback window",
            "Previous games", results, "lookback_comparison")
    compare(read("feature_comparison"), "group", "roc_auc", "Validation ROC-AUC by feature group",
            "Feature group", results, "feature_comparison")

    calibration = read("calibration_results")
    confidence = read("confidence_results")
    importance = read("feature_importance")
    figure_names = ["confusion_matrices", "roc_curves", "precision_recall_curves",
                    "calibration_curves", "confidence_accuracy", "probability_distributions"]
    panels = [plt.subplots(1, 3, figsize=(13, 4)) for _ in figure_names]
    for index, (stat, label) in enumerate(LABELS.items()):
        prediction = pd.read_parquet(results / "predictions" / f"{stat}.parquet")
        y = prediction.outcome
        row = test.loc[test.target.eq(stat) & test.model.eq("selected")].iloc[0]
        ax = panels[0][1][index]
        sns.heatmap([[row.tn, row.fp], [row.fn, row.tp]], annot=True, fmt="d", cmap="Blues",
                    cbar=False, ax=ax, xticklabels=["Below", "Hit"], yticklabels=["Below", "Hit"])
        ax.set(title=f"{label} · test confusion", xlabel="Predicted outcome", ylabel="Actual outcome")
        for method, legend, color in [("selected", "Selected model", COLORS[0]),
                                      ("historical_hit_rate", "Historical hit rate", COLORS[1])]:
            p = prediction[method]
            fpr, tpr, _ = roc_curve(y, p)
            panels[1][1][index].plot(fpr, tpr, label=legend, color=color)
            precision, recall, _ = precision_recall_curve(y, p)
            panels[2][1][index].plot(recall, precision, label=legend, color=color)
            subset = calibration.loc[calibration.target.eq(stat) & calibration.model.eq(method)]
            panels[3][1][index].plot(subset.predicted, subset.observed, "o-", label=legend, color=color)
            subset = confidence.loc[confidence.target.eq(stat) & confidence.model.eq(method)]
            panels[4][1][index].plot(subset.confidence, subset.accuracy, "o-", label=legend, color=color)
            panels[5][1][index].hist(p, bins=np.linspace(0, 1, 21), histtype="step",
                                      label=legend, color=color, linewidth=1.8)
        panels[1][1][index].plot([0, 1], [0, 1], "--", color=".6")
        panels[2][1][index].axhline(y.mean(), linestyle="--", color=".6")
        panels[3][1][index].plot([0, 1], [0, 1], "--", color=".6")
        axes_labels = [("ROC", "False-positive rate", "True-positive rate"),
                       ("precision–recall", "Recall", "Precision"),
                       ("calibration", "Mean predicted probability", "Observed event rate"),
                       ("confidence", "Mean class confidence", "Observed accuracy"),
                       ("probabilities", "Predicted event probability", "Player-games")]
        for (_, axes), (suffix, xlabel, ylabel) in zip(panels[1:], axes_labels):
            axes[index].set(title=f"{label} · {suffix}", xlabel=xlabel, ylabel=ylabel)
            axes[index].legend(fontsize=8)
        fig, ax = plt.subplots(figsize=(8, 5))
        top = importance.loc[importance.target.eq(stat)].nlargest(10, "auc_drop").sort_values("auc_drop")
        ax.barh(top.feature, top.auc_drop, xerr=top.repeat_sd, color=COLORS[index])
        ax.set(title=f"{label} · validation permutation importance", xlabel="Mean ROC-AUC loss after shuffling",
               ylabel="Pregame feature")
        save(fig, results, f"importance_{stat}")
    for (fig, _), name in zip(panels, figure_names):
        save(fig, results, name)

    bundle = joblib.load(models / "pts_tree.joblib")
    model = bundle["model"]
    fig, ax = plt.subplots(figsize=(14, 5))
    plot_tree(model.steps[-1][1], feature_names=[x.split("__", 1)[-1] for x in model.steps[0][1].get_feature_names_out()],
              class_names=["Below 20", "20 or more"], max_depth=2, filled=True, fontsize=8, ax=ax)
    ax.set_title("Top splits of the 20-point decision tree")
    save(fig, results, "decision_tree")
