"""Summarize observed box scores and historical features before modeling."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.preprocess import STATS, TARGETS
from src.visualization import LABELS, save, style


def explore(data, results):
    style()
    tables = results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    data[STATS].describe().T.rename(columns={"50%": "median"}).to_csv(tables / "descriptive_statistics.csv")
    data.groupby("home")[list(TARGETS)+["minutes"]].agg(["count", "mean", "median", "std"]).to_csv(
        tables / "home_away_summary.csv")
    data.isna().sum().rename("missing").to_csv(tables / "missing_values.csv")
    correlations = data[["mean_pts_10", "mean_reb_10", "mean_ast_10", "mean_minutes_10", "mean_fga_10",
                         "mean_fg_pct_10", "mean_fta_10", "mean_tov_10", "days_rest"]].corr()
    correlations.to_csv(tables / "historical_correlations.csv")
    for stat, label in {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "minutes": "Minutes played"}.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(data[stat], discrete=stat != "minutes", color="#225578", ax=ax)
        ax.set(title=f"{label} per regular-season appearance", xlabel=label, ylabel="Player-games")
        if stat in TARGETS:
            ax.axvline(TARGETS[stat]-.5, color="#c54e28", label=LABELS[stat])
            ax.legend()
        save(fig, results, f"distribution_{stat}")
    fig, ax = plt.subplots(figsize=(8, 4))
    frequency = data.groupby("season")[[f"target_{s}" for s in TARGETS]].mean()
    frequency.columns = list(LABELS.values())
    frequency.plot(marker="o", ax=ax)
    ax.set(title="Positive class proportions by NBA season", xlabel="Season", ylabel="Share of appearances",
           ylim=(0, .55))
    save(fig, results, "target_class_distribution")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(correlations, vmin=-1, vmax=1, cmap="vlag", annot=True, fmt=".2f", ax=ax)
    ax.set(title="Pearson correlations among pregame features", xlabel="Pregame feature", ylabel="Pregame feature")
    save(fig, results, "feature_correlation")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.regplot(data=data.sample(3500, random_state=42), x="mean_minutes_10", y="pts", x_bins=12, ax=ax)
    ax.set(title="Historical minutes and next-game points", xlabel="Mean minutes in up to 10 prior games",
           ylabel="Current game points")
    save(fig, results, "minutes_and_scoring")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for index, stat in enumerate(TARGETS):
        for row, (feature, label) in enumerate([(f"std_{stat}_10", "Prior-game standard deviation"),
                                                (f"hit_{stat}_10", "Prior-game hit rate")]):
            sns.histplot(data[feature], bins=20, ax=axes[row, index])
            axes[row, index].set(title=LABELS[stat], xlabel=label, ylabel="Player-games")
    fig.suptitle("Player consistency and empirical hit rates")
    save(fig, results, "consistency_hit_rates")
