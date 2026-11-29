"""Build pregame features from completed player and team games."""
import numpy as np
import pandas as pd

from src.preprocess import TARGETS

ROLL = ["pts", "reb", "ast", "minutes", "fga", "fg_pct", "fg3a", "fta", "tov", "pf", "plus_minus"]
WINDOWS = [3, 5, 10]
GROUPS = ["target_history", "player_history", "context"]
CATEGORIES = ["opponent"]
FEATURE_PATH = "data/processed/features.parquet"


def defense_history(games, predictions):
    totals = games.groupby(["game_id", "game_date", "opponent"], as_index=False).pts.sum()
    # 'opponent' is the defending team. Exclude the entire prediction date.
    daily = totals.groupby(["game_date", "opponent"], as_index=False).pts.mean()
    daily = daily.sort_values("game_date")
    daily["opponent_points_allowed_10"] = daily.groupby("opponent").pts.transform(
        lambda values: values.rolling(10, min_periods=1).mean())
    requests = predictions[["game_date", "opponent"]].assign(row=np.arange(len(predictions)))
    # Parquet history and an appended matchup can use different string and datetime dtypes.
    key_types = {"opponent": object, "game_date": "datetime64[ns]"}
    requests = requests.astype(key_types).sort_values("game_date")
    daily = daily.drop(columns="pts").astype(key_types)
    merged = pd.merge_asof(requests, daily,
                           on="game_date", by="opponent", allow_exact_matches=False)
    return merged.sort_values("row").opponent_points_allowed_10.to_numpy()


def engineer(games, query=None):
    """Optionally append a single hypothetical row with no box score."""
    data = games.copy()
    if query is not None:
        data = pd.concat([data.loc[data.player_id.isin(query.player_id)], query], ignore_index=True)
    data = data.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    data["fg_pct"] = data.fgm.div(data.fga.where(data.fga.gt(0)))
    players = data.groupby("player_id", sort=False)
    season_keys = [data.player_id, data.season]
    prior = players[ROLL].shift()
    elapsed = (data.game_date - players.game_date.shift()).dt.days
    features = {"games_prior": players.cumcount(), "days_rest": (elapsed-1).clip(lower=0),
                "back_to_back": elapsed.eq(1).where(elapsed.notna()).astype(float),
                "opponent_points_allowed_10": defense_history(games, data)}
    for stat in [*TARGETS, "minutes"]:
        features[f"last_{stat}"] = prior[stat]
        features[f"season_{stat}"] = data.groupby(["player_id", "season"])[stat].shift().groupby(season_keys).transform(
            lambda values: values.expanding().mean())
    for stat in ROLL:
        values = prior[stat].groupby(data.player_id, sort=False)
        for window in WINDOWS:
            features[f"mean_{stat}_{window}"] = values.transform(
                lambda x: x.rolling(window, min_periods=1).mean())
            if stat in TARGETS:
                features[f"std_{stat}_{window}"] = values.transform(
                    lambda x: x.rolling(window, min_periods=2).std())
                hits = prior[stat].ge(TARGETS[stat]).astype(float).where(prior[stat].notna())
                features[f"hit_{stat}_{window}"] = hits.groupby(data.player_id, sort=False).transform(
                    lambda x: x.rolling(window, min_periods=1).mean())
    return pd.concat([data.drop(columns="fg_pct"), pd.DataFrame(features)], axis=1)


def feature_names(stat, window, group):
    columns = [f"last_{stat}", f"season_{stat}", f"mean_{stat}_{window}",
               f"std_{stat}_{window}", f"hit_{stat}_{window}"]
    if group in GROUPS[1:]:
        columns += [f"mean_{col}_{window}" for col in ROLL if col != stat]
        columns += [f"{kind}_{other}" for other in [*TARGETS, "minutes"] if other != stat
                    for kind in ["last", "season"]]
        columns.append("games_prior")
    if group == "context":
        columns += ["days_rest", "back_to_back", "home", "opponent", "opponent_points_allowed_10"]
    return columns
