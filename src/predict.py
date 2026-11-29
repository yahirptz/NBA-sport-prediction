"""Score one historical or hypothetical appearance with saved pipelines."""
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from src.feature_engineering import engineer
from src.preprocess import TARGETS


def load_models(directory=Path("models")):
    return {stat: joblib.load(directory / f"{stat}_selected.joblib") for stat in TARGETS}


def predict_row(row, bundles):
    date = pd.Timestamp(row.game_date.iloc[0])
    cutoff = max(bundle["selected_through"] for bundle in bundles.values())
    if date <= cutoff:
        raise ValueError(f"Choose a date after the validation season ended on {cutoff:%Y-%m-%d}.")
    with threadpool_limits(limits=2):
        return {stat: float(bundle["model"].predict_proba(row[bundle["columns"]])[0, 1])
                for stat, bundle in bundles.items()}


def hypothetical(games, player_id, opponent, home, date):
    date = pd.Timestamp(date).normalize()
    history = games.loc[games.game_date.lt(date)]
    player_history = history.loc[history.player_id.eq(player_id)]
    if player_history.empty:
        raise ValueError("This player has no recorded appearance before the prediction date.")
    latest = player_history.iloc[-1]
    start_year = date.year - int(date.month < 7)
    season = f"{start_year}-{str(start_year+1)[-2:]}"
    query = pd.DataFrame([dict(game_id="hypothetical", game_date=date, season=season, player_id=player_id,
                               player_name=latest.player_name, team=latest.team, opponent=opponent, home=int(home))])
    return engineer(history, query).tail(1), player_history.tail(10)
