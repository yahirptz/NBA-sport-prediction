import numpy as np

from src.preprocess import TARGETS


def baselines(train, prediction, stat):
    prevalence = train[f"target_{stat}"].mean()
    hit_rates = prediction[f"hit_{stat}_10"].fillna(prevalence).to_numpy()
    average = prediction[f"mean_{stat}_10"]
    fallback = train[stat].mean()
    majority = np.full(len(prediction), prevalence)
    return {
        "majority": ((majority >= .5).astype(int), majority),
        "historical_average": (average.fillna(fallback).ge(TARGETS[stat]).astype(int).to_numpy(), None),
        "historical_hit_rate": ((hit_rates >= .5).astype(int), hit_rates),
    }
