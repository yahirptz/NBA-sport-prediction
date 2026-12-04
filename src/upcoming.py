"""Build pregame features, score frozen pipelines, and keep an append-only forecast history."""
import hashlib
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

import joblib
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from src.feature_engineering import engineer, feature_names
from src.nba_data import CACHE, CENTRAL, SEASON, upcoming
from src.preprocess import TARGETS

OPTIONS = {"selected": "Automatically selected best models", "logistic": "Logistic regression",
           "tree": "Decision tree", "forest": "Random forest", "boosting": "Histogram gradient boosting",
           "mlp": "Multilayer perceptron"}
HISTORY = CACHE / "forecasts.sqlite3"


def load_options(directory=Path("models"), *, names=None):
    options, unavailable = {}, {}
    metadata = json.loads((directory / "metadata.json").read_text())
    for name in OPTIONS if names is None else names:
        try:
            if metadata["mode"] != "full" or metadata["sklearn"] != sklearn.__version__:
                raise ValueError("Full models with the installed scikit-learn version are required")
            models = {}
            for stat in TARGETS:
                path = directory / f"{stat}_{name}.joblib"
                bundle = joblib.load(path)
                config = bundle["configuration"]
                model = bundle["model"]
                columns = feature_names(stat, int(config["window"]), config["group"])
                if (config["target"] != stat or (name != "selected" and name != config["model"])
                        or columns != bundle["columns"] or list(model.feature_names_in_) != columns
                        or list(model.classes_) != [0, 1]):
                    raise ValueError(f"Incompatible {stat} model schema")
                models[stat] = bundle | {"version": hashlib.sha256(path.read_bytes()).hexdigest()}
            options[name] = models
        except (OSError, ValueError, KeyError, AttributeError) as error:
            unavailable[name] = str(error)
    return options, unavailable


def past_games(history, game, now):
    # Source records are date-granular. Freeze at the last complete calendar date.
    # Today's complete logs are conservatively excluded from future-matchup forecasts.
    cutoff = min(pd.Timestamp(game["date"]), pd.Timestamp(now.astimezone(CENTRAL).date()))
    return history.loc[history.game_date.lt(cutoff)]


def matchup_features(history, game, side, roster, now):
    day = pd.Timestamp(game["date"])
    if not upcoming([game], day.date(), day.date(), now):
        raise ValueError("This matchup is no longer eligible for a pregame forecast.")
    past = past_games(history, game, now)
    opponent = game["away" if side == "home" else "home"]["code"]
    known_ids = set(past.player_id)
    queries = pd.DataFrame([
        dict(game_id=game["game_id"], game_date=day, season=game.get("season", SEASON), player_id=player["player_id"],
             player_name=player["player"], team=game[side]["code"], opponent=opponent, home=int(side == "home"))
        for player in roster if player["player_id"] in known_ids
    ])
    if queries.empty:
        return queries, past
    features = engineer(past, queries)
    return features.loc[features.game_id.eq(game["game_id"])], past


def forecasts(features, bundles):
    if features.empty:
        return pd.DataFrame(columns=list(TARGETS))
    if features.game_date.min() <= max(bundle["selected_through"] for bundle in bundles.values()):
        raise ValueError("A forecast must be after the model selection period.")
    with threadpool_limits(limits=2):
        return pd.DataFrame({stat: bundle["model"].predict_proba(features[bundle["columns"]])[:, 1]
                             for stat, bundle in bundles.items()}, index=features.player_id)


def team_forecasts(history, game, side, roster, bundles, now):
    rows, past = matchup_features(history, game, side, roster, now)
    probs = forecasts(rows, bundles)
    summaries = []
    for player in roster:
        pid = player["player_id"]
        games = past.loc[past.player_id.eq(pid)]
        recent = games.tail(10)
        latest = games.game_date.max()
        stale = pd.notna(latest) and (pd.Timestamp(game["date"]) - latest).days > 14
        flag = "No NBA history" if games.empty else "Fewer than 5 appearances" if len(games) < 5 else ""
        if stale:
            flag = f"{flag}; Older history".strip("; ")
        summaries.append({"Player": player["player"], "NBA player ID": pid, "Team": game[side]["code"],
                          "Opponent": game["away" if side == "home" else "home"]["code"],
                          **{f"Recent {stat} avg": recent[stat].mean() for stat in TARGETS},
                          **{f"P({threshold}+ {stat})": probs.at[pid, stat] if pid in probs.index else None
                             for stat, threshold in TARGETS.items()},
                          "Latest game": latest, "Historical games": len(games), "History flag": flag})
    return pd.DataFrame(summaries)


def save_forecast(game, side, player, model_name, bundles, probabilities, cutoff, generated_at, now, path=HISTORY,
                  *, feature_snapshot=None):
    """Append a forecast only while the matchup remains pregame."""
    day = pd.Timestamp(game["date"]).date()
    generated_at = pd.Timestamp(generated_at)
    if (generated_at.tzinfo is None or pd.isna(generated_at) or generated_at > now
            or generated_at >= pd.Timestamp(game["tipoff"]) or not upcoming([game], day, day, now)):
        raise ValueError("Only predictions generated and saved before scheduled tipoff can be recorded.")
    data_day = pd.Timestamp(cutoff).date()
    if data_day >= min(day, generated_at.tz_convert(CENTRAL).date()):
        raise ValueError("The box-score cutoff is outside the allowed pregame history.")
    entry = dict(id=uuid4().hex, generated_at=generated_at.isoformat(), game_date=game["date"],
                 tipoff=game["tipoff"], game_id=game["game_id"], player_id=player["player_id"],
                 player=player["player"], team=game[side]["code"],
                 opponent=game["away" if side == "home" else "home"]["code"], model=model_name,
                 data_cutoff=data_day.isoformat(),
                 probabilities=probabilities, versions={stat: bundle["version"] for stat, bundle in bundles.items()})
    if feature_snapshot is not None:
        columns = sorted({column for bundle in bundles.values() for column in bundle["columns"]})
        if (len(feature_snapshot) != 1 or int(feature_snapshot.iloc[0].player_id) != player["player_id"]
                or str(feature_snapshot.iloc[0].game_id) != game["game_id"]):
            raise ValueError("The feature snapshot must describe the forecasted player")
        raw = feature_snapshot[columns].to_json(orient="records", double_precision=15)
        entry.update(prediction_cutoff_at=generated_at.isoformat(),
                     feature_schema="academic-1", feature_snapshot_id=hashlib.sha256(raw.encode()).hexdigest(),
                     feature_snapshot=json.loads(raw)[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS forecasts (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        connection.execute("INSERT INTO forecasts VALUES (?, ?)", (entry["id"], json.dumps(entry)))
    return entry["id"]


def saved_forecasts(history, path=HISTORY):
    if not path.exists():
        return pd.DataFrame()
    with sqlite3.connect(path) as connection:
        records = [json.loads(payload) for (payload,) in connection.execute("SELECT payload FROM forecasts")]
    actual = history.set_index(["game_id", "player_id"])
    result = []
    for row in records:
        key = (row["game_id"], row["player_id"])
        box = actual.loc[key] if key in actual.index else None
        result.append(dict(**{k: v for k, v in row.items() if k not in {"probabilities", "versions", "feature_snapshot"}},
                           **{f"p_{stat}": row["probabilities"][stat] for stat in TARGETS},
                           **{f"actual_{stat}": int(box[stat]) if box is not None else None for stat in TARGETS},
                           **{f"hit_{stat}": int(box[stat] >= threshold) if box is not None else None
                              for stat, threshold in TARGETS.items()},
                           model_version=json.dumps(row["versions"]),
                           outcome_status="Recorded appearance" if box is not None else "No verified appearance yet"))
    if not result:
        return pd.DataFrame()
    return pd.DataFrame(result).sort_values("generated_at", ascending=False)
