"""Run controlled validation experiments, then evaluate the frozen models."""
import json

import joblib
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from src.baseline import baselines
from src.evaluate import bootstrap, errors, reliability, score
from src.feature_engineering import GROUPS, WINDOWS, feature_names
from src.preprocess import TARGETS, splits
from src.train_models import GRIDS, pipeline


def train(data, results, models, fast):
    train_rows, validation, _ = splits(data)
    if fast:
        train_rows = train_rows.sample(n=min(10000, len(train_rows)), random_state=42)
    models.mkdir(parents=True, exist_ok=True)
    tables = results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    all_rows, windows, groups, importance, choices = [], [], [], [], {}
    with threadpool_limits(limits=2):
        for stat in TARGETS:
            target = f"target_{stat}"
            y_val = validation[target].to_numpy()
            fitted = {}

            def fit(name, params, window, group):
                columns = feature_names(stat, window, group)
                model = pipeline(name, params, columns).fit(train_rows[columns], train_rows[target])
                p = model.predict_proba(validation[columns])[:, 1]
                row = dict(target=stat, model=name, window=window, group=group,
                           params=json.dumps(params), **score(y_val, p >= .5, p))
                print(f"Validation {stat} {name} {window}/{group} {params} AUC={row['roc_auc']:.4f}", flush=True)
                return row, model, columns

            for name, (_, candidates) in GRIDS.items():
                runs = [fit(name, params, 10, "context") for params in candidates[:1 if fast else None]]
                all_rows.extend(row for row, _, _ in runs)
                fitted[name] = max(runs, key=lambda item: (item[0]["roc_auc"], -item[0]["brier"]))
            anchor_name = max(fitted, key=lambda name: (fitted[name][0]["roc_auc"], -fitted[name][0]["brier"]))
            anchor = fitted[anchor_name]
            params = json.loads(anchor[0]["params"])
            cache = {(10, "context"): anchor}
            for window, group in [(w, "context") for w in WINDOWS] + [(10, g) for g in GROUPS]:
                if (window, group) not in cache:
                    cache[window, group] = fit(anchor_name, params, window, group)
            windows.extend(cache[w, "context"][0] for w in WINDOWS)
            groups.extend(cache[10, g][0] for g in GROUPS)
            winner = max(cache.values(), key=lambda item: (item[0]["roc_auc"], -item[0]["brier"]))
            for name, (row, model, columns) in {**fitted, "selected": winner}.items():
                path = models / f"{stat}_{name}.joblib"
                joblib.dump(dict(model=model, columns=columns, configuration=row,
                                 trained_through=train_rows.game_date.max(),
                                 selected_through=validation.game_date.max()), path.with_suffix(".tmp"), compress=3)
                path.with_suffix(".tmp").replace(path)
            row, best, columns = winner
            choices[stat] = row
            sample = validation.sample(min(len(validation), 1200 if fast else 4000), random_state=42)
            perm = permutation_importance(best, sample[columns], sample[target], scoring="roc_auc",
                                          n_repeats=3 if fast else 5, random_state=42)
            importance.extend(dict(target=stat, feature=column, auc_drop=mean, repeat_sd=sd, n=len(sample))
                              for column, mean, sd in zip(columns, perm.importances_mean, perm.importances_std))
            for name, (labels, p) in baselines(train_rows, validation, stat).items():
                all_rows.append(dict(target=stat, model=name, **score(y_val, labels, p)))
    for name, records in [("validation_results", all_rows), ("lookback_comparison", windows),
                          ("feature_comparison", groups), ("feature_importance", importance)]:
        pd.DataFrame(records).to_csv(tables / f"{name}.csv", index=False)
    (models / "metadata.json").write_text(json.dumps(dict(mode="fast" if fast else "full",
        sklearn=sklearn.__version__, train_rows=len(train_rows), selection_metric="roc_auc",
        selected=choices), indent=2, default=lambda obj: obj.item() if hasattr(obj, "item") else str(obj)))


def evaluate(data, results, models, fast):
    train_rows, _, test = splits(data)
    if fast:
        train_rows = train_rows.sample(n=min(10000, len(train_rows)), random_state=42)
    tables = results / "tables"
    destination = results / "predictions"
    destination.mkdir(parents=True, exist_ok=True)
    records, cal, conf, boots, error_rows = [], [], [], [], []
    with threadpool_limits(limits=2):
        for stat in TARGETS:
            y = test[f"target_{stat}"].to_numpy()
            output = test[["player_id", "game_id", "game_date"]].assign(outcome=y)
            estimates = baselines(train_rows, test, stat)
            for name in [*GRIDS, "selected"]:
                bundle = joblib.load(models / f"{stat}_{name}.joblib")
                p = bundle["model"].predict_proba(test[bundle["columns"]])[:, 1]
                estimates[name] = (p >= .5, p)
            for name, (labels, p) in estimates.items():
                row = dict(target=stat, model=name, **score(y, labels, p))
                records.append(row)
                output[f"{name}_label"] = labels
                if p is not None:
                    output[name] = p
                if name in {"selected", "historical_hit_rate"}:
                    a, b = reliability(y, p)
                    cal.append(a.assign(target=stat, model=name))
                    conf.append(b.assign(target=stat, model=name))
                print(f"Test {stat} {name}: accuracy={row['accuracy']:.4f}, F1={row['f1']:.4f}", flush=True)
            p = estimates["selected"][1]
            boots.extend(dict(target=stat, **row) for row in bootstrap(
                test.game_date.to_numpy(), y, p, estimates["historical_hit_rate"][1], 300 if fast else 1500))
            error_rows.extend(errors(test, y, p, stat))
            output.to_parquet(destination / f"{stat}.parquet", index=False)
    for name, frame in dict(test_results=pd.DataFrame(records), calibration_results=pd.concat(cal),
                           confidence_results=pd.concat(conf), bootstrap_results=pd.DataFrame(boots),
                           error_analysis=pd.DataFrame(error_rows)).items():
        frame.to_csv(tables / f"{name}.csv", index=False)
