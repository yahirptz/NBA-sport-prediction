"""Estimator families and training-only preprocessing."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.feature_engineering import CATEGORIES

GRIDS = {
    "logistic": (LogisticRegression, [{"C": 1.0}, {"C": .1}]),
    "tree": (DecisionTreeClassifier, [{"max_depth": 5, "min_samples_leaf": 100},
                                       {"max_depth": 9, "min_samples_leaf": 80}]),
    "forest": (RandomForestClassifier, [{"n_estimators": 50, "max_depth": 9, "min_samples_leaf": 30, "n_jobs": 2},
                                        {"n_estimators": 65, "max_depth": 13, "min_samples_leaf": 20, "n_jobs": 2}]),
    "boosting": (HistGradientBoostingClassifier,
                 [{"max_iter": 100, "learning_rate": .075, "max_leaf_nodes": 15, "early_stopping": False},
                  {"max_iter": 150, "learning_rate": .05, "max_leaf_nodes": 23, "early_stopping": False}]),
    "mlp": (MLPClassifier, [{"hidden_layer_sizes": (24,), "alpha": .01, "max_iter": 120, "tol": .0005},
                            {"hidden_layer_sizes": (32, 12), "alpha": .05, "max_iter": 120, "tol": .0005}]),
}


def pipeline(name, params, columns):
    categories = [col for col in columns if col in CATEGORIES]
    numeric = [col for col in columns if col not in categories]
    steps = [SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)]
    if name in {"logistic", "mlp"}:
        steps.append(StandardScaler())
    transforms = [("numeric", make_pipeline(*steps), numeric)]
    if categories:
        transforms.append(("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories))
    estimator = GRIDS[name][0](random_state=42, **params)
    return make_pipeline(ColumnTransformer(transforms), estimator)
