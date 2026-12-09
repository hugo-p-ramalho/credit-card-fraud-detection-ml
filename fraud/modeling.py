"""Fold-local preprocessing, model selection and alert policy."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from fraud.data import FEATURES, SEED


class WeightedXGBClassifier(XGBClassifier):
    """Compute the negative-to-positive ratio from each fit's labels."""

    def __init__(self, *, balance=False, **kwargs):
        self.balance = balance
        super().__init__(**kwargs)

    def get_xgb_params(self):
        params = super().get_xgb_params()
        params.pop("balance", None)
        return params

    def fit(self, X, y, **kwargs):
        weight = float((y == 0).sum() / (y == 1).sum()) if self.balance else 1.0
        self.set_params(scale_pos_weight=weight)
        return super().fit(X, y, **kwargs)


def pipeline(estimator):
    columns = ColumnTransformer(
        [
            ("continuous", SimpleImputer(strategy="median"), FEATURES[:-1]),
            ("amount", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log", FunctionTransformer(np.log1p)),
            ]), ["Amount"]),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("features", columns),
        ("scale", StandardScaler()),
        ("model", estimator),
    ])


def train_candidates(X, y, jobs=2):
    models = {
        "Dummy": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=500, random_state=SEED),
            {"model__C": [0.1, 1.0], "model__class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=48, max_samples=0.5, n_jobs=1, random_state=SEED),
            {"model__max_depth": [10, 16], "model__class_weight": [None, "balanced"]},
        ),
        "XGBoost": (
            WeightedXGBClassifier(
                n_estimators=160, learning_rate=0.12, tree_method="hist",
                eval_metric="logloss", n_jobs=1, random_state=SEED,
            ),
            {"model__max_depth": [3, 5], "model__balance": [False, True]},
        ),
    }
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    searches = {}
    for name, (estimator, grid) in models.items():
        print(f"Fitting {name}", flush=True)
        search = GridSearchCV(
            pipeline(estimator), grid, scoring="average_precision",
            cv=folds, n_jobs=jobs, error_score="raise",
        )
        searches[name] = search.fit(X, y)
    return searches


def metrics(y, scores, threshold):
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "alerts_per_1000": float(1000 * (tp + fp) / len(y)),
    }


def choose_threshold(y, scores, minimum_precision=0.50):
    """Maximize recall subject to precision; fall back to maximum F1."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    precision, recall = precision[:-1], recall[:-1]
    feasible = np.flatnonzero(precision >= minimum_precision)
    if feasible.size:
        best = max(feasible, key=lambda i: (recall[i], precision[i], thresholds[i]))
        return float(thresholds[best]), "maximum recall at validation precision ≥ 0.50"
    f1 = 2 * precision * recall / np.maximum(precision + recall, np.finfo(float).eps)
    best = max(range(len(thresholds)), key=lambda i: (f1[i], recall[i], thresholds[i]))
    return float(thresholds[best]), "maximum validation F1 (precision constraint infeasible)"
