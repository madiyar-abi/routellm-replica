"""Routing policies evaluated over cached generations.

A score per problem says how likely the weak model is to be wrong; a problem is sent to the
strong model when score >= threshold. In a cascade the weak model always runs first, so its
cost is always paid.
"""
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def curve(scores, weak_ok, strong_ok, weak_cost, strong_cost, cascade: bool) -> list[dict]:
    """Accuracy and cost (normalized so always-strong = 1.0) at every distinct threshold."""
    scores = np.asarray(scores, dtype=float)
    weak_ok, strong_ok = np.asarray(weak_ok, bool), np.asarray(strong_ok, bool)
    weak_cost, strong_cost = np.asarray(weak_cost, float), np.asarray(strong_cost, float)
    norm = strong_cost.mean()
    points = []
    for t in [-math.inf, *sorted(set(scores.tolist())), math.inf]:
        esc = scores >= t
        acc = np.where(esc, strong_ok, weak_ok).mean()
        cost = (weak_cost + esc * strong_cost) if cascade else np.where(esc, strong_cost, weak_cost)
        points.append({"threshold": t, "strong_share": float(esc.mean()),
                       "accuracy": float(acc), "cost": float(cost.mean() / norm)})
    return points


def fold_ids(n: int, folds: int = 5, seed: int = 0) -> np.ndarray:
    ids = np.empty(n, dtype=int)
    for k, (_, test) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(np.arange(n))):
        ids[test] = k
    return ids


def cv_scores(X, y, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold P(y=1) from a standardized logistic regression."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    ids = fold_ids(len(y), folds, seed)
    out = np.empty(len(y))
    for k in range(folds):
        train, test = ids != k, ids == k
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        model.fit(X[train], y[train])
        out[test] = model.predict_proba(X[test])[:, 1]
    return out
