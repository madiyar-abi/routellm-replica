import math

import numpy as np

from cascade.routers import curve, cv_scores, fold_ids

SCORES = np.array([0.1, 0.9, 0.5, 0.3])
WEAK_OK = np.array([1, 0, 1, 0], dtype=bool)
STRONG_OK = np.array([1, 1, 1, 0], dtype=bool)
WEAK_COST = np.array([1.0, 1.0, 1.0, 1.0])
STRONG_COST = np.array([6.0, 6.0, 6.0, 6.0])


def _at(points, t):
    return next(p for p in points if p["threshold"] == t)


def test_extremes_cascade():
    pts = curve(SCORES, WEAK_OK, STRONG_OK, WEAK_COST, STRONG_COST, cascade=True)
    none = _at(pts, math.inf)
    assert none["accuracy"] == 0.5 and none["strong_share"] == 0.0
    assert math.isclose(none["cost"], 1 / 6)
    everything = _at(pts, -math.inf)
    assert everything["accuracy"] == 0.75
    assert math.isclose(everything["cost"], 7 / 6)


def test_extremes_direct_routing():
    pts = curve(SCORES, WEAK_OK, STRONG_OK, WEAK_COST, STRONG_COST, cascade=False)
    assert math.isclose(_at(pts, -math.inf)["cost"], 1.0)
    assert math.isclose(_at(pts, math.inf)["cost"], 1 / 6)


def test_cascade_never_cheaper_than_weak():
    pts = curve(SCORES, WEAK_OK, STRONG_OK, WEAK_COST, STRONG_COST, cascade=True)
    assert all(p["cost"] >= 1 / 6 - 1e-12 for p in pts)


def test_threshold_escalates_scores_at_or_above():
    pts = curve(SCORES, WEAK_OK, STRONG_OK, WEAK_COST, STRONG_COST, cascade=False)
    assert _at(pts, 0.9)["strong_share"] == 0.25 and _at(pts, 0.9)["accuracy"] == 0.75


def test_cv_scores_are_out_of_fold():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = (X[:, 0] + rng.normal(scale=0.5, size=60) > 0).astype(int)
    base = cv_scores(X, y, folds=5, seed=0)
    folds = fold_ids(len(y), folds=5, seed=0)
    y2 = y.copy()
    y2[folds == 0] = 1 - y2[folds == 0]
    flipped = cv_scores(X, y2, folds=5, seed=0)
    assert np.allclose(base[folds == 0], flipped[folds == 0])
    assert base.shape == (60,) and np.all((base >= 0) & (base <= 1))
