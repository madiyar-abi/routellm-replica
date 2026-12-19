import math

import numpy as np

from cascade.early_exit import cv_at_budget, early_curve, exit_costs, prefix_scores
from cascade.routers import curve


def _data(n=40, seed=1):
    rng = np.random.default_rng(seed)
    weak_ok = rng.random(n) < 0.5
    strong_ok = rng.random(n) < 0.85
    weak_len = rng.integers(5, 300, n)
    strong_cost = rng.integers(50, 500, n) * 3.0
    traces = [rng.random(t).tolist() for t in weak_len]
    return traces, weak_ok, strong_ok, weak_len, strong_cost


def test_prefix_uses_all_tokens_when_k_exceeds_length():
    assert prefix_scores([[1.0, 3.0]], 8)[0] == 2.0
    assert prefix_scores([[1.0, 3.0, 5.0]], 2)[0] == 2.0
    assert prefix_scores([[1.0, 3.0, 5.0]], None)[0] == 3.0


def test_exit_costs_cap_weak_tokens_at_k():
    keep, esc = exit_costs(np.array([4, 100]), 0.5, np.array([10.0, 10.0]), 8)
    assert keep.tolist() == [2.0, 50.0]
    assert esc.tolist() == [12.0, 14.0]


def test_full_k_matches_iterate_cascade_curve():
    traces, weak_ok, strong_ok, weak_len, strong_cost = _data()
    s = prefix_scores(traces, None)
    ours = early_curve(s, weak_ok, strong_ok, weak_len, 0.5, strong_cost, None)
    ref = curve(s, weak_ok, strong_ok, 0.5 * weak_len, strong_cost, cascade=True)
    assert len(ours) == len(ref)
    for a, b in zip(ours, ref):
        assert a["threshold"] == b["threshold"]
        assert math.isclose(a["accuracy"], b["accuracy"]) and math.isclose(a["cost"], b["cost"])


def test_early_exit_is_never_more_expensive_than_full_cascade():
    traces, weak_ok, strong_ok, weak_len, strong_cost = _data()
    s = prefix_scores(traces, 16)
    early = early_curve(s, weak_ok, strong_ok, weak_len, 0.5, strong_cost, 16)
    late = early_curve(s, weak_ok, strong_ok, weak_len, 0.5, strong_cost, None)
    assert all(e["cost"] <= l["cost"] + 1e-12 for e, l in zip(early, late))


def test_cv_falls_back_to_always_weak_when_budget_infeasible():
    traces, weak_ok, strong_ok, weak_len, strong_cost = _data()
    out = cv_at_budget({8: prefix_scores(traces, 8)}, weak_ok, strong_ok, weak_len, 0.5,
                       strong_cost, budget=0.0)
    assert out["strong_share"] == 0.0
    assert math.isclose(out["accuracy"], weak_ok.mean())
    assert all(c["threshold"] == math.inf for c in out["chosen"])


def test_cv_picks_from_all_ks_and_reports_every_fold():
    traces, weak_ok, strong_ok, weak_len, strong_cost = _data()
    ks = {k: prefix_scores(traces, k) for k in (8, None)}
    out = cv_at_budget(ks, weak_ok, strong_ok, weak_len, 0.5, strong_cost, budget=0.6)
    assert [c["fold"] for c in out["chosen"]] == list(range(5))
    assert all(c["k"] in (8, None) for c in out["chosen"])
    assert 0.0 <= out["accuracy"] <= 1.0
