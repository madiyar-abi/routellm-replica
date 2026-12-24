"""Early-exit entropy cascade, simulated on cached answers.

The weak model starts answering. After k tokens the router looks at the mean entropy of those k
tokens: if it is >= threshold, the weak model is stopped and the question goes to the strong model;
otherwise the weak model finishes and its answer is used. k=None reads the whole answer first,
which is exactly the Iterate entropy cascade.

Cost is params x generated tokens, normalized so that always-strong = 1.0 (as in routers.curve).
"""
import math

import numpy as np
from sklearn.metrics import roc_auc_score

from .routers import fold_ids


def prefix_scores(traces, k):
    """Mean entropy over the first k tokens of each answer (all tokens if k is None or k >= T)."""
    return np.array([float(np.mean(t[:k] if k else t)) for t in traces])


def exit_costs(weak_len, weak_params: float, strong_cost, k):
    """(cost if the weak answer is kept, cost if escalated after k tokens), unnormalized."""
    weak_len = np.asarray(weak_len, float)
    strong_cost = np.asarray(strong_cost, float)
    read = weak_len if k is None else np.minimum(weak_len, k)
    return weak_params * weak_len, weak_params * read + strong_cost


def _thresholds(scores):
    return [-math.inf, *sorted(set(np.asarray(scores, float).tolist())), math.inf]


def _point(scores, t, weak_ok, strong_ok, keep, esc_cost, norm):
    esc = scores >= t
    return {"threshold": t, "strong_share": float(esc.mean()),
            "accuracy": float(np.where(esc, strong_ok, weak_ok).mean()),
            "cost": float(np.where(esc, esc_cost, keep).mean() / norm)}


def early_curve(scores, weak_ok, strong_ok, weak_len, weak_params, strong_cost, k) -> list[dict]:
    """Accuracy and normalized cost at every distinct threshold for a fixed k."""
    scores = np.asarray(scores, float)
    weak_ok, strong_ok = np.asarray(weak_ok, bool), np.asarray(strong_ok, bool)
    keep, esc_cost = exit_costs(weak_len, weak_params, strong_cost, k)
    norm = np.asarray(strong_cost, float).mean()
    return [_point(scores, t, weak_ok, strong_ok, keep, esc_cost, norm) for t in _thresholds(scores)]


def cv_at_budget(scores_by_k: dict, weak_ok, strong_ok, weak_len, weak_params, strong_cost,
                 budget: float, folds: int = 5, seed: int = 0) -> dict:
    """Cross-validated early exit: pick (k, threshold) on training folds, score on the held-out fold.

    On each training split the pair with the highest accuracy whose cost <= budget wins (ties: lower
    cost, then smaller k). If nothing fits, the router never escalates. Totals are over all problems.
    """
    weak_ok, strong_ok = np.asarray(weak_ok, bool), np.asarray(strong_ok, bool)
    norm = np.asarray(strong_cost, float).mean()
    costs = {k: exit_costs(weak_len, weak_params, strong_cost, k) for k in scores_by_k}
    ids = fold_ids(len(weak_ok), folds, seed)
    esc_all = np.zeros(len(weak_ok), bool)
    k_used = np.empty(len(weak_ok), dtype=object)
    chosen = []
    first_k = next(iter(scores_by_k))
    for f in range(folds):
        tr, te = ids != f, ids == f
        best = None  # (accuracy, -cost, -k_rank, k, threshold)
        for rank, (k, s) in enumerate(scores_by_k.items()):
            s = np.asarray(s, float)
            keep, esc_cost = costs[k]
            for t in _thresholds(s[tr]):
                p = _point(s[tr], t, weak_ok[tr], strong_ok[tr], keep[tr], esc_cost[tr], norm)
                if p["cost"] <= budget + 1e-9:
                    key = (p["accuracy"], -p["cost"], -rank, k, t)
                    if best is None or key[:3] > best[:3]:
                        best = key
        k, t = (best[3], best[4]) if best else (first_k, math.inf)
        esc_all[te] = np.asarray(scores_by_k[k], float)[te] >= t
        k_used[te] = [k] * int(te.sum())
        chosen.append({"fold": f, "k": k, "threshold": t})

    cost = np.empty(len(weak_ok))
    for i, k in enumerate(k_used):
        keep, esc_cost = costs[k]
        cost[i] = esc_cost[i] if esc_all[i] else keep[i]
    return {"accuracy": float(np.where(esc_all, strong_ok, weak_ok).mean()),
            "cost": float(cost.mean() / norm), "strong_share": float(esc_all.mean()),
            "chosen": chosen}


def mean_latency(scores, threshold, weak_latency, weak_len, strong_latency, k) -> float:
    """Mean seconds to a final answer: the weak model's time for the tokens it wrote, plus the
    strong model's time when the question is escalated. Weak time per token is taken per problem
    from the measured generation (latency / tokens)."""
    weak_latency, weak_len = np.asarray(weak_latency, float), np.asarray(weak_len, float)
    read = weak_len if k is None else np.minimum(weak_len, k)
    esc = np.asarray(scores, float) >= threshold
    t = np.where(esc, weak_latency * read / weak_len + np.asarray(strong_latency, float), weak_latency)
    return float(t.mean())


def handoff_wait(scores, threshold, weak_latency, weak_len, k) -> float:
    """Mean seconds an escalated question spends in the weak model before the strong one starts."""
    weak_latency, weak_len = np.asarray(weak_latency, float), np.asarray(weak_len, float)
    esc = np.asarray(scores, float) >= threshold
    if not esc.any():
        return float("nan")
    read = weak_len if k is None else np.minimum(weak_len, k)
    return float((weak_latency * read / weak_len)[esc].mean())


def paired_bootstrap(a_ok, b_ok, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for accuracy(a) - accuracy(b) when both routers answer the same problems."""
    diff = np.asarray(a_ok, float) - np.asarray(b_ok, float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cv_over_splits(scores_by_k: dict, *args, budget: float, seeds: int = 20) -> dict:
    """cv_at_budget averaged over several random fold assignments, with the range of accuracies.
    One split of 150 problems moves the result by a point or two, so a single split is not reported."""
    runs = [cv_at_budget(scores_by_k, *args, budget=budget, seed=s) for s in range(seeds)]
    acc = [r["accuracy"] for r in runs]
    picks = [c["k"] for r in runs for c in r["chosen"]]
    return {"accuracy": float(np.mean(acc)), "accuracy_min": min(acc), "accuracy_max": max(acc),
            "cost": float(np.mean([r["cost"] for r in runs])),
            "strong_share": float(np.mean([r["strong_share"] for r in runs])), "splits": seeds,
            "k_picked": {("full" if k is None else str(k)): picks.count(k) for k in scores_by_k}}


def random_routing_accuracy(weak_ok, strong_ok, weak_cost_share: float, budget: float) -> float:
    """Expected accuracy when a coin flip decides who answers (no cascade), at exactly this budget."""
    q = min(1.0, max(0.0, (budget - weak_cost_share) / (1 - weak_cost_share)))
    w, s = float(np.mean(weak_ok)), float(np.mean(strong_ok))
    return w + q * (s - w)


def auroc_intervals(y, scores, reference, n: int = 2000, seed: int = 0) -> dict:
    """95% bootstrap intervals for AUROC(scores) and for AUROC(scores) - AUROC(reference)."""
    y, scores, reference = np.asarray(y), np.asarray(scores), np.asarray(reference)
    rng = np.random.default_rng(seed)
    a, d = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        a.append(roc_auc_score(y[i], scores[i]))
        d.append(a[-1] - roc_auc_score(y[i], reference[i]))
    pct = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    return {"auroc_95ci": pct(a), "diff_vs_full_95ci": pct(d)}


def window_scores(traces, a: int, b: int):
    """Mean entropy over tokens a..b, skipping the first a (whole answer if it is shorter than that)."""
    return np.array([float(np.mean(t[a:b] if len(t) > a else t)) for t in traces])
