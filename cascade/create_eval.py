"""Stage 4 Create: how early does the weak model's entropy predict its mistakes?

Reads the Iterate generations and the per-token traces, writes data/create/results.json.

    python3 -m cascade.create_eval
"""
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .early_exit import (auroc_intervals, cv_over_splits, early_curve, exit_costs, handoff_wait,
                         mean_latency, paired_bootstrap, prefix_scores, random_routing_accuracy,
                         window_scores)
from .generate import load_cache
from .trace import load_traces

RESULTS_PATH = Path("data/create/results.json")
KS = (8, 16, 32, 64, 128, None)
BUDGETS = (0.25, 0.5, 0.75)


def key(k) -> str:
    return "full" if k is None else str(k)


def _json_safe(x):
    """Infinite thresholds (always / never escalate) become "inf" strings: bare Infinity is not JSON."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None if math.isnan(x) else str(x)
    return x


def _best_under(points, budget):
    ok = [p for p in points if p["cost"] <= budget + 1e-9]
    return max(ok, key=lambda p: (p["accuracy"], -p["cost"])) if ok else None


def load_inputs():
    rows = {(r["model"], r["id"]): r for r in load_cache()}
    traces = load_traces()
    ids = sorted(i for (m, i) in rows if m == "weak" and ("strong", i) in rows and i in traces)
    weak = [rows[("weak", i)] for i in ids]
    strong = [rows[("strong", i)] for i in ids]
    return {
        "ids": ids,
        "category": np.array([r["category"] for r in weak]),
        "traces": [traces[i] for i in ids],
        "weak_ok": np.array([r["correct"] for r in weak]),
        "strong_ok": np.array([r["correct"] for r in strong]),
        "weak_len": np.array([r["gen_tokens"] for r in weak]),
        "weak_params": float(weak[0]["params_b"]),
        "strong_cost": np.array([r["params_b"] * r["gen_tokens"] for r in strong], float),
        "ent_mean_cached": np.array([r["ent_mean"] for r in weak]),
        "weak_latency": np.array([r["latency_s"] for r in weak], float),
        "strong_latency": np.array([r["latency_s"] for r in strong], float),
    }


def main() -> dict:
    d = load_inputs()
    traces, weak_ok, strong_ok = d["traces"], d["weak_ok"], d["strong_ok"]
    weak_len, wp, strong_cost = d["weak_len"], d["weak_params"], d["strong_cost"]
    y = (~weak_ok).astype(int)
    scores = {k: prefix_scores(traces, k) for k in KS}
    curves = {k: early_curve(scores[k], weak_ok, strong_ok, weak_len, wp, strong_cost, k) for k in KS}
    full_target = _best_under(curves[None], 0.5)["accuracy"]

    def with_latency(p, k):
        """Copy of a curve point with the mean seconds to answer at its threshold."""
        if p is None:
            return None
        return {**p, "latency_s": mean_latency(scores[k], p["threshold"], d["weak_latency"], weak_len,
                                               d["strong_latency"], k),
                "handoff_wait_s": handoff_wait(scores[k], p["threshold"], d["weak_latency"], weak_len, k)}

    def answers_ok(k, threshold):
        return np.where(scores[k] >= threshold, strong_ok, weak_ok)

    def cv(scores_by_k, budget):
        return cv_over_splits(scores_by_k, weak_ok, strong_ok, weak_len, wp, strong_cost, budget=budget)

    weak_share = float((wp * weak_len).mean() / strong_cost.mean())
    per_k = {}
    for k in KS:
        _, esc_cost = exit_costs(weak_len, wp, strong_cost, k)
        read = weak_len if k is None else np.minimum(weak_len, k)
        match = [p for p in curves[k] if p["accuracy"] >= full_target - 1e-9]
        per_k[key(k)] = {
            "auroc_weak_wrong": float(roc_auc_score(y, scores[k])),
            "mean_weak_tokens_read_if_escalated": float(read.mean()),
            "share_answers_shorter_than_k": float((weak_len <= (k or 0)).mean()) if k else 1.0,
            "best_at_budget": {str(b): with_latency(_best_under(curves[k], b), k) for b in BUDGETS},
            **auroc_intervals(y, scores[k], scores[None]),
            "auroc_by_category": {c: float(roc_auc_score(y[d["category"] == c], scores[k][d["category"] == c]))
                                  for c in sorted(set(d["category"].tolist()))},
            "cv_at_budget": {str(b): cv({k: scores[k]}, b) for b in BUDGETS},
            "cheapest_matching_full_cascade_at_0.5":
                with_latency(min(match, key=lambda p: p["cost"]), k) if match else None,
            "curve": curves[k],
        }

    auto = {str(b): cv(scores, b) for b in BUDGETS}
    skip = {}
    for a, b in ((16, 32), (16, 64)):  # exploratory: leave out the tokens that restate the question
        s = window_scores(traces, a, b)
        skip[f"{a}-{b}"] = {"auroc_weak_wrong": float(roc_auc_score(y, s)),
                            "cv_at_budget": {str(q): cv({b: s}, q) for q in BUDGETS}}

    demo = max(((k, p) for k in KS for p in curves[k] if p["cost"] <= 0.5 + 1e-9),
               key=lambda kp: (kp[1]["accuracy"], -kp[1]["cost"], -(kp[0] or 10**9)))
    diffs = np.abs(scores[None] - d["ent_mean_cached"])
    full_pt = _best_under(curves[None], 0.5)
    lo, hi = paired_bootstrap(answers_ok(demo[0], demo[1]["threshold"]),
                              answers_ok(None, full_pt["threshold"]))
    comparison = {"budget": 0.5, "early_k": demo[0], "early": with_latency(demo[1], demo[0]),
                  "full": with_latency(full_pt, None),
                  "accuracy_diff": demo[1]["accuracy"] - full_pt["accuracy"],
                  "accuracy_diff_95ci": [lo, hi]}

    buckets = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128)]
    by_position = {f"{lo}-{hi}": {
        name: float(np.mean([np.mean(t[lo:hi]) for t, o in zip(traces, weak_ok) if o == want and len(t) > lo]))
        for name, want in (("wrong", False), ("right", True))} for lo, hi in buckets}

    results = {
        "n": len(d["ids"]),
        "weak_answer_tokens": {"mean": float(weak_len.mean()), "median": float(np.median(weak_len))},
        "entropy_by_position": by_position,
        "trace_check": {"within_0.02": int((diffs < 0.02).sum()), "max_abs_diff": float(diffs.max())},
        "reference": {"weak_acc": float(weak_ok.mean()), "strong_acc": float(strong_ok.mean()),
                      "oracle_acc": float((weak_ok | strong_ok).mean()),
                      "weak_cost_share": weak_share,
                      "random_routing_acc": {str(b): random_routing_accuracy(weak_ok, strong_ok, weak_share, b)
                                             for b in BUDGETS},
                      "weak_latency_s": float(d["weak_latency"].mean()),
                      "strong_latency_s": float(d["strong_latency"].mean()),
                      "full_cascade_best_acc_at_0.5": full_target},
        "ks": [key(k) for k in KS],
        "per_k": per_k,
        "auto_k_cv_at_budget": auto,
        "skip_restating_tokens": skip,
        "comparison_at_0.5": comparison,
        "demo_default": {"k": demo[0], "threshold": demo[1]["threshold"],
                         **{f: with_latency(demo[1], demo[0])[f] for f in ("accuracy", "cost", "latency_s")}},
        "per_problem": [{"id": i, "weak_ok": bool(weak_ok[n]), "strong_ok": bool(strong_ok[n]),
                         "weak_len": int(weak_len[n]),
                         **{f"prefix_{key(k)}": float(scores[k][n]) for k in KS}}
                        for n, i in enumerate(d["ids"])],
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(_json_safe(results), indent=1, allow_nan=False))
    return results


if __name__ == "__main__":
    r = main()
    print(f"n={r['n']} trace_check={r['trace_check']} full_cascade@0.5={r['reference']['full_cascade_best_acc_at_0.5']:.3f}")
    for k, v in r["per_k"].items():
        b, c, m = v["best_at_budget"]["0.5"], v["cv_at_budget"]["0.5"], v["cheapest_matching_full_cascade_at_0.5"]
        print(f"k={k:>4}  AUROC={v['auroc_weak_wrong']:.3f}  in-sample@0.5 acc={b['accuracy']:.3f} "
              f"cost={b['cost']:.3f} lat={b['latency_s']:.1f}s  CV@0.5 acc={c['accuracy']:.3f} cost={c['cost']:.3f}  "
              f"match-full cost={m['cost']:.3f} lat={m['latency_s']:.1f}s" if m else "")
    for b, v in r["auto_k_cv_at_budget"].items():
        print(f"auto-k CV@{b}: acc={v['accuracy']:.3f} cost={v['cost']:.3f} ks={v['k_picked']}")
    print("demo_default", r["demo_default"])
    c = r["comparison_at_0.5"]
    print(f"k={c['early_k']} vs full @0.5: acc {c['early']['accuracy']:.3f} vs {c['full']['accuracy']:.3f} "
          f"(diff {c['accuracy_diff']:+.3f}, 95% CI {c['accuracy_diff_95ci'][0]:+.3f}..{c['accuracy_diff_95ci'][1]:+.3f}); "
          f"latency {c['early']['latency_s']:.1f}s vs {c['full']['latency_s']:.1f}s; "
          f"handoff wait {c['early']['handoff_wait_s']:.2f}s vs {c['full']['handoff_wait_s']:.2f}s; "
          f"escalated {c['early']['strong_share']:.2f} vs {c['full']['strong_share']:.2f}")
