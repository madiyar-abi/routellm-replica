"""Test the early-exit router on GSM8K questions it has never seen, with every setting frozen.

k and both thresholds are read from data/create/results.json (chosen on the original 150 problems)
and are not tuned here.

    python3 -m cascade.fresh_test --build      # pick the new questions, no GPU
    python3 -m cascade.fresh_test --generate   # both models, one after the other; heavy, resumable
    python3 -m cascade.fresh_test              # score -> data/create/fresh_results.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .dataset import _gsm8k, load_problems
from .create_eval import KS, RESULTS_PATH, key
from .early_exit import (auroc_intervals, exit_costs, paired_bootstrap, prefix_scores,
                         random_routing_accuracy)
from .generate import load_cache, run
from .trace import load_traces
from .trace import run as run_trace

PROBLEMS = Path("data/create/fresh_problems.json")
GENERATIONS = Path("data/create/fresh_generations.jsonl")
TRACES = Path("data/create/fresh_token_entropy.jsonl")
RESULTS = Path("data/create/fresh_results.json")
N = 100


def pick_new(pool: list[dict], seen: set[str], n: int) -> list[dict]:
    return [p for p in pool if p["id"] not in seen][:n]


def gain_over_random(ok, weak_ok, strong_ok, cost, weak_cost, strong_cost, n=2000, seed=0) -> list[float]:
    """95% bootstrap interval for accuracy minus coin-flip routing at the same cost."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(ok), len(ok))
        norm = strong_cost[i].mean()
        out.append(ok[i].mean() - random_routing_accuracy(weak_ok[i], strong_ok[i], weak_cost[i].mean() / norm,
                                                          cost[i].mean() / norm))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def score(traces, weak_ok, strong_ok, weak_len, weak_params, strong_cost, settings: dict) -> dict:
    """Accuracy and cost of each frozen (k, threshold), next to coin-flip routing at the same cost."""
    weak_ok, strong_ok = np.asarray(weak_ok, bool), np.asarray(strong_ok, bool)
    norm = float(np.mean(strong_cost))
    share = float(weak_params * np.mean(weak_len) / norm)
    out, ok = {}, {}
    for name, (k, tau) in settings.items():
        s = prefix_scores(traces, k)
        esc = s >= tau
        keep, up = exit_costs(weak_len, weak_params, strong_cost, k)
        ok[name] = np.where(esc, strong_ok, weak_ok)
        each = np.where(esc, up, keep)
        cost = float(each.mean() / norm)
        out[name] = {"k": k, "threshold": tau, "accuracy": float(ok[name].mean()), "cost": cost,
                     "strong_share": float(esc.mean()), "auroc_weak_wrong": float(roc_auc_score(~weak_ok, s)),
                     "random_routing_acc_at_same_cost": random_routing_accuracy(weak_ok, strong_ok, share, cost),
                     "gain_over_random_95ci": gain_over_random(ok[name], weak_ok, strong_ok, each, keep,
                                                               np.asarray(strong_cost, float))}
    return {"n": len(weak_ok), "weak_acc": float(weak_ok.mean()), "strong_acc": float(strong_ok.mean()),
            "weak_cost_share": share, "routers": out,
            "early_minus_full_95ci": list(paired_bootstrap(ok["early"], ok["full"]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--generate", action="store_true")
    a = ap.parse_args()
    if a.build:
        fresh = pick_new(_gsm8k(N + 100, seed=1), {p["id"] for p in load_problems()}, N)
        PROBLEMS.write_text(json.dumps(fresh, indent=1))
        print(f"wrote {len(fresh)} new problems to {PROBLEMS}")
        return
    problems = load_problems(PROBLEMS)
    if a.generate:
        import torch
        for m in ("weak", "strong"):
            run(m, problems=problems, cache_path=GENERATIONS)
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        run_trace(problems, [r for r in load_cache(GENERATIONS) if r["model"] == "weak"], TRACES)

    rows = {(r["model"], r["id"]): r for r in load_cache(GENERATIONS)}
    traces, ids = load_traces(TRACES), [p["id"] for p in problems]
    missing = [i for i in ids if ("weak", i) not in rows or ("strong", i) not in rows or i not in traces]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(ids)} problems have no answers yet; run with --generate")
    weak, strong = [rows["weak", i] for i in ids], [rows["strong", i] for i in ids]
    c = json.loads(RESULTS_PATH.read_text())["comparison_at_0.5"]
    res = score([traces[i] for i in ids], [r["correct"] for r in weak], [r["correct"] for r in strong],
                np.array([r["gen_tokens"] for r in weak]), weak[0]["params_b"],
                np.array([r["params_b"] * r["gen_tokens"] for r in strong]),
                {"early": (c["early_k"], c["early"]["threshold"]), "full": (None, c["full"]["threshold"])})
    y, tr = [int(not r["correct"]) for r in weak], [traces[i] for i in ids]
    full = prefix_scores(tr, None)
    res["auroc_by_k"] = {key(k): {"auroc": float(roc_auc_score(y, prefix_scores(tr, k))),
                                  **auroc_intervals(y, prefix_scores(tr, k), full)} for k in KS}
    RESULTS.write_text(json.dumps(res, indent=1, allow_nan=False))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
