"""Compare four routers on the cached generations and write data/iterate/results.json.

    python3 -m cascade.evaluate
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from router import PromptEncoder, RouteLLM

from .dataset import load_problems
from .generate import load_cache
from .routers import curve, cv_scores

RESULTS_PATH = Path("data/iterate/results.json")
BUDGETS = (0.25, 0.5, 0.75)


def _best_under(points: list[dict], budget: float) -> dict:
    ok = [p for p in points if p["cost"] <= budget + 1e-9]
    return max(ok, key=lambda p: (p["accuracy"], -p["cost"])) if ok else None


def main() -> dict:
    problems = {p["id"]: p for p in load_problems()}
    rows = {(r["model"], r["id"]): r for r in load_cache()}
    ids = [i for i in problems if ("weak", i) in rows and ("strong", i) in rows]
    weak = [rows[("weak", i)] for i in ids]
    strong = [rows[("strong", i)] for i in ids]
    prompts = [problems[i]["prompt"] for i in ids]
    cats = np.array([problems[i]["category"] for i in ids])

    weak_ok = np.array([r["correct"] for r in weak])
    strong_ok = np.array([r["correct"] for r in strong])
    weak_cost = np.array([r["params_b"] * r["gen_tokens"] for r in weak])
    strong_cost = np.array([r["params_b"] * r["gen_tokens"] for r in strong])
    y = (~weak_ok).astype(int)  # 1 = weak model got it wrong

    build = RouteLLM()
    build_p = np.array([build.route(p).win_probability for p in prompts])
    emb, _ = PromptEncoder().encode_batch(prompts)
    emb = np.asarray(emb)
    ent = np.array([[r["ent_mean"], r["ent_max"]] for r in weak])

    scores = {
        "build_anchor": (build_p, False),
        "embed_trained": (cv_scores(emb, y), False),
        "entropy_cascade": (ent[:, 0], True),
        "entropy_max_cascade": (ent[:, 1], True),
        "hybrid": (cv_scores(np.hstack([emb, ent]), y), True),
    }

    routers = {}
    for name, (s, is_cascade) in scores.items():
        pts = curve(s, weak_ok, strong_ok, weak_cost, strong_cost, cascade=is_cascade)
        routers[name] = {
            "cascade": is_cascade,
            "auroc_weak_wrong": float(roc_auc_score(y, s)),
            "best_at_budget": {str(b): _best_under(pts, b) for b in BUDGETS},
            "curve": pts,
        }

    by_cat = {c: {"n": int((cats == c).sum()),
                  "weak_acc": float(weak_ok[cats == c].mean()),
                  "strong_acc": float(strong_ok[cats == c].mean())} for c in sorted(set(cats))}

    per_problem = [{
        "id": i, "category": str(cats[k]), "weak_ok": bool(weak_ok[k]), "strong_ok": bool(strong_ok[k]),
        "weak_pred": weak[k]["pred"], "strong_pred": strong[k]["pred"], "gold": problems[i]["gold"],
        "weak_tokens": weak[k]["gen_tokens"], "strong_tokens": strong[k]["gen_tokens"],
        **{f"score_{n}": float(s[k]) for n, (s, _) in scores.items()},
    } for k, i in enumerate(ids)]

    results = {
        "n": len(ids),
        "models": {"weak": weak[0]["params_b"], "strong": strong[0]["params_b"]},
        "weak_acc": float(weak_ok.mean()), "strong_acc": float(strong_ok.mean()),
        "weak_cost_share": float(weak_cost.mean() / strong_cost.mean()),
        "oracle": {"accuracy": float((weak_ok | strong_ok).mean())},
        "weak_latency_s": float(np.mean([r["latency_s"] for r in weak])),
        "strong_latency_s": float(np.mean([r["latency_s"] for r in strong])),
        "truncated": {"weak": sum(r["truncated"] for r in weak), "strong": sum(r["truncated"] for r in strong)},
        "by_category": by_cat,
        "routers": routers,
        "per_problem": per_problem,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    r = main()
    print(f"n={r['n']} weak_acc={r['weak_acc']:.3f} strong_acc={r['strong_acc']:.3f} "
          f"weak_cost_share={r['weak_cost_share']:.3f} oracle={r['oracle']['accuracy']:.3f}")
    for name, v in r["routers"].items():
        b = v["best_at_budget"]["0.5"]
        print(f"{name:22s} AUROC={v['auroc_weak_wrong']:.3f}  best@0.5: "
              + (f"acc={b['accuracy']:.3f} cost={b['cost']:.3f}" if b else "none"))
