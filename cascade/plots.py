"""Render the Iterate figures from data/iterate/results.json only.

    python3 -m cascade.plots
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluate import RESULTS_PATH

OUT = Path("assets/iterate")
LABELS = {
    "build_anchor": "Build router (20 anchors)",
    "embed_trained": "Embedding router, trained on labels",
    "entropy_cascade": "Entropy cascade (mean)",
    "entropy_max_cascade": "Entropy cascade (max)",
    "hybrid": "Hybrid: embedding + entropy",
}
COLORS = {"build_anchor": "#9aa0a6", "embed_trained": "#2E86AB", "entropy_cascade": "#E4572E",
          "entropy_max_cascade": "#f2a541", "hybrid": "#2A9D5C"}


def _frontier(points):
    """Upper-left frontier: best accuracy reachable at each cost."""
    pts = sorted(points, key=lambda p: (p["cost"], -p["accuracy"]))
    out, best = [], -1.0
    for p in pts:
        if p["accuracy"] > best:
            out.append(p)
            best = p["accuracy"]
    return out


def pareto(r):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, v in r["routers"].items():
        f = _frontier(v["curve"])
        ax.step([p["cost"] for p in f], [p["accuracy"] for p in f], where="post",
                color=COLORS[name], lw=2, label=f"{LABELS[name]} (AUROC {v['auroc_weak_wrong']:.2f})")
    ax.scatter([r["weak_cost_share"]], [r["weak_acc"]], color="black", zorder=5)
    ax.annotate(" weak only", (r["weak_cost_share"], r["weak_acc"]))
    ax.scatter([1.0], [r["strong_acc"]], color="black", zorder=5)
    ax.annotate(" strong only", (1.0, r["strong_acc"]))
    ax.axhline(r["oracle"]["accuracy"], ls=":", color="gray")
    ax.annotate("oracle", (0.02, r["oracle"]["accuracy"] + 0.005), color="gray")
    ax.set_xlabel("Compute cost (always-strong = 1.0)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Cost vs accuracy, {r['n']} problems, Qwen2.5 0.5B → 3B")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "pareto.png", dpi=160)


def entropy_hist(r):
    pp = r["per_problem"]
    ok = [p["score_entropy_cascade"] for p in pp if p["weak_ok"]]
    bad = [p["score_entropy_cascade"] for p in pp if not p["weak_ok"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, max(ok + bad), 30)
    ax.hist(ok, bins=bins, alpha=0.6, color="#2A9D5C", label=f"weak model correct (n={len(ok)})")
    ax.hist(bad, bins=bins, alpha=0.6, color="#E4572E", label=f"weak model wrong (n={len(bad)})")
    ax.set_xlabel("Mean token entropy of the weak model's answer (nats)")
    ax.set_ylabel("Problems")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "entropy_by_correctness.png", dpi=160)


def traps(r):
    pp = [p for p in r["per_problem"] if p["category"] == "trap"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for ok, color, label in [(True, "#2A9D5C", "weak correct"), (False, "#E4572E", "weak wrong")]:
        sel = [p for p in pp if p["weak_ok"] == ok]
        ax.scatter([p["score_build_anchor"] for p in sel], [p["score_entropy_cascade"] for p in sel],
                   color=color, label=label, s=40)
    bat = next((p for p in pp if p["id"] == "trap_01"), None)
    if bat:
        ax.annotate("bat and ball", (bat["score_build_anchor"], bat["score_entropy_cascade"]),
                    xytext=(8, 8), textcoords="offset points")
    ax.set_xlabel("Build router P(strong wins)")
    ax.set_ylabel("Weak model mean token entropy (nats)")
    ax.set_title("Trap questions: what each signal sees")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "traps.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads(RESULTS_PATH.read_text())
    pareto(res)
    entropy_hist(res)
    traps(res)
    print(f"wrote {sorted(p.name for p in OUT.glob('*.png'))}")
