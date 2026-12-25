"""Render the Create figures from data/create/results.json and the per-token traces.

    python3 -m cascade.create_plots
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .create_eval import RESULTS_PATH, load_inputs
from .plots import _frontier
from .fresh_test import RESULTS as FRESH_PATH
from .stop_check import OUT_PATH as STOP_PATH

OUT = Path("assets/create")
RIGHT, WRONG, ACCENT, GREY = "#2A9D5C", "#E4572E", "#2E86AB", "#9aa0a6"
BUILD_AUROC = 0.59  # Stage 3 Iterate, data/iterate/results.json, build_anchor


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def auroc_vs_k(r, fresh):
    ks = r["ks"]
    y = [r["per_k"][k]["auroc_weak_wrong"] for k in ks]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(len(ks)), y, "o-", color=WRONG, lw=2, label="150 original problems")
    ax.plot(range(len(ks)), [fresh["auroc_by_k"][k]["auroc"] for k in ks], "s--", color=ACCENT, lw=2,
            label=f"{fresh['n']} new GSM8K problems")
    ci = [r["per_k"][k]["auroc_95ci"] for k in ks]
    ax.fill_between(range(len(ks)), [c[0] for c in ci], [c[1] for c in ci], color=WRONG, alpha=0.12,
                    label="95% interval (original)")
    ax.legend(loc="lower right")
    for i, v in enumerate(y):
        ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 8 if i > 1 else -18), textcoords="offset points", ha="center")
    ax.axhline(BUILD_AUROC, ls="--", color=GREY)
    ax.annotate("Build router (reads only the question)", (len(ks) - 1, BUILD_AUROC - 0.025), color="dimgray", ha="right")
    ax.axhline(0.5, ls=":", color="lightgray")
    ax.set_xticks(range(len(ks)), [f"first {k}" if k != "full" else "whole answer" for k in ks])
    ax.set_xlabel("Tokens of the small model's answer read so far")
    ax.set_ylabel("AUROC: predicting the small model is wrong")
    ax.set_ylim(0.45, 0.92)
    ax.set_title("The warning sign appears between token 16 and token 64")
    ax.grid(alpha=0.3)
    _save(fig, "auroc_vs_k.png")


def entropy_by_position(d, max_pos=128, window=8):
    traces, ok = d["traces"], d["weak_ok"]

    def profile(sel):
        out = []
        for i in range(max_pos):
            vals = [t[i] for t, s in zip(traces, sel) if s and len(t) > i]
            out.append(np.mean(vals))
        return np.convolve(out, np.ones(window) / window, mode="valid")

    x = np.arange(window - 1, max_pos)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axvspan(0, 16, color="lightgray", alpha=0.5)
    ax.annotate("restating the\nquestion", (1, 0.85), color="dimgray", fontsize=9)
    ax.plot(x, profile(~ok), color=WRONG, lw=2, label=f"small model ends up wrong (n={int((~ok).sum())})")
    ax.plot(x, profile(ok), color=RIGHT, lw=2, label=f"small model ends up right (n={int(ok.sum())})")
    ax.axvline(32, ls="--", color=ACCENT)
    ax.annotate(" router decides here (k=32)", (32, 0.05), color=ACCENT)
    ax.set_xlim(0, max_pos)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Token position in the small model's answer")
    ax.set_ylabel(f"Mean entropy, {window}-token rolling (nats)")
    ax.set_title("Wrong answers get uncertain as soon as the real work starts")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    _save(fig, "entropy_by_position.png")


def pareto(r):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    styles = {"16": ("#f2a541", "after 16 tokens"), "32": (WRONG, "after 32 tokens"),
              "full": (GREY, "after the whole answer (Iterate)")}
    for k, (color, label) in styles.items():
        f = _frontier(r["per_k"][k]["curve"])
        ax.step([p["cost"] for p in f], [p["accuracy"] for p in f], where="post", color=color, lw=2,
                label=f"Escalate {label}")
    ref = r["reference"]
    ax.scatter([ref["weak_cost_share"], 1.0], [ref["weak_acc"], ref["strong_acc"]], color="black", zorder=5)
    ax.annotate(" small only", (ref["weak_cost_share"], ref["weak_acc"]))
    ax.annotate(" big only", (1.0, ref["strong_acc"]), ha="right", xytext=(-6, -14), textcoords="offset points")
    ax.axvline(0.5, ls=":", color="lightgray")
    ax.set_xlabel("Compute cost (always-big = 1.0)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Cost vs accuracy, {r['n']} problems, Qwen2.5 0.5B → 3B")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    _save(fig, "pareto_early_exit.png")


def handoff(stop):
    labels = ["Iterate cascade\n(reads whole answer)", f"Early exit\n(reads {stop['k']} tokens)"]
    vals = [stop["full_wait_s"]["mean"], stop["early_wait_s"]["mean"]]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.barh(labels, vals, color=[GREY, WRONG])
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.1f} s", (v, b.get_y() + b.get_height() / 2), xytext=(6, 0),
                    textcoords="offset points", va="center")
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel("Seconds in the small model before the big model starts (measured, escalated questions)")
    ax.set_title(f"Hard questions reach the big model {vals[0] / vals[1]:.0f}x sooner")
    ax.grid(alpha=0.3, axis="x")
    _save(fig, "handoff_wait.png")


def example_trace(r, d, pid="trap_10"):
    if pid not in d["ids"]:
        return
    i = d["ids"].index(pid)
    t = np.array(d["traces"][i])
    k, tau = r["demo_default"]["k"], r["demo_default"]["threshold"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(np.arange(len(t)), t, width=1.0, color=[WRONG if v >= 1.0 else ACCENT for v in t])
    ax.axvline(k, ls="--", color="black")
    ax.axvspan(k, len(t), color="lightgray", alpha=0.4)
    box = dict(boxstyle="round", fc="white", ec="lightgray")
    ax.text(0.98, 0.95, f"mean entropy of the first {k} tokens = {t[:k].mean():.2f} ≥ {tau:.2f}\n"
            f"→ stop and ask the big model\n{len(t) - k} of {len(t)} tokens never generated (grey)",
            transform=ax.transAxes, ha="right", va="top", bbox=box)
    ax.set_xlim(0, len(t))
    ax.set_xlabel("Token position")
    ax.set_ylabel("Entropy (nats)")
    ax.set_title("\"You pass the person in second place\": small model's answer, token by token\n"
                 "(red: entropy ≥ 1 nat; the small model answered 101, correct is 2)")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, f"trace_{pid}.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads(RESULTS_PATH.read_text())
    data = load_inputs()
    auroc_vs_k(res, json.loads(FRESH_PATH.read_text()))
    entropy_by_position(data)
    pareto(res)
    handoff(json.loads(STOP_PATH.read_text()))
    example_trace(res, data)
    print(f"wrote {sorted(p.name for p in OUT.glob('*.png'))}")
