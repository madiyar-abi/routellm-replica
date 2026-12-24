"""Really stop the small model and time it, instead of simulating the stop on cached answers.

1. Every benchmark question: generate only the first k tokens, check that they match the cached answer
   and lead to the same routing decision, and time them (prompt processing included).
2. Questions the whole-answer cascade escalates: generate the full answer with the same loop, to time
   the wait that early exit removes.

    python3 -m cascade.stop_check      # 0.5B model only, a few minutes -> data/create/stop_check.json
"""
import json
import time
from pathlib import Path

import numpy as np

from .create_eval import RESULTS_PATH, load_inputs
from .dataset import load_problems
from .generate import MAX_NEW_TOKENS, load_cache
from .live import Model, decide

OUT_PATH = Path("data/create/stop_check.json")


def _generate(model, question: str, limit: int):
    ents, text, t0 = [], "", time.perf_counter()
    for text, ent, finished in model.stream(question, limit):
        if ent is not None:
            ents.append(ent)
        if finished or len(ents) == limit:
            break
    return text, ents, time.perf_counter() - t0


def main() -> dict:
    d, res = load_inputs(), json.loads(RESULTS_PATH.read_text())
    prompts = {p["id"]: p["prompt"] for p in load_problems()}
    cached = {r["id"]: r["text"] for r in load_cache() if r["model"] == "weak"}
    k, tau = res["demo_default"]["k"], res["demo_default"]["threshold"]
    tau_full = res["comparison_at_0.5"]["full"]["threshold"]

    model = Model("weak")
    _generate(model, prompts[d["ids"][0]], k)  # warm-up, not timed
    rows = []
    for i, trace in zip(d["ids"], d["traces"]):
        text, ents, sec = _generate(model, prompts[i], k)
        rows.append({"id": i, "seconds": sec, "tokens": len(ents),
                     # a cut inside a multi-byte character decodes to U+FFFD; compare up to it
                     "same_text": cached[i].strip().startswith(text.rstrip("\ufffd").strip()),
                     "max_entropy_diff": float(np.max(np.abs(np.array(ents) - trace[:len(ents)]))),
                     "escalate": decide(ents, k, tau, True) == "escalate",
                     "simulated_escalate": bool(np.mean(trace[:k]) >= tau)})
    full = []
    for i, trace in zip(d["ids"], d["traces"]):
        if np.mean(trace) >= tau_full:
            _, ents, sec = _generate(model, prompts[i], MAX_NEW_TOKENS)
            full.append({"id": i, "seconds": sec, "tokens": len(ents), "cached_tokens": len(trace)})

    early_wait = [r["seconds"] for r in rows if r["escalate"]]
    full_wait = [r["seconds"] for r in full]
    by_id = {r["id"]: r["seconds"] for r in rows if r["escalate"]}
    both = [(by_id[r["id"]], r["seconds"]) for r in full if r["id"] in by_id]
    out = {"k": k, "threshold": tau, "n": len(rows),
           "same_text": sum(r["same_text"] for r in rows),
           "same_decision": sum(r["escalate"] == r["simulated_escalate"] for r in rows),
           "early_wait_s": {"mean": float(np.mean(early_wait)), "median": float(np.median(early_wait)), "n": len(early_wait)},
           "full_wait_s": {"mean": float(np.mean(full_wait)), "median": float(np.median(full_wait)), "n": len(full_wait)},
           "escalated_by_both": {"n": len(both), "early_mean_s": float(np.mean([a for a, _ in both])),
                                 "full_mean_s": float(np.mean([b for _, b in both]))},
           "early": rows, "full": full}
    OUT_PATH.write_text(json.dumps(out, indent=1, allow_nan=False))
    return out


if __name__ == "__main__":
    print({a: b for a, b in main().items() if a not in ("early", "full")})
