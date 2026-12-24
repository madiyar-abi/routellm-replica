"""Recover the weak model's per-token entropy for every cached answer.

Greedy decoding is deterministic, so one teacher-forced forward pass over prompt + cached answer
gives the same next-token distributions the model had while generating (up to fp16 noise). That is
one forward pass per problem instead of a full generation run.

    python3 -m cascade.trace
"""
import json
from pathlib import Path

import torch

from .dataset import load_problems
from .generate import MODELS, SUFFIX, _device, load_cache, token_entropies

TRACE_PATH = Path("data/create/token_entropy.jsonl")
EOS = "<|im_end|>"


def answer_ids(tok, text: str, truncated: bool) -> list[int]:
    """Token ids the model generated: the decoded text, plus the end-of-turn token if it finished."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return ids if truncated else ids + [tok.convert_tokens_to_ids(EOS)]


def load_traces(path: Path = TRACE_PATH) -> dict[str, list[float]]:
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {r["id"]: r["ent"] for r in rows}


def run(problems: list[dict], weak: list[dict], path: Path = TRACE_PATH) -> None:
    """Append the per-token entropies of every weak answer in `weak` that `path` does not have yet."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    problems = {p["id"]: p for p in problems}
    done = load_traces(path)
    todo = [r for r in weak if r["id"] not in done]

    if todo:
        device = _device()
        tok = AutoTokenizer.from_pretrained(MODELS["weak"])
        model = AutoModelForCausalLM.from_pretrained(MODELS["weak"], dtype=torch.float16).to(device).eval()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            for i, r in enumerate(todo, 1):
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": f"{problems[r['id']]['prompt']}\n\n{SUFFIX}"}],
                    tokenize=False, add_generation_prompt=True)
                p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
                a_ids = answer_ids(tok, r["text"], r["truncated"])
                x = torch.tensor([p_ids + a_ids], device=device)
                with torch.no_grad():
                    logits = model(x).logits[0, len(p_ids) - 1: len(p_ids) - 1 + len(a_ids)]
                ent = token_entropies(logits).cpu().tolist()
                f.write(json.dumps({"id": r["id"], "ent": [round(e, 5) for e in ent]}) + "\n")
                f.flush()
                if i % 25 == 0:
                    print(f"{i}/{len(todo)}")

    traces = load_traces(path)
    diffs = [abs(sum(traces[r["id"]]) / len(traces[r["id"]]) - r["ent_mean"]) for r in weak]
    print(f"traces={len(traces)}/{len(weak)} within_0.02={sum(d < 0.02 for d in diffs)} "
          f"max_abs_diff={max(diffs):.4f}")


if __name__ == "__main__":
    run(load_problems(), [r for r in load_cache() if r["model"] == "weak"])
