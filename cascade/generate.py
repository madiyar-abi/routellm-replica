"""Run a local model over the benchmark once and cache answers, correctness and token entropy.

    python3 -m cascade.generate --model weak [--limit N]
"""
import argparse
import json
import time
from pathlib import Path

import torch

from .dataset import load_problems
from .grading import extract_answer, is_correct

MODELS = {"weak": "Qwen/Qwen2.5-0.5B-Instruct", "strong": "Qwen/Qwen2.5-3B-Instruct"}
SUFFIX = "Solve the problem. Think step by step, then end with a final line `Answer: <number>`."
CACHE_PATH = Path("data/iterate/generations.jsonl")
MAX_NEW_TOKENS = 512


def token_entropies(logits: torch.Tensor) -> torch.Tensor:
    """Shannon entropy (nats) of each row of [T, V] logits."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    p = logp.exp()
    return -(p * torch.nan_to_num(logp, neginf=0.0)).sum(dim=-1)


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_cache(path: Path = CACHE_PATH) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(model_key: str, limit: int | None = None, problems: list[dict] | None = None,
        cache_path: Path = CACHE_PATH) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = MODELS[model_key]
    done = {(r["model"], r["id"]) for r in load_cache(cache_path)}
    todo = [p for p in (problems or load_problems()) if (model_key, p["id"]) not in done][:limit]
    if not todo:
        return 0

    device = _device()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(device).eval()
    params_b = model.num_parameters() / 1e9

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a") as f:
        for i, prob in enumerate(todo, 1):
            text_in = tok.apply_chat_template(
                [{"role": "user", "content": f"{prob['prompt']}\n\n{SUFFIX}"}],
                tokenize=False, add_generation_prompt=True)
            enc = tok(text_in, return_tensors="pt").to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                     output_logits=True, return_dict_in_generate=True,
                                     pad_token_id=tok.eos_token_id)
            if device == "mps":
                torch.mps.synchronize()
            latency = time.perf_counter() - t0

            gen_ids = out.sequences[0, enc["input_ids"].shape[1]:]
            ent = token_entropies(torch.stack(out.logits, dim=1)[0])
            text = tok.decode(gen_ids, skip_special_tokens=True)
            pred = extract_answer(text)
            row = {
                "model": model_key, "id": prob["id"], "category": prob["category"],
                "text": text, "pred": pred, "gold": prob["gold"],
                "correct": is_correct(pred, prob["gold"]),
                "gen_tokens": int(gen_ids.shape[0]), "params_b": round(params_b, 3),
                "latency_s": round(latency, 3),
                "ent_mean": round(ent.mean().item(), 5), "ent_max": round(ent.max().item(), 5),
                "truncated": bool(gen_ids.shape[0] >= MAX_NEW_TOKENS
                                  and tok.eos_token_id not in gen_ids.tolist()),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{model_key}] {i}/{len(todo)} {prob['id']} correct={row['correct']} "
                  f"tokens={row['gen_tokens']} {latency:.1f}s ent={row['ent_mean']:.3f}", flush=True)
    return len(todo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    print(f"generated {run(args.model, args.limit)} rows")
