"""Live early-exit cascade in the terminal.

The small model answers token by token, each token coloured by its entropy (green: sure, yellow:
hesitant, red: guessing). After k tokens the router looks at their mean entropy: below the
threshold the small model finishes; at or above it the small model is stopped and the big model
answers instead.

    python3 -m cascade.live --problem trap_10
    python3 -m cascade.live "A bat and a ball cost $1.10 ..."
    python3 -m cascade.live            # type questions, empty line to quit
"""
import argparse
import json
import sys
import time
from pathlib import Path

DEFAULTS_PATH = Path("data/create/results.json")
FALLBACK = (32, 0.3)
FULL_ANSWER_K = 10**9
MAX_NEW_TOKENS = 512  # same limit as the benchmark; shorter limits cut answers off before "Answer:"
GREEN, YELLOW, RED, DIM, BOLD, RESET = "\033[32m", "\033[33m", "\033[31m", "\033[2m", "\033[1m", "\033[0m"


def decide(ents: list[float], k: int, tau: float, finished: bool) -> str:
    """'wait' until k tokens exist (or the answer ended), then 'escalate' if their mean entropy >= tau."""
    if len(ents) < k and not finished:
        return "wait"
    head = ents[:k]
    return "escalate" if head and sum(head) / len(head) >= tau else "keep"


def load_defaults(path: Path = DEFAULTS_PATH) -> tuple[int, float]:
    """(k, threshold) chosen by cascade.create_eval at budget 0.5; k=None there means the whole answer."""
    if not path.exists():
        return FALLBACK
    d = json.loads(path.read_text())["demo_default"]
    return (FULL_ANSWER_K if d["k"] is None else int(d["k"])), float(d["threshold"])


def _colour(ent: float) -> str:
    return GREEN if ent < 0.3 else YELLOW if ent < 1.0 else RED


class Model:
    def __init__(self, key: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()

        from .generate import MODELS, _device

        self.torch, self.device = torch, _device()
        self.tok = AutoTokenizer.from_pretrained(MODELS[key])
        self.model = AutoModelForCausalLM.from_pretrained(MODELS[key], dtype=torch.float16).to(self.device).eval()
        self.stop = {self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
        # Iterate's model.generate(do_sample=False) still applied the model's repetition penalty
        # (1.1 for 0.5B, 1.05 for 3B) when picking tokens; entropy was read from the raw logits.
        self.penalty = float(self.model.generation_config.repetition_penalty or 1.0)

    def stream(self, question: str, max_new_tokens: int):
        """Greedy decoding with a KV cache; yields (text_so_far, entropy_of_this_step, finished)."""
        from .generate import SUFFIX, token_entropies

        torch = self.torch
        prompt = self.tok.apply_chat_template([{"role": "user", "content": f"{question}\n\n{SUFFIX}"}],
                                              tokenize=False, add_generation_prompt=True)
        from transformers import RepetitionPenaltyLogitsProcessor

        penalize = RepetitionPenaltyLogitsProcessor(self.penalty)
        cur = torch.tensor([self.tok(prompt, add_special_tokens=False)["input_ids"]], device=self.device)
        seen, past, out_ids = cur, None, []
        with torch.no_grad():
            for _ in range(max_new_tokens):
                out = self.model(input_ids=cur, past_key_values=past, use_cache=True)
                logits = out.logits[0, -1:]
                ent = float(token_entropies(logits)[0])
                nxt = int(penalize(seen, logits.float()).argmax(-1))
                seen = torch.cat([seen, torch.tensor([[nxt]], device=self.device)], dim=1)
                past, cur = out.past_key_values, torch.tensor([[nxt]], device=self.device)
                if nxt in self.stop:
                    yield self.tok.decode(out_ids), ent, True
                    return
                out_ids.append(nxt)
                yield self.tok.decode(out_ids), ent, False
        yield self.tok.decode(out_ids), None, True


_cache: dict[str, Model] = {}


def _model(key: str) -> Model:
    if key not in _cache:
        print(f"{DIM}loading {key} model...{RESET}", file=sys.stderr)
        _cache[key] = Model(key)
    return _cache[key]


def _fmt(answer) -> str:
    return "none found" if answer is None else f"{answer:g}"


def run(question: str, k: int, tau: float, max_new_tokens: int) -> dict:
    from .grading import extract_answer

    print(f"\n{BOLD}Small model (Qwen2.5-0.5B){RESET}  {DIM}decides after {'the whole answer' if k >= FULL_ANSWER_K else f'{k} tokens'}, "
          f"threshold {tau:.2f}{RESET}")
    # Load both models before starting the clocks, so the printed seconds are generation time only.
    weak, strong = _model("weak"), _model("strong")
    ents, shown, decision, text, t0 = [], "", "wait", "", time.perf_counter()
    for text, ent, finished in weak.stream(question, max_new_tokens):
        if ent is not None:
            ents.append(ent)  # the end-of-answer step counts too, as in the traces
        if ent is not None and not finished:
            sys.stdout.write(_colour(ent) + text[len(shown):] + RESET)
            sys.stdout.flush()
            shown = text
        if decision == "wait":
            decision = decide(ents, k, tau, finished)
            if decision == "escalate":
                break
            if decision == "keep" and not finished:
                m = sum(ents[:k]) / k
                sys.stdout.write(f"{DIM}{BOLD} [router: mean entropy {m:.2f} < {tau:.2f}, keep going] {RESET}")
        if finished:
            break
    weak_s = time.perf_counter() - t0
    head = ents[:k]
    mean = sum(head) / len(head) if head else float("nan")
    print(f"\n{DIM}── mean entropy of the first {len(head)} tokens: {mean:.2f} "
          f"({'≥' if decision == 'escalate' else '<'} {tau:.2f}) ──{RESET}")

    if decision != "escalate":
        print(f"{GREEN}{BOLD}Kept the small model's answer.{RESET}  Answer: {_fmt(extract_answer(text))}  "
              f"{DIM}({len(ents)} tokens, {weak_s:.1f} s, big model never called){RESET}")
        return {"decision": "keep", "answer": extract_answer(text), "weak_tokens": len(ents)}

    print(f"{RED}{BOLD}Stopped the small model after {len(ents)} tokens. Asking the big model.{RESET}")
    print(f"\n{BOLD}Big model (Qwen2.5-3B){RESET}")
    t1, shown, n = time.perf_counter(), "", 0
    for text, ent, finished in strong.stream(question, max_new_tokens):
        sys.stdout.write(text[len(shown):])
        sys.stdout.flush()
        shown, n = text, n + (not finished)
    print(f"\n{BOLD}Answer: {_fmt(extract_answer(text))}{RESET}  {DIM}(small: {len(ents)} tokens, {weak_s:.1f} s; "
          f"big: {n} tokens, {time.perf_counter() - t1:.1f} s){RESET}")
    return {"decision": "escalate", "answer": extract_answer(text), "weak_tokens": len(ents), "strong_tokens": n}


def main(argv=None) -> None:
    k0, tau0 = load_defaults()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--problem", help="id from data/iterate/problems.json, e.g. trap_10")
    ap.add_argument("--k", type=int, default=k0)
    ap.add_argument("--tau", type=float, default=tau0)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    a = ap.parse_args(argv)
    if a.k < 1:
        ap.error("--k must be at least 1")
    if not DEFAULTS_PATH.exists() and a.k == FALLBACK[0] and a.tau == FALLBACK[1]:
        print(f"{DIM}{DEFAULTS_PATH} not found; using k={FALLBACK[0]}, threshold={FALLBACK[1]}{RESET}")

    if a.problem:
        from .dataset import load_problems
        p = next((p for p in load_problems() if p["id"] == a.problem), None)
        if p is None:
            ap.error(f"unknown problem id {a.problem!r}; ids are in data/iterate/problems.json")
        print(f"{BOLD}Q:{RESET} {p['prompt']}  {DIM}(correct answer: {p['gold']:g}){RESET}")
        run(p["prompt"], a.k, a.tau, a.max_new_tokens)
    elif a.question:
        run(a.question, a.k, a.tau, a.max_new_tokens)
    else:
        try:
            while (q := input(f"\n{BOLD}Question>{RESET} ").strip()):
                run(q, a.k, a.tau, a.max_new_tokens)
        except (EOFError, KeyboardInterrupt):
            print()


if __name__ == "__main__":
    main()
