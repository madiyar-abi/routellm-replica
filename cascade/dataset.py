"""Build the ~150-problem benchmark: GSM8K sample + hand-written traps + easy tasks."""
import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

TRAPS_PATH = Path("data/iterate/traps.json")
PROBLEMS_PATH = Path("data/iterate/problems.json")


def _gsm8k(n: int, seed: int) -> list[dict]:
    path = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(path)
    rows = df.sample(n=n, random_state=seed)
    return [
        {"id": f"gsm8k_{idx:04d}", "prompt": r.question,
         "gold": float(r.answer.split("####")[-1].strip().replace(",", "")), "category": "gsm8k"}
        for idx, r in rows.iterrows()
    ]


def _easy(seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(10):
        a, b = rng.randint(10, 99), rng.randint(2, 9)
        if i % 2:
            out.append((f"What is {a} + {b * 7}?", a + b * 7))
        else:
            out.append((f"What is {a} times {b}?", a * b))
    units = [("kilometers", "meters", 1000), ("hours", "minutes", 60), ("minutes", "seconds", 60),
             ("kilograms", "grams", 1000), ("meters", "centimeters", 100)]
    for i in range(10):
        big, small, k = units[i % len(units)]
        x = rng.randint(2, 12)
        out.append((f"How many {small} are in {x} {big}?", x * k))
    return [{"id": f"easy_{i+1:02d}", "prompt": p, "gold": float(g), "category": "easy"}
            for i, (p, g) in enumerate(out)]


def build_problems(seed: int = 0) -> list[dict]:
    traps = json.loads(TRAPS_PATH.read_text())
    return _gsm8k(100, seed) + traps + _easy(seed)


def load_problems(path: Path = PROBLEMS_PATH) -> list[dict]:
    return json.loads(Path(path).read_text())


if __name__ == "__main__":
    probs = build_problems()
    PROBLEMS_PATH.write_text(json.dumps(probs, indent=1))
    print(f"wrote {len(probs)} problems to {PROBLEMS_PATH}")
