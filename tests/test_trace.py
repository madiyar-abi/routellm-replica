import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
transformers = pytest.importorskip("transformers")

from cascade.generate import MODELS, load_cache
from cascade.trace import answer_ids


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained(MODELS["weak"])
    except OSError:
        pytest.skip("weak tokenizer not in the local HF cache")


def test_answer_ids_appends_eos_only_when_not_truncated(tok):
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    ids = answer_ids(tok, "Answer: 5", truncated=False)
    assert ids[-1] == eos
    assert answer_ids(tok, "Answer: 5", truncated=True) == ids[:-1]


def test_answer_ids_match_cached_lengths(tok):
    rows = [r for r in load_cache() if r["model"] == "weak"]
    assert rows
    assert all(len(answer_ids(tok, r["text"], r["truncated"])) == r["gen_tokens"] for r in rows)
