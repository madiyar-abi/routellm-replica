import json

from cascade.live import decide, load_defaults


def test_decide_waits_until_k_tokens():
    assert decide([0.1] * 5, k=8, tau=0.3, finished=False) == "wait"


def test_decide_at_k_tokens():
    assert decide([0.9] * 8, k=8, tau=0.3, finished=False) == "escalate"
    assert decide([0.1] * 8, k=8, tau=0.3, finished=False) == "keep"


def test_decide_uses_full_answer_when_it_ends_before_k():
    assert decide([0.9, 0.9], k=8, tau=0.3, finished=True) == "escalate"
    assert decide([0.1, 0.1], k=8, tau=0.3, finished=True) == "keep"


def test_load_defaults_fallback(tmp_path):
    assert load_defaults(tmp_path / "missing.json") == (32, 0.3)


def test_load_defaults_reads_results_and_maps_full_answer(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"demo_default": {"k": 32, "threshold": 0.51}}))
    assert load_defaults(p) == (32, 0.51)
    p.write_text(json.dumps({"demo_default": {"k": None, "threshold": 0.4}}))
    assert load_defaults(p) == (10**9, 0.4)


def test_stream_reproduces_cached_weak_answer():
    """The live loop must pick the same tokens as Iterate's model.generate (which applied the model's
    repetition penalty) and report the same per-token entropies as the traces."""
    import os

    import pytest
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from cascade.dataset import load_problems
    from cascade.generate import load_cache
    from cascade.live import Model
    from cascade.trace import load_traces
    try:
        m = Model("weak")
    except OSError:
        pytest.skip("weak model not in the local HF cache")
    q = next(p for p in load_problems() if p["id"] == "trap_10")["prompt"]
    cached = next(r for r in load_cache() if r["model"] == "weak" and r["id"] == "trap_10")["text"]
    ents = []
    for text, ent, finished in m.stream(q, 32):
        if ent is not None:
            ents.append(ent)
    assert cached.startswith(text)
    trace = load_traces()["trap_10"][:32]
    assert max(abs(a - b) for a, b in zip(ents, trace)) < 0.05
