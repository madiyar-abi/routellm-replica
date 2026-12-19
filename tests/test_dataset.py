from cascade.dataset import build_problems


def test_counts_and_shape():
    probs = build_problems(seed=0)
    cats = [p["category"] for p in probs]
    assert cats.count("gsm8k") == 100
    assert cats.count("trap") >= 25
    assert cats.count("easy") == 20
    assert len({p["id"] for p in probs}) == len(probs)
    assert all(isinstance(p["gold"], float) for p in probs)


def test_deterministic():
    assert [p["id"] for p in build_problems(seed=0)] == [p["id"] for p in build_problems(seed=0)]
