import json
import math
from pathlib import Path

import numpy as np

from cascade.create_eval import _json_safe
from cascade.fresh_test import pick_new, score


def test_results_file_is_strict_json():
    def reject(name):
        raise ValueError(name)
    json.loads(Path("data/create/results.json").read_text(), parse_constant=reject)


def test_json_safe_keeps_infinite_thresholds_readable():
    out = _json_safe({"a": [math.inf, -math.inf], "b": math.nan, "c": 1.5})
    assert out == {"a": ["inf", "-inf"], "b": None, "c": 1.5}
    assert float(out["a"][1]) == -math.inf


def test_fresh_problems_exclude_seen_ones():
    pool = [{"id": x} for x in "abcd"]
    assert pick_new(pool, {"a", "c"}, 2) == [{"id": "b"}, {"id": "d"}]
    seen = {p["id"] for p in json.loads(Path("data/iterate/problems.json").read_text())}
    fresh = [p["id"] for p in json.loads(Path("data/create/fresh_problems.json").read_text())]
    assert len(set(fresh)) == 100 and not seen & set(fresh)


def test_fresh_score_applies_frozen_thresholds():
    r = score([[0.9, 0.1], [0.1, 0.1]], [False, True], [True, True], np.array([2, 2]), 0.5,
              np.array([10.0, 10.0]), {"early": (1, 0.5), "full": (None, 0.6)})
    early, full = r["routers"]["early"], r["routers"]["full"]
    assert early["accuracy"] == 1.0 and early["strong_share"] == 0.5
    assert math.isclose(early["cost"], (0.5 + 10 + 1.0) / 20)
    assert full["accuracy"] == 0.5 and full["strong_share"] == 0.0


def test_fresh_score_reproduces_the_published_comparison():
    from cascade.create_eval import load_inputs
    d = load_inputs()
    c = json.loads(Path("data/create/results.json").read_text())["comparison_at_0.5"]
    r = score(d["traces"], d["weak_ok"], d["strong_ok"], d["weak_len"], d["weak_params"], d["strong_cost"],
              {"early": (c["early_k"], c["early"]["threshold"]), "full": (None, c["full"]["threshold"])})
    for name in ("early", "full"):
        assert math.isclose(r["routers"][name]["accuracy"], c[name]["accuracy"])
        assert math.isclose(r["routers"][name]["cost"], c[name]["cost"])
