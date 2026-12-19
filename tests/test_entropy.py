import math

import torch

from cascade.generate import token_entropies


def test_uniform_is_log_v():
    ent = token_entropies(torch.zeros(3, 50))
    assert ent.shape == (3,)
    assert torch.allclose(ent, torch.full((3,), math.log(50)), atol=1e-5)


def test_peaked_is_zero():
    logits = torch.zeros(2, 10)
    logits[:, 4] = 1e4
    assert torch.all(token_entropies(logits) < 1e-4)


def test_ignores_neg_inf():
    logits = torch.full((1, 6), float("-inf"))
    logits[0, :2] = 0.0
    assert abs(token_entropies(logits).item() - math.log(2)) < 1e-5
