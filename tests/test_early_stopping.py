"""Regression test for the early-stopping bug.

`model.state_dict().copy()` copies the dict but not the tensors, so the saved
"best" weights change whenever the model keeps training. deepcopy does not.
Run:  python -m pytest tests -q   (or: python tests/test_early_stopping.py)
"""
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engine import EarlyStopping  # noqa: E402


def _train_step(model):
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)  # in-place update, exactly what optimizer.step() does


def test_shallow_copy_is_aliased():
    m = nn.Linear(3, 2)
    shallow = m.state_dict().copy()
    before = shallow["weight"].clone()
    _train_step(m)
    assert not torch.equal(shallow["weight"], before), "shallow copy should track live weights"


def test_deepcopy_is_frozen():
    m = nn.Linear(3, 2)
    deep = copy.deepcopy(m.state_dict())
    before = deep["weight"].clone()
    _train_step(m)
    assert torch.equal(deep["weight"], before)


def test_early_stopping_restores_true_best():
    m = nn.Linear(3, 2)
    es = EarlyStopping(patience=2, mode="min")
    es.step(1.0, m, 1)                      # best at epoch 1
    best_w = m.weight.detach().clone()
    _train_step(m); es.step(2.0, m, 2)      # worse
    _train_step(m); es.step(3.0, m, 3)      # worse -> stop
    assert es.should_stop and es.best_epoch == 1
    es.restore(m)
    assert torch.equal(m.weight, best_w)


if __name__ == "__main__":
    test_shallow_copy_is_aliased(); test_deepcopy_is_frozen(); test_early_stopping_restores_true_best()
    print("all early-stopping tests passed")
