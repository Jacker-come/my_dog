"""Regression checks for offline V35 refinement and its blind actor."""

import sys
from pathlib import Path

import torch
from refine_v35 import Actor, loss


def check(source, result):
    original, tuned = Actor(source), Actor(result)
    assert tuned.version == 35 and tuned.profile == "raw"
    assert tuned.rolling is None and tuned.stride is None
    for key, weight in tuned.state_dict().items():
        assert torch.isfinite(weight).all()
        assert torch.equal(original.state_dict()[key], weight) == (
            key != "mlp.4.weight"
        ), key
    assert not tuned.mlp[0].weight[:, 265:305].count_nonzero()
    x = torch.randn(32, 315, generator=torch.Generator().manual_seed(35))
    y = tuned(x)
    x[:, 265:305] = 1
    torch.testing.assert_close(y, tuned(x), atol=0, rtol=0)
    row = {
        "cycles": [2, 0, 0, 0],
        "quality": [1, 0, 0, 0],
        "error": [0, 0, 0],
        "yaw": 0.0,
        "drift": 0.0,
        "radius": 0.0,
    }
    rows = [row] * 4
    for i, change in [
        (0, {"drift": 0.4}),
        (1, {"yaw": 0.2}),
        (2, {"radius": 0.3}),
        (3, {"cycles": [0] * 4}),
    ]:
        worse = rows.copy()
        worse[i] = row | change
        assert loss(worse, True) > loss(rows, True)
    assert loss([None] + rows[1:], True) >= 1e6
    print("PASS refinement, reserved inputs and motion scoring", result)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
