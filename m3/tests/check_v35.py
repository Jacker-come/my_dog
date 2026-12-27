"""Check gait reward transitions and checkpoint isolation without hardware."""

import sys
from pathlib import Path

import torch

from m3.rl.versions.precision_v35 import StepTracker
from m3.runtime.deploy.policy import Actor


def step_test():
    xy = torch.zeros(6, 4, 2)
    xy[:, :, 0] = 0.25
    cmd = torch.zeros(6, 3)
    cmd[:, 1] = 0.3
    cmd[4] = torch.tensor([0.0, 0.0, 0.3])
    turn = cmd[:, 2] != 0
    g = torch.ones(6, 4, dtype=torch.bool)
    active = torch.ones(6, dtype=torch.bool)
    gap = torch.zeros(6, 4)
    st = StepTracker(xy)

    def tick():
        return st.update(xy, gap, g, cmd, active, turn, 0.02)[1][:, 0]

    tick()
    g[:, 0] = False
    g[3, :3] = False
    gap[:, 0] = 0.03
    xy[:, 0, 1] = 0.05
    xy[1, 0, 1] = -0.05
    xy[2, 0, 0] += 0.09
    for _ in range(5):
        assert not tick().any()
    active[5] = False
    g[:] = True
    credit = tick()
    torch.testing.assert_close(
        credit, torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), atol=1e-6, rtol=0
    )
    assert st.good[:, 0].tolist() == [True, False, False, False, True, False]
    assert not tick().any()
    assert not st.good.any()
    g[:, 0] = False
    tick()
    assert st.rushing[0] > 0
    active[:] = False
    tick()
    assert not st.recent.any() and not st.time.any()


def check(source, path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    base, tuned = Actor(source), Actor(path)
    assert tuned.version == 35 and tuned.profile == "raw"
    assert tuned.rolling is None and tuned.stride is None
    assert d["critic_state_dict"]["mlp.0.weight"].shape == (256, 329)
    assert tuned.mlp[0].weight.shape == (256, 315)
    assert not tuned.mlp[0].weight[:, 265:305].count_nonzero()
    for key, w in tuned.state_dict().items():
        assert torch.isfinite(w).all(), key
        if key not in ("mlp.0.weight", "mlp.4.weight", "mlp.6.weight"):
            assert torch.equal(w, base.state_dict()[key]), key
    assert torch.equal(base.mlp[-1].weight[12:], tuned.mlp[-1].weight[12:])
    x = (
        torch.randn(512, 315, generator=torch.Generator().manual_seed(35)) * tuned.std
        + tuned.mean
    )
    y = tuned(x)
    x[:, 265:305] = torch.ones_like(x[:, 265:305])
    torch.testing.assert_close(y, tuned(x), atol=0, rtol=0)
    print("PASS 315 actor, 329 critic, reserved columns and frozen layers", path)


if __name__ == "__main__":
    step_test()
    check(*map(Path, sys.argv[1:]))
