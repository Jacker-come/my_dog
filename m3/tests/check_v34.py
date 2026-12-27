"""Check V34 training gates and raw policy invariants without a live simulator."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from m3.runtime.deploy.policy import Actor


def check_clearance():
    from m3.rl.versions import shuffle
    from m3.rl.versions.precision_v34 import FLAT_CLEARANCE, rewards

    for key in ("linear_tracking", "yaw_tracking", "side_line"):
        assert rewards()[key].params["flat_clearance"] == FLAT_CLEARANCE
    pos = torch.zeros(2, 4, 3)

    class Scene(dict):
        env_origins = torch.zeros(2, 3)

    scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(body_link_pos_w=pos)))
    env = SimpleNamespace(
        scene=scene,
        common_step_counter=1,
        shuffle_state=SimpleNamespace(tick=1, flat=torch.tensor([True, False])),
        stair_progress=SimpleNamespace(wheels=[0, 1, 2, 3]),
    )
    pos[:, :, 2] = shuffle.WHEEL_RADIUS + 0.030
    previous = shuffle._ground_gate(env)
    flat, stair = shuffle._ground_gate(env, FLAT_CLEARANCE)
    assert flat == 1 and stair == previous[1] and previous[0] < flat
    pos[:, :, 2] += 0.030
    assert shuffle._ground_gate(env, FLAT_CLEARANCE)[0] < flat
    print(
        "PASS 30 mm clearance on flat ground, original stair gate, excessive lift attenuated"
    )


@torch.no_grad()
def check(source, candidate):
    base, tuned = Actor(source), Actor(candidate)
    assert tuned.version == 34 and base.profile == tuned.profile == "raw"
    assert base.rolling is tuned.rolling is None
    assert base.stride is tuned.stride is None
    assert base.lateral_handover == tuned.lateral_handover
    for key, value in tuned.state_dict().items():
        assert torch.isfinite(value).all(), key
        if key not in ("mlp.0.weight", "mlp.0.bias"):
            assert torch.equal(base.state_dict()[key], value), key
    cols = [31, 32, 34, 35, 37, 38, 40, 41, 43, 44]
    delta = tuned.mlp[0].weight - base.mlp[0].weight
    changed = torch.where(delta.abs().amax(0) > 0)[0].tolist()
    assert changed in (cols, cols + list(range(305, 315)))
    cols = changed
    assert delta.abs().max() <= 0.0006001
    noise = torch.randn(1024, 315, generator=torch.Generator().manual_seed(34))
    x = base.mean + noise * base.std
    x[:, 265:] = 0
    x[:, cols] = 0
    assert not tuned.mlp[0].weight[:, 265:305].count_nonzero()
    a, b = base(x), tuned(x)
    x[:, 265:305] = noise[:, 265:305]
    torch.testing.assert_close(tuned(x), b, atol=0, rtol=0)
    x[:, 265:305] = 0
    torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
    print(
        "PASS zero lateral/yaw and gait clock histories, max absolute action change",
        (a - b).abs().max().item(),
    )
    for sign in (1, -1):
        for axis in (1, 2):
            x[:, cols] = 0
            x[:, 30 + axis : 45 : 3] = 0.3 * sign
            change = (tuned(x) - base(x)).abs().max().item()
            assert 0 < change < 2
            print("axis", axis, "sign", sign, "max absolute action change", change)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    check_clearance()
    check(args.source, args.candidate)
