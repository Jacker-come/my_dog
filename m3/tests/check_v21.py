"""Verify the M3 direct-action contract without opening a device."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from m3.runtime.deploy.policy import Actor
from m3.runtime.deploy.controller import Controller, State
from m3.runtime.deploy.model_config import DEFAULT, LEG_ACTION_SCALE, WHEEL_TARGET_LIMIT, TO_MOTOR
from bench_crest import flat_bench, start


def check(path):
    actor = Actor(path)
    assert actor.task == "M3-Precision" and actor.rolling is None and actor.stride is None
    x = torch.randn(64, 315, generator=torch.Generator().manual_seed(21))
    x[:16, 42:45] = 0.
    with torch.no_grad():
        raw = actor.mlp((x-actor.mean)/(actor.std+.01)).clamp(-1, 1)
        torch.testing.assert_close(actor(x), raw, atol=0, rtol=0)
    scene = flat_bench()
    c = start(scene, actor)
    # Verify zero-command action delivery after the initial handover, even
    # on stable ground where the old controller would override the actor.
    probe = np.linspace(-.1, .1, 16, dtype=np.float32)
    c.actor.infer_numpy = lambda obs: probe[None, :]
    c.await_motion = False
    c.motion_start = c.elapsed-2.
    for _ in range(100):
        c.policy_step()
    assert c.state == State.RL and c.park == 0.
    np.testing.assert_allclose(c.target, DEFAULT+LEG_ACTION_SCALE*probe[TO_MOTOR][:12])
    np.testing.assert_allclose(c.wheel, WHEEL_TARGET_LIMIT*probe[TO_MOTOR][12:])
    print("PASS raw MLP and zero-command motor targets")


if __name__ == "__main__":
    check(sys.argv[1])
