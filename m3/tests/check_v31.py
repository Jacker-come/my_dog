"""Synthetic acceptance checks for V31 ground-shuffle flat training and stair mask."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import m3.rl.versions.shuffle as v31


class _FakeEnv:
    def __init__(self, n=1):
        self.num_envs = n
        self.device = torch.device("cpu")
        self.step_dt = 0.02
        self.episode_length_buf = torch.full((n,), 5, dtype=torch.long)
        self.common_step_counter = 1
        self.scene = {"robot": SimpleNamespace(data=SimpleNamespace(joint_vel=torch.zeros(n, 16)))}
        self.action_manager = SimpleNamespace(action=torch.zeros(n, 16))
        wheels = SimpleNamespace(
            target_ids=torch.tensor([12, 13, 14, 15]), raw_action=torch.zeros(n, 4),
            policy_action=torch.zeros(n, 4), sent=torch.zeros(n, 4),
        )
        self.action_manager.get_term = lambda name: wheels
        self.wheels = wheels


def _state_for(cmd):
    env = _FakeEnv()
    x = torch.tensor([cmd], dtype=torch.float32)
    old = (v31.requested_command, v31._mask, v31.contact_observation, v31.turn_threshold)
    v31.requested_command = lambda _env: x
    v31._mask = lambda env, name: torch.ones(env.num_envs, dtype=torch.bool) if name == "flat" else torch.zeros(env.num_envs, dtype=torch.bool)
    v31.contact_observation = lambda _env: torch.ones(env.num_envs, 4)
    v31.turn_threshold = lambda _env: 0.08
    try:
        env.shuffle_state = v31.ShuffleState(env)
        env.shuffle_state.tick = env.common_step_counter - 1
        env.shuffle_state.update(env)
        return env
    finally:
        v31.requested_command, v31._mask, v31.contact_observation, v31.turn_threshold = old


def test_masks_without_lift():
    s = _state_for((0.0, 0.3, 0.0)).shuffle_state
    assert bool(s.lateral) and not bool(s.turn) and bool(s.flat)
    assert not s.ground.eq(False).any()
    s = _state_for((0.0, 0.0, 0.6)).shuffle_state
    assert bool(s.turn) and not bool(s.lateral)
    s = _state_for((0.3, 0.0, 0.0)).shuffle_state
    assert bool(s.straight) and not bool(s.lateral)
    print('ground-contact lateral/turn/straight masks PASS')


def test_wheel_quiet_and_reliance():
    env = _FakeEnv()
    env.wheels.policy_action[:] = 0.0
    assert torch.allclose(v31._wheel_quiet(env), torch.ones(1), atol=1e-6)
    env.wheels.policy_action[:] = 2.0
    assert float(v31._wheel_quiet(env).max()) < 0.01

    env.shuffle_state = SimpleNamespace(
        tick=env.common_step_counter, flat=torch.tensor([True]),
        lateral=torch.tensor([True]), turn=torch.tensor([False]),
        ground=torch.ones(1, 4, dtype=torch.bool),
    )
    env.wheels.policy_action[:] = 0.8
    rely = v31.wheel_reliance(env)
    assert float(rely) > 0.5, rely
    env.shuffle_state.lateral = torch.tensor([False])
    env.shuffle_state.turn = torch.tensor([False])
    assert float(v31.wheel_reliance(env)) == 0.0
    print('wheel-quiet gate and lateral/turn wheel reliance PASS')


def test_stair_anchor_mask():
    teacher = object.__new__(v31.StairTeacher)
    teacher.symmetry = None
    teacher.weight = 10.0
    teacher.teacher = lambda x: torch.zeros((x.shape[0], 16))
    actor = SimpleNamespace(output_mean=torch.tensor([[1.0]*16, [0.0]*16, [1.0]*16]))
    obs = {
        "actor": torch.zeros(3, 315),
        "loss_mask": torch.tensor([[1.0], [0.0], [1.0]]),
    }
    batch = SimpleNamespace(observations=obs)
    loss = teacher.compute_loss(actor, batch, 3)
    # Only the two stair rows contribute error=1.1; flat row excluded: 10 * 1.1.
    assert torch.isclose(loss, torch.tensor(11.0)), loss
    print('stair-only teacher mask PASS')


if __name__ == "__main__":
    test_masks_without_lift()
    test_wheel_quiet_and_reliance()
    test_stair_anchor_mask()
    print("PASS V31 ground-shuffle masks, wheel gate and stair teacher")
