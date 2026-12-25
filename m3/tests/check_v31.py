"""Synthetic acceptance checks for V31 stair masking and lateral pair stepping."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import m3.rl.versions.precision_v31 as v31


class _FakeEnv:
    def __init__(self, n=1):
        self.num_envs = n
        self.device = torch.device("cpu")
        self.step_dt = 0.02
        self.episode_length_buf = torch.full((n,), 5, dtype=torch.long)
        self.common_step_counter = 0
        self.scene = {"robot": SimpleNamespace(data=SimpleNamespace(joint_vel=torch.zeros(n, 16)))}
        self.action_manager = SimpleNamespace(action=torch.zeros(n, 16))
        self.stair_progress = SimpleNamespace(wheels=None)


def _mask(env, name):
    return torch.ones(env.num_envs, dtype=torch.bool) if name == "flat" else torch.zeros(env.num_envs, dtype=torch.bool)


def _pair_state(sequence, lateral=0.3, forward_step=0.0):
    """Drive one environment through a list of (airborne, y-offsets, clearance) frames."""
    env = _FakeEnv()
    cmd = torch.tensor([[0.0, lateral, 0.0]])
    xy = torch.tensor([[[0.25, 0.21], [0.25, -0.21], [-0.25, 0.21], [-0.25, -0.21]]])
    ground = torch.ones((1, 4), dtype=torch.bool)
    clear = torch.zeros((1, 4))
    originals = (v31.requested_command, v31._mask, v31.contact_observation, v31.wheel_centers_body, v31._wheel_clearance, v31.turn_threshold)
    v31.requested_command = lambda _env: cmd
    v31._mask = _mask
    v31.turn_threshold = lambda _env: 0.08
    try:
        state = v31.V31State(env)
        drag_peak = torch.zeros(1)
        order_any = False
        dir_peak = 0.0
        sweep_peak = 0.0
        v31.contact_observation = lambda _env: ground.float()
        for air, dy, dz in sequence:
            if air:
                ground[:] = True
                clear.zero_()
                for i in air:
                    ground[0, i] = False
                    clear[0, i] = dz
                if dy:
                    xy[0, air, 1] += dy
                if forward_step:
                    xy[0, air, 0] += forward_step
            else:
                ground[:] = True
                clear.zero_()
            v31.wheel_centers_body = lambda _env, _wheels, _xy=xy: _xy
            v31._wheel_clearance = lambda _env, _clear=clear: _clear
            env.common_step_counter += 1
            state.tick = env.common_step_counter - 1
            state.update(env)
            drag_peak = torch.maximum(drag_peak, state.pair_drag)
            order_any |= bool(state.order_bad.any())
            dir_peak = max(dir_peak, float(state.lateral_dir.max()))
            sweep_peak = max(sweep_peak, float(state.lateral_sweep.max()))
        state.pair_drag = drag_peak
        state.order_bad = torch.tensor([order_any])
        state.dir_peak = dir_peak
        state.sweep_peak = sweep_peak
        return state
    finally:
        (v31.requested_command, v31._mask, v31.contact_observation,
         v31.wheel_centers_body, v31._wheel_clearance, v31.turn_threshold) = originals


def test_pair_gait():
    # Left pair (FL=0, RL=2) steps left together, then right pair (FR=1, RR=3).
    left_lift = [(0, 2)] * 6
    right_lift = [(1, 3)] * 6
    sequence = [(None, 0, 0)] + [(air, 0.006, 0.045) for air in left_lift] + [(None, 0, 0)]
    sequence += [(air, 0.006, 0.045) for air in right_lift] + [(None, 0, 0)]
    s = _pair_state(sequence)
    assert s.pair_credit.max() > 0, s.pair_credit
    print('left/right pair step PASS', s.pair_credit.tolist())

    # A single-leg lift must not earn step credit and must be charged as drag.
    bad = [(None, 0, 0)] + [([0], 0.006, 0.045)] * 6 + [(None, 0, 0)]
    s = _pair_state(bad)
    assert s.pair_credit.max() == 0 and s.pair_drag.max() > 0, (s.pair_credit, s.pair_drag)
    print('unilateral lift penalty PASS')

    # A wrong-order pair (right first) must be penalized.
    sequence = [(None, 0, 0)] + [(air, 0.006, 0.045) for air in right_lift] + [(None, 0, 0)]
    s = _pair_state(sequence)
    assert s.order_bad.any() and s.pair_credit.max() == 0, (s.order_bad, s.pair_credit)
    print('wrong pair order penalty PASS')

    # Right lateral is mirrored: right pair leads, then left pair.
    sequence = [(None, 0, 0)] + [(air, -0.006, 0.045) for air in right_lift] + [(None, 0, 0)]
    sequence += [(air, -0.006, 0.045) for air in left_lift] + [(None, 0, 0)]
    s = _pair_state(sequence, lateral=-0.3)
    assert s.pair_credit.max() > 0 and not s.order_bad.any(), (s.pair_credit, s.order_bad)
    print('right lateral mirrored pair step PASS')

    # Pure left swing scores high; a forward-left diagonal gets no direction credit and is penalized.
    pure = [(None, 0, 0)] + [((0, 2), 0.006, 0.045)] * 6 + [(None, 0, 0)]
    s = _pair_state(pure)
    assert s.dir_peak > 0.4 and s.sweep_peak < 0.2, (s.dir_peak, s.sweep_peak)
    diag = [(None, 0, 0)] + [((0, 2), 0.006, 0.045)] * 6 + [(None, 0, 0)]
    s = _pair_state(diag, forward_step=0.008)
    assert s.dir_peak < 0.2 and s.sweep_peak > 0.5, (s.dir_peak, s.sweep_peak)
    print('lateral swing direction penalty PASS')


def test_stair_anchor_mask():
    from mjlab.managers import RewardTermCfg  # noqa: F401  (import check for config module)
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
    # Only the two stair rows contribute error=1.0; the flat row is excluded.
    assert torch.isclose(loss, torch.tensor(11.0)), loss
    print('stair-only teacher mask PASS')


if __name__ == "__main__":
    test_pair_gait()
    test_stair_anchor_mask()
    print("PASS V31 pair gait and stair-only teacher masks")
