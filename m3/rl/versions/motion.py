"""Shared motion sampling and velocity scoring for blind training."""

import torch

from ..training.reference import reference
from . import shuffle
from .lateral import StartCfg, StartJoystick


class MotionJoystick(StartJoystick):
    def _resample_command(self, ids):
        super()._resample_command(ids)
        # Physical angular speeds, after Xbox scaling. Keep the sustained stair commands.
        # More uninterrupted lateral holds without using terrain to choose commands.
        lateral = self.desired[ids, 1].abs() > 0.05
        u = torch.rand_like(self.time_left[ids])
        hold = lateral & (u < 0.35)
        self.time_left[ids] = torch.where(hold, 14.0 + 10.0 * u, self.time_left[ids])
        self.pause_at[ids] = torch.where(hold, -1.0, self.pause_at[ids])
        turn = self.desired[ids, 2]
        u = torch.rand_like(turn)
        speed = torch.where(u < 0.3, 0.15, torch.where(u < 0.5, 0.225, 0.30))
        self.desired[ids, 2] = turn.sign() * speed


class MotionCfg(StartCfg):
    def build(self, env):
        return MotionJoystick(self, env)


def tracking(env):
    s, r = shuffle.shuffle_state(env), reference(env)
    active = s.flat & (s.turn | s.lateral)
    error = r.filtered - s.cmd
    loss = (error / error.new_tensor([0.05, 0.045, 0.045])).square().sum(1)
    for label, mask in [
        ("left", s.turn & (s.cmd[:, 2] > 0)),
        ("right", s.turn & (s.cmd[:, 2] < 0)),
    ]:
        valid = mask & s.flat & (r.age > 1.0)
        env.extras["log"]["Pivot/" + label + "_error"] = (
            valid * error[:, 2].abs()
        ).sum() / valid.sum().clamp_min(1)
    return active * r.ready / (1 + loss)
