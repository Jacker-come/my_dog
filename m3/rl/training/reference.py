"""Reward-only command reference. Kept separate from runner configuration."""

import torch

from common.scene.terrain import _mask
from ...env.locomotion.driving import COMMAND


class Reference:
    """Measure drift in the frame at the start of each pure command."""

    def __init__(self, xy):
        self.start = xy.clone()
        self.direction = torch.zeros_like(xy[:, 0])
        self.released = self.direction.clone()
        self.heading = self.direction.clone()
        self.age = self.direction.clone()
        self.filtered = xy.new_zeros((len(xy), 3))
        self.tick = -1

    def update(self, stick, xy, heading, twist, reset, dt):
        axis = stick.abs().argmax(1)
        sign = stick.gather(1, axis[:, None]).squeeze(1).sign()
        direction = sign * (axis + 1)
        changed = (direction != self.direction) | reset
        self.released = torch.where(changed, self.direction.abs(), self.released)
        self.released.masked_fill_(reset, 0.)
        self.direction.copy_(direction)
        self.start = torch.where(changed[:, None], xy, self.start)
        self.heading = torch.where(changed, heading, self.heading)
        self.age = torch.where(changed, 0., self.age + dt)
        self.filtered = torch.where(changed[:, None], 0., self.filtered.lerp(twist, dt / (.16 + dt)))
        x, y = (xy - self.start).unbind(1)
        self.forward = x * self.heading.cos() + y * self.heading.sin()
        delta = heading - self.heading
        self.yaw = torch.atan2(delta.sin(), delta.cos())
        self.radius = (xy - self.start).norm(dim=1)
        self.ready = ((self.age - .20) / .35).clamp(0, 1)


def reference(env):
    data = env.scene['robot'].data
    xy = data.root_link_pos_w[:, :2]
    if not hasattr(env, 'precision_ref'):
        env.precision_ref = Reference(xy)
    ref = env.precision_ref
    if ref.tick != env.common_step_counter:
        cmd = env.command_manager.get_term(COMMAND)
        twist = torch.cat((data.root_link_lin_vel_b[:, :2], data.root_link_ang_vel_b[:, 2:3]), 1)
        ref.update(cmd.stick, xy, data.heading_w, twist, env.episode_length_buf <= 1, env.step_dt)
        ref.flat = _mask(env, "flat")
        ref.tick = env.common_step_counter
    return ref
