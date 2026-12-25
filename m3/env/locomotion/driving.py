"""Flat-ground command sampling and costs for straight driving and stopping."""

from dataclasses import dataclass

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import SceneEntityCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, wrap_to_pi

from common.scene.terms import COMMAND


class M3VelocityCommand(UniformVelocityCommand):
    cfg: "M3VelocityCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.request = torch.zeros_like(self.vel_command_b)
        self.anchor_xy = torch.zeros_like(self.vel_command_b[:, :2])
        self.anchor_yaw = torch.zeros_like(self.vel_command_b[:, 2])
        self.reanchor = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self.ramp_change = torch.zeros_like(self.anchor_yaw)
        self.pause_at = torch.full_like(self.anchor_yaw, -1.)
        self.crest_pause = torch.zeros_like(self.reanchor)
        self.platform_pause = torch.zeros_like(self.reanchor)
        self.stop_age = torch.zeros_like(self.anchor_yaw)
        self.stop_front = torch.zeros_like(self.anchor_xy)
        self.stop_on_top = torch.zeros_like(self.reanchor)
        self.pause_length = torch.zeros_like(self.anchor_yaw)
        self.resume_speed = torch.zeros_like(self.anchor_yaw)
        self.stop_anchor = torch.zeros_like(self.vel_command_b[:, :2])
        self.stopping = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        previous = self.request[env_ids].abs().amax(dim=1)
        super()._resample_command(env_ids)
        if self.cfg.stop_after_motion_prob:
            stopped_after_motion = (
                (previous > 0.10)
                & (torch.rand_like(previous) < self.cfg.stop_after_motion_prob)
            )
            self.is_standing_env[env_ids] |= stopped_after_motion
        straight_end = self.cfg.rel_straight_envs
        lateral_end = straight_end + self.cfg.rel_lateral_envs
        turn_end = lateral_end + self.cfg.rel_turn_envs
        if turn_end:
            moving_ids = env_ids[~self.is_standing_env[env_ids]]
            mode = torch.rand(len(moving_ids), device=self.device)
            straight = moving_ids[mode < straight_end]
            lateral = moving_ids[(mode >= straight_end) & (mode < lateral_end)]
            turn = moving_ids[(mode >= lateral_end) & (mode < turn_end)]
            self.vel_command_b[straight, 1:] = 0.0
            self.vel_command_b[lateral, 0] = 0.0
            self.vel_command_b[lateral, 2] = 0.0
            self.vel_command_b[turn, :2] = 0.0
            if self.cfg.sample_stairs:
                # Sample both directions equally and keep moving commands outside the parking deadband.
                for ids, axis, low, high in ((straight, 0, 0.18, 0.70), (lateral, 1, 0.12, 0.30),
                                              (turn, 2, 0.25, 0.85)):
                    speed = torch.empty(len(ids), device=self.device).uniform_(low, high)
                    speed = torch.where(torch.rand_like(speed) < 0.45, 0.30, speed)
                    sign = torch.where(torch.rand_like(speed) < 0.5, -1.0, 1.0)
                    self.vel_command_b[ids, axis] = speed * sign
                # Train sustained lateral commands so heading drift cannot hide behind short samples.
                long_lateral = lateral[torch.rand(len(lateral), device=self.device) < 0.30]
                if len(long_lateral):
                    self.time_left[long_lateral] = torch.empty(
                        len(long_lateral), device=self.device
                    ).uniform_(5.0, 8.0)
            self.vel_command_w[moving_ids] = self.vel_command_b[moving_ids]
        if self.cfg.sample_stairs:
            forward = self._course_mask()[env_ids]
            if self.cfg.blind:
                from common.scene.terrain import _mask
                grade = _mask(self._env, "race_grade")[env_ids]
                forward |= grade
            if self.cfg.blind:
                # Include identical sustained forward requests on non-stair terrain.
                forward |= torch.rand(len(env_ids), device=self.device) < 0.20
            course_ids = env_ids[forward]
            self.is_standing_env[course_ids] = False
            self.vel_command_b[course_ids, 0] = torch.empty(len(course_ids), device=self.device).uniform_(0.27, 0.48)
            if self.cfg.blind:
                speed = self.vel_command_b[course_ids, 0]
                self.vel_command_b[course_ids, 0] = torch.where(torch.rand_like(speed) < 0.5, 0.30, speed)
            self.vel_command_b[course_ids, 1:] = 0.0
            self.time_left[course_ids] = 30.0
            if self.cfg.blind:
                from .stairs import _mask
                short = _mask(self._env, "single", "up", "course")[course_ids]
                short &= (self.robot.data.root_link_pos_w[course_ids, 0] - self._env.scene.env_origins[course_ids, 0]) >= -0.15
                self.vel_command_b[course_ids[short & (torch.rand_like(speed) < 0.4)], 0] = 0.30
                # Random operator pauses, independent of absolute position or terrain height.
                self.pause_at[env_ids] = -1.
                self.resume_speed[env_ids] = 0.
                self.crest_pause[env_ids] = False
                self.platform_pause[env_ids] = False
                draw = torch.rand_like(self.time_left[course_ids])
                selected = course_ids[draw < 0.55]
                self.pause_at[selected] = torch.empty_like(self.time_left[selected]).uniform_(1., 11.)
                self.pause_length[selected] = torch.empty_like(self.time_left[selected]).uniform_(0.6, 3.)
                self.resume_speed[selected] = self.vel_command_b[selected, 0]
                target = course_ids[(draw<.25)&_mask(self._env,"up","course")[course_ids]]
                self.crest_pause[target] = True
                self.pause_at[target] = -1.
                # Full courses retain the descent after a deliberate landing stop.
                top = course_ids[(draw >= .55) & (draw < .85) & _mask(self._env, "course")[course_ids]]
                self.ramp_change[env_ids] = 0.
                grade_ids = env_ids[grade]
                changes = grade_ids[torch.rand(len(grade_ids), device=self.device) < 0.4]
                self.pause_at[changes] = -1.
                self.ramp_change[changes] = torch.empty_like(self.time_left[changes]).uniform_(0.20, 0.42)
                self.platform_pause[top] = True
                self.resume_speed[top] = self.vel_command_b[top, 0]
                self.pause_length[top] = torch.empty_like(self.time_left[top]).uniform_(1.5, 3.5)
        self.request[env_ids] = self.vel_command_b[env_ids] * (~self.is_standing_env[env_ids, None])
        self.reanchor[env_ids] = True

    def _update_command(self, env_ids=None) -> None:
        super()._update_command(env_ids)
        if self.cfg.blind and self.cfg.sample_stairs:
            state = getattr(self._env,"stair_progress",None)
            if state is not None:
                front = state.highest[:,:2].amin(1)
                rear = state.highest[:,2:].amin(1)
                trigger = self.crest_pause & (front==3) & (rear<=1)
                self.pause_at = torch.where(trigger,30.-self.time_left,self.pause_at)
                self.crest_pause &= ~trigger
                landed = self.platform_pause & state.platform & (state.support.sum(1) >= 3)
                self.pause_at = torch.where(landed, 30. - self.time_left, self.pause_at)
                self.platform_pause &= ~landed
            elapsed = 30. - self.time_left - self.pause_at
            pause = (elapsed >= 0.) & (elapsed < self.pause_length)
            pause &= ~self.crest_pause
            speed = torch.where(pause, 0., self.resume_speed)
            scheduled = self.pause_at >= 0.
            self.vel_command_b[:, 0] = torch.where(scheduled, speed, self.vel_command_b[:, 0])
            change = (self.ramp_change > 0.) & (self.time_left < 27.)
            self.vel_command_b[:, 0] = torch.where(change, self.ramp_change, self.vel_command_b[:, 0])
        self.request.copy_(self.vel_command_b)

    def apply_replay_target(self, raw: torch.Tensor) -> None:
        self.reanchor |= (raw - self.request).abs().amax(dim=1) > 1e-5
        self.request.copy_(raw)
        self.vel_command_b.copy_(raw)

    def _course_mask(self) -> torch.Tensor:
        if self.cfg.stair_scene:
            from .stairs import _has_stairs
            return _has_stairs(self._env)
        return torch.zeros_like(self.reanchor)


@dataclass(kw_only=True)
class M3VelocityCommandCfg(UniformVelocityCommandCfg):
    rel_straight_envs: float = 0.0
    rel_lateral_envs: float = 0.0
    rel_turn_envs: float = 0.0
    stop_after_motion_prob: float = 0.0
    stair_scene: bool = False
    sample_stairs: bool = False
    blind: bool = False

    def build(self, env: ManagerBasedRlEnv) -> M3VelocityCommand:
        return M3VelocityCommand(self, env)


def _rotate_xy(vector: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    x, y = vector.unbind(dim=1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c * x - s * y, s * x + c * y), dim=1)


def requested_command(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.command_manager.get_term(COMMAND).request


def straight_drive_cost(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize drift and same-side wheel mismatch under straight commands."""
    robot = env.scene[asset_cfg.name]
    local_centers = quat_apply_inverse(
        robot.data.root_link_quat_w[:, None, :].expand(-1, 4, -1),
        robot.data.body_link_pos_w[:, asset_cfg.body_ids, :] - robot.data.root_link_pos_w[:, None, :],
    )
    wheel_vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
    # Wheel ordering is FL, FR, RL, RR.
    track_offset = local_centers[:, :2, 1] - local_centers[:, 2:, 1]
    speed_difference = wheel_vel[:, :2] - wheel_vel[:, 2:]
    skew = (track_offset / 0.05).square().mean(dim=1)
    wheel_mismatch = (speed_difference / 6.0).square().mean(dim=1)
    drift = (robot.data.root_link_lin_vel_b[:, 1] / 0.15).square()
    yaw = (robot.data.root_link_ang_vel_b[:, 2] / 0.20).square()
    return flat_straight(env) * (drift + yaw + 0.5 * skew + 0.5 * wheel_mismatch)


def is_straight_command(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = requested_command(env)
    return (command[:, 0].abs() >= 0.10) & (command[:, 1:].abs().amax(dim=1) <= 0.03)


def is_stop_command(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = requested_command(env)
    return command.abs().amax(dim=1) <= 0.03


def stop_motion_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward keeping the body still while the command is zero."""
    robot = env.scene[asset_cfg.name]
    speed = robot.data.root_link_lin_vel_b[:, :2].norm(dim=1)
    yaw = robot.data.root_link_ang_vel_b[:, 2].abs()
    rolling = robot.data.joint_vel[:, asset_cfg.joint_ids].abs().max(dim=1).values
    quality = (1.0 / (1.0 + speed / 0.03)
               + 1.0 / (1.0 + yaw / 0.03)
               + 1.0 / (1.0 + (rolling / 0.15).square())) / 3.0
    return is_stop_command(env) * quality


def stop_hold_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward holding the stopping position without wheel spin or ground slip."""
    term = env.command_manager.get_term(COMMAND)
    robot = env.scene[asset_cfg.name]
    stop = is_stop_command(env)
    entering = stop & (~term.stopping | (env.episode_length_buf == 0))
    term.stop_anchor.copy_(torch.where(entering[:, None], robot.data.root_link_pos_w[:, :2], term.stop_anchor))
    term.stopping.copy_(stop)
    drift = ((robot.data.root_link_pos_w[:, :2] - term.stop_anchor).norm(dim=1) - 0.001).clamp_min(0.0)
    slide = robot.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1).mean(dim=1)
    quality = (1.0 / (1.0 + drift / 0.02)
               + 1.0 / (1.0 + robot.data.root_link_lin_vel_b[:, :2].norm(dim=1) / 0.03)
               + 1.0 / (1.0 + robot.data.root_link_ang_vel_b[:, 2].abs() / 0.03)
               + 1.0 / (1.0 + (robot.data.joint_vel[:, asset_cfg.joint_ids].abs().amax(dim=1) / 0.15).square())
               + 1.0 / (1.0 + slide / 0.01)) / 5.0
    return stop * quality


def flat_straight(env):
    return is_straight_command(env) & ~env.command_manager.get_term(COMMAND)._course_mask()


def lateral_heading_cost(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Training only. Hold heading and lateral direction during pure sideways commands."""
    term = env.command_manager.get_term(COMMAND)
    data = term.robot.data
    request = term.request
    lateral = ((request[:, 1].abs() > 0.05) & (request[:, 0].abs() < 0.05)
               & (request[:, 2].abs() < 0.03))
    heading_error = wrap_to_pi(data.heading_w - term.anchor_yaw)
    yaw_rate = data.root_link_ang_vel_b[:, 2]
    velocity = _rotate_xy(data.root_link_lin_vel_w[:, :2], -term.anchor_yaw)
    cost = ((heading_error / 0.08).square().clamp(max=4.0)
            + (yaw_rate / 0.08).square().clamp(max=4.0)
            + (velocity[:, 0] / 0.06).square().clamp(max=4.0))
    return lateral * cost


def blind_path_cost(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Training only. Measure drift relative to the start of each translation."""
    term = env.command_manager.get_term(COMMAND)
    data = term.robot.data
    heading = data.heading_w
    term.anchor_yaw.copy_(torch.where(term.reanchor, heading, term.anchor_yaw))
    pos = data.root_link_pos_w[:, :2]
    term.anchor_xy.copy_(torch.where(term.reanchor[:, None], pos, term.anchor_xy))
    term.reanchor.zero_()
    xy = term.request[:, :2]
    speed = xy.norm(dim=1)
    moving = (speed > 0.05) & (term.request[:, 2].abs() < 0.01)
    velocity = _rotate_xy(data.root_link_lin_vel_w[:, :2], -term.anchor_yaw)
    cross = (velocity[:, 1]*xy[:, 0] - velocity[:, 0]*xy[:, 1]) / speed.clamp_min(0.05)
    error = wrap_to_pi(heading - term.anchor_yaw)
    cost = (error / 0.12).square() + (cross / 0.15).square()
    delta = _rotate_xy(pos - term.anchor_xy, -term.anchor_yaw)
    offset = (delta[:, 1]*xy[:, 0] - delta[:, 0]*xy[:, 1]) / speed.clamp_min(0.05)
    drift = ((offset.abs() - 0.035).clamp_min(0) / 0.10).square().clamp(max=2)
    # Allow short lateral weight transfers, but penalize persistent drift.
    climbing = env.stair_progress.climbing
    return moving * torch.where(climbing, 0.80 * cost.clamp(max=4) + drift, cost.clamp(max=4))
