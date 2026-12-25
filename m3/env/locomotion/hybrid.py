"""Short diagonal steps for lateral and turning commands on level ground."""

import math

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from common.scene.terms import WHEEL_CONTACT
from .driving import COMMAND, is_stop_command, flat_straight, requested_command
from ...spec.constants import (
    FRONT_WHEEL_X, REAR_WHEEL_X, STEP_HEIGHT, STEP_PERIOD, SWING_FRACTION,
    TURN_THRESHOLD, WHEEL_GEOMS, WHEEL_HALF_TRACK, WHEEL_RADIUS, WHEEL_TARGET_LIMIT,
)


def _phase(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (env.episode_length_buf * (env.step_dt / STEP_PERIOD)).remainder(1.0)


def turn_threshold(env):
    return getattr(env.command_manager.get_term(COMMAND).cfg, "turn_threshold", TURN_THRESHOLD)


def _stepping(env: ManagerBasedRlEnv) -> torch.Tensor:
    term = env.command_manager.get_term(COMMAND)
    command = term.request if term.cfg.stair_scene else term.command
    return (command[:, 1].abs() > 0.05) | (command[:, 2].abs() > turn_threshold(env))


def phase_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
    angle = _phase(env) * (2.0 * math.pi)
    return torch.stack((angle.sin(), angle.cos()), dim=1) * _stepping(env)[:, None]


def contact_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
    sensor = env.scene[WHEEL_CONTACT]
    indices = [sensor.primary_names.index(name) for name in WHEEL_GEOMS]
    return (sensor.data.found[:, indices] > 0).float()


def air_time_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
    sensor = env.scene[WHEEL_CONTACT]
    indices = [sensor.primary_names.index(name) for name in WHEEL_GEOMS]
    return (sensor.data.current_air_time[:, indices] / 0.25).clamp(0.0, 2.0)


def _step_targets(cycle: torch.Tensor, yaw: torch.Tensor, threshold=TURN_THRESHOLD) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return swing windows, clearance targets and swing progress for FL, FR, RL, RR."""
    diagonal = (cycle[:, None] + cycle.new_tensor((0.0, 0.5, 0.5, 0.0))).remainder(1.0)
    diagonal = diagonal / SWING_FRACTION
    # Left turn: RR is on the outside. It takes two shorter swing windows,
    # staggered so at least two other wheels are scheduled to support the body.
    left_turn = torch.stack((
        (cycle - 0.05).remainder(1.0) / 0.20,
        (cycle - 0.28).remainder(1.0) / 0.20,
        (cycle - 0.68).remainder(1.0) / 0.20,
        (2.0 * cycle).remainder(1.0) / 0.28,
    ), dim=1)
    right_turn = left_turn[:, (1, 0, 3, 2)]
    turn = yaw.abs() > threshold
    to_left = yaw[:, None] > 0.0
    turn_phase = torch.where(to_left, left_turn, right_turn)
    progress = torch.where(turn[:, None], turn_phase, diagonal)
    left_height = cycle.new_tensor((0.035, 0.035, 0.035, 0.025))
    right_height = left_height[[1, 0, 3, 2]]
    height = torch.where(turn[:, None], torch.where(to_left, left_height, right_height), STEP_HEIGHT)
    lift = torch.sin(math.pi * progress.clamp(max=1.0)).clamp_min(0.0)
    return progress < 1.0, height * lift, progress


def step_clearance_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Favor short swing and grounded support under lateral or turning commands."""
    robot = env.scene[asset_cfg.name]
    yaw = env.command_manager.get_command(COMMAND)[:, 2]
    swing, target, progress = _step_targets(_phase(env), yaw, turn_threshold(env))
    lift = torch.sin(math.pi * progress.clamp(max=1.0)).clamp_min(0.0)
    height = robot.data.body_link_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3]
    clearance = (height - WHEEL_RADIUS).clamp_min(0.0)
    grounded = contact_observation(env).bool()
    swing_match = torch.exp(-((clearance - target) / 0.025).square())
    swing_match *= 1.0 - 0.6 * lift * grounded
    support = (grounded.sum(dim=1) >= 2).float()
    return _stepping(env) * support * torch.where(swing, swing_match, grounded.float()).mean(dim=1)


def diagonal_swing_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Reward brief diagonal wheel lifts with at least two supporting wheels."""
    sensor = env.scene[WHEEL_CONTACT]
    indices = [sensor.primary_names.index(name) for name in WHEEL_GEOMS]
    air = sensor.data.current_air_time[:, indices]
    contact = contact_observation(env).bool()
    swing = (air > 0.05) & (air < 0.25) & ~contact
    support = contact.sum(dim=1) >= 2
    return _stepping(env) * support * swing.float().mean(dim=1)


def skid_steer_cost(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize wheel-only sliding on flat ground under lateral or turning commands."""
    robot = env.scene[asset_cfg.name]
    command = requested_command(env)
    turn = (command[:, 2].abs() > turn_threshold(env)) & (command[:, :2].abs().amax(dim=1) < 0.05)
    lateral = (command[:, 1].abs() > 0.05) & (command[:, 0].abs() < 0.05) & (command[:, 2].abs() < 0.10)
    contact = contact_observation(env).bool()
    all_ground = contact.all(dim=1)
    wheel_speed = (robot.data.joint_vel[:, asset_cfg.joint_ids] / 2.0).square().mean(dim=1).clamp(max=4.0)
    yaw_rate = (robot.data.root_link_ang_vel_b[:, 2] / 0.25).square().clamp(max=4.0)
    lateral_speed = (robot.data.root_link_lin_vel_b[:, 1] / 0.15).square().clamp(max=4.0)
    return _stepping(env) * all_ground * (0.5 * wheel_speed + turn * yaw_rate + lateral * lateral_speed)


def stop_stance_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward matching the reference stance while the command is zero."""
    robot = env.scene[asset_cfg.name]
    centers = wheel_centers_body(env, asset_cfg.body_ids)
    nominal = nominal_wheel_xy(centers)
    xy = (centers[..., :2] - nominal).norm(dim=2).mean(dim=1)
    z = (centers[..., 2] + 0.2557).abs().mean(dim=1)
    pair = (centers[:, :2, 0] - centers[:, 2:, 0]).abs().mean(dim=1)
    legs = env.action_manager.get_term("legs")
    q = robot.data.joint_pos[:, legs.target_ids]
    default = robot.data.default_joint_pos[:, legs.target_ids]
    joint = (q - default).abs().mean(dim=1)
    tilt = robot.data.projected_gravity_b[:, :2].norm(dim=1)
    quality = (0.25 / (1.0 + xy / 0.04)
               + 0.15 / (1.0 + z / 0.03)
               + 0.25 / (1.0 + pair / 0.02)
               + 0.15 / (1.0 + joint / 0.12)
               + 0.20 / (1.0 + tilt / 0.03))
    return is_stop_command(env) * quality


def stop_wheel_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward all four wheel joint speeds and commands staying at zero while stopped."""
    robot = env.scene[asset_cfg.name]
    speed = robot.data.joint_vel[:, asset_cfg.joint_ids].abs()
    per_wheel = 1.0 / (1.0 + (speed / 0.08).square())
    worst = 1.0 / (1.0 + (speed.amax(dim=1) / 0.15).square())
    action = env.action_manager.get_term("wheels").raw_action.abs().amax(dim=1)
    action_zero = 1.0 / (1.0 + (action / 0.03).square())
    return is_stop_command(env) * (0.40 * per_wheel.mean(dim=1) + 0.25 * worst + 0.35 * action_zero)

def lateral_gait_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Smoothly reward wheel lift and sideways progress under pure lateral commands."""
    robot = env.scene[asset_cfg.name]
    command = env.command_manager.get_term(COMMAND).request
    lateral = (
        (command[:, 1].abs() > 0.05)
        & (command[:, 0].abs() < 0.05)
        & (command[:, 2].abs() < 0.03)
    )
    height = robot.data.body_link_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3]
    clearance = ((height - WHEEL_RADIUS) / 0.04).clamp(0.0, 1.0).mean(dim=1)
    grounded = contact_observation(env).bool()
    off_ground = (~grounded).float().mean(dim=1)
    actual = robot.data.root_link_lin_vel_b[:, 1]
    progress = (actual * command[:, 1].sign() / 0.18).clamp(0.0, 1.0)
    return lateral * (0.6 * clearance + 0.4 * off_ground + 0.5 * progress)


def loaded_wheel_scrub_cost(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize sideways slip at loaded wheels while allowing longitudinal rolling."""
    robot = env.scene[asset_cfg.name]
    wheel_orientation = robot.data.body_link_quat_w[:, asset_cfg.body_ids]
    axle = torch.zeros_like(wheel_orientation[..., :3])
    axle[..., 1] = 1.0
    lateral = torch.nn.functional.normalize(quat_apply(wheel_orientation, axle)[..., :2], dim=-1)
    wheel_velocity = robot.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]
    scrub = ((wheel_velocity * lateral).sum(dim=-1) / 0.3).square().clamp(max=4.0)
    return _stepping(env) * (scrub * contact_observation(env)).mean(dim=1)


def wheel_centers_body(env: ManagerBasedRlEnv, body_ids) -> torch.Tensor:
    """Return FL, FR, RL, RR wheel centers relative to the base."""
    robot = env.scene["robot"]
    return quat_apply_inverse(
        robot.data.root_link_quat_w[:, None, :].expand(-1, 4, -1),
        robot.data.body_link_pos_w[:, body_ids] - robot.data.root_link_pos_w[:, None, :],
    )


def nominal_wheel_xy(like: torch.Tensor) -> torch.Tensor:
    return like.new_tensor((
        (FRONT_WHEEL_X, WHEEL_HALF_TRACK), (FRONT_WHEEL_X, -WHEEL_HALF_TRACK),
        (REAR_WHEEL_X, WHEEL_HALF_TRACK), (REAR_WHEEL_X, -WHEEL_HALF_TRACK),
    ))


def wheel_placement_cost(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Keep support wheels from tucking under the body and shorten outside-rear reach."""
    centers = wheel_centers_body(env, asset_cfg.body_ids)
    turning = env.command_manager.get_command(COMMAND)[:, 2]
    stepping = _stepping(env)
    minimum = torch.where(stepping, 0.15, 0.17)[:, None]
    side = centers.new_tensor((1.0, -1.0, 1.0, -1.0))
    tuck = ((minimum - centers[:, :, 1] * side).clamp_min(0.0) / 0.05).square()
    support_tuck = (tuck * contact_observation(env)).mean(dim=1)

    left = turning > 0.0
    outside_rear = torch.where(left[:, None], centers[:, 3, :2], centers[:, 2, :2])
    lateral_ref = torch.where(left, -WHEEL_HALF_TRACK, WHEEL_HALF_TRACK)
    rear_ref = torch.stack((torch.full_like(lateral_ref, REAR_WHEEL_X), lateral_ref), dim=1)
    reach = ((outside_rear - rear_ref).norm(dim=1) - 0.07).clamp_min(0.0)
    step_reach = (reach / 0.05).square() * (turning.abs() > turn_threshold(env))
    return support_tuck + 0.35 * step_reach



def parking_pose_cost(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    centers = wheel_centers_body(env, asset_cfg.body_ids)
    nominal_xy = nominal_wheel_xy(centers)
    pair_dx = centers[:, (0, 2), 0] - centers[:, (1, 3), 0]
    alignment = (pair_dx.abs() / 0.10).clamp(max=3.0).mean(dim=1)
    stance = ((centers[..., :2] - nominal_xy).norm(dim=2) / 0.10).clamp(max=3.0).mean(dim=1)
    # Retain longitudinal symmetry during straight driving.
    return 0.35 * flat_straight(env) * alignment


def late_swing_placement_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Guide lifted wheels toward useful lateral and turning footholds."""
    centers = wheel_centers_body(env, asset_cfg.body_ids)
    nominal = nominal_wheel_xy(centers)
    vx, vy, yaw = env.command_manager.get_command(COMMAND).unbind(dim=1)
    _, _, progress = _step_targets(_phase(env), yaw, turn_threshold(env))
    lateral_step = vy[:, None] + yaw[:, None] * nominal[:, 0]
    forward_step = vx[:, None] - yaw[:, None] * nominal[:, 1]
    displacement = 0.18 * torch.stack((forward_step, lateral_step), dim=-1)
    left_outside = (yaw[:, None] > turn_threshold(env)) & (nominal[:, 1] < 0.0)
    right_outside = (yaw[:, None] < -turn_threshold(env)) & (nominal[:, 1] > 0.0)
    outside_rear = (left_outside | right_outside) & (nominal[:, 0] < 0.0)
    displacement *= torch.where(outside_rear[..., None], 0.6, 1.0)
    target = nominal + displacement.clamp(-0.07, 0.07)
    error = (centers[..., :2] - target).square().sum(dim=2)
    late_swing = (progress >= 0.62) & (progress < 1.0)
    return _stepping(env) * (late_swing * torch.exp(-error / 0.055**2)).sum(dim=1)


def supported_steps(env, asset_cfg, side_steps=False):
    robot = env.scene[asset_cfg.name].data
    sensor = env.scene[WHEEL_CONTACT]
    order = [sensor.primary_names.index(name) for name in WHEEL_GEOMS]
    air = sensor.data.current_air_time[:, order]
    short = (air / 0.07).clamp(0, 1) * ((0.28 - air) / 0.08).clamp(0, 1)
    supported = (sensor.data.force[:, order, 2].abs() > 5).sum(1) >= 2
    command = env.command_manager.get_term(COMMAND).request
    lateral, yaw = command[:, 1], command[:, 2]
    offsets = wheel_centers_body(env, asset_cfg.body_ids)
    tangent = torch.stack((-offsets[..., 1], offsets[..., 0]), dim=-1)
    target = yaw[:, None, None] * tangent
    target[..., 1] += lateral[:, None]
    velocity = robot.body_link_lin_vel_w[:, asset_cfg.body_ids] - robot.root_link_lin_vel_w[:, None]
    relative = quat_apply_inverse(robot.root_link_quat_w[:, None].expand(-1, 4, -1), velocity)
    swing = relative[..., :2] - robot.root_link_ang_vel_b[:, None, 2:3] * tangent
    alignment = (swing * target).sum(2) / (0.25 * target.norm(dim=2).clamp_min(0.04))
    if side_steps:
        from common.scene.terrain import _mask
        side = _mask(env,"flat") & (lateral.abs()>.05) & (yaw.abs()<.03) & (command[:,0].abs()<.03)
        cosine = lateral.sign()[:,None]*swing[...,1]/swing.norm(dim=2).clamp_min(.01)
        alignment = alignment * torch.where(side[:,None], cosine.clamp(0,1).square(), 1.)
    progress = torch.maximum(robot.root_link_lin_vel_b[:, 1] * lateral.sign() / 0.16,
                             robot.root_link_ang_vel_b[:, 2] * yaw.sign() / 0.35).clamp(0, 1)
    return _stepping(env) * supported * (0.35 + 0.65 * progress) * (short * alignment.clamp(0, 1)).sum(1)
