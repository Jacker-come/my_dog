"""Training-only V25 objectives. Legacy base layer used by V28/V30; keep for reproducibility."""
import torch
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from ...env.locomotion.driving import COMMAND
from ...env.locomotion.hybrid import nominal_wheel_xy, wheel_centers_body
from ..training.policy_training import configure_policy_training
from ..training.precision import reference
from ...spec.robot import FRONT_WHEEL_X, REAR_WHEEL_X


def maneuver_onset(env):
    """Track the ramp from rest or reversal, allowing real braking time."""
    r = reference(env)
    cmd = env.command_manager.get_term(COMMAND).request
    d = env.scene["robot"].data
    side = r.direction.abs() == 2
    sign = r.direction.sign()
    target = torch.where(side, cmd[:, 1], cmd[:, 2]) * sign
    actual = torch.where(side, d.root_link_lin_vel_b[:, 1], d.root_link_ang_vel_b[:, 2]) * sign
    # Dense bounded improvement over standing still. No incentive to overshoot.
    scale = torch.where(side, .13, .17)
    gain = (target.abs() - (actual-target).abs()) / scale
    drift = torch.where(side, r.forward.abs(), r.radius)
    stray = ((drift-.012).clamp_min(0)/.055).square()
    lean = ((d.projected_gravity_b[:, :2].norm(dim=1)-.07).clamp_min(0)/.10).square()
    active = r.flat & (side | (r.direction.abs()==3)) & (target > 0)
    fade = ((1.15-r.age)/.45).clamp(0, 1)
    return active * fade * (gain.tanh() - .30*stray.clamp_max(2) - .25*lean.clamp_max(2))


def ascent_balance(env):
    """Allow normal stair pitch, charge excess pitch and fast rocking independently."""
    s = env.stair_progress
    d = env.scene["robot"].data
    active = s.ascend & ~s.descending & (s.climbing | s.front_ready | s.platform)
    # sin(18 degrees) on stairs. Tighten only after all wheels reach the top.
    limit = torch.where(s.platform & s.summit, .17, .309)
    excess = (d.projected_gravity_b[:, 0].abs()-limit).clamp_min(0)/.105
    rocking = (d.root_link_ang_vel_b[:, 1].abs()-.60).clamp_min(0)/.60
    return active * (excess.square().clamp_max(3) + .40*rocking.square().clamp_max(2))


def loaded_span(env):
    """Avoid bunching and stretching without forcing an airborne leg into position."""
    s = env.stair_progress
    x = wheel_centers_body(env, s.wheels)[:, :, 0]
    gap = x[:, :2] - x[:, 2:]
    error = ((gap-(FRONT_WHEEL_X-REAR_WHEEL_X)).abs()-.065).clamp_min(0)
    planted = s.support[:, :2] & s.support[:, 2:]
    active = s.ascend & ~s.descending & (s.climbing | s.front_ready)
    return active * (planted*(error/.065).square().clamp_max(3)).amax(1)


def backward_posture(env):
    """Penalize collapsed or asymmetric wheel layout while reversing level."""
    r = reference(env)
    data = env.scene["robot"].data
    centers = wheel_centers_body(env, env.stair_progress.wheels)
    off_x = centers[..., 0] - nominal_wheel_xy(centers)[..., 0]
    height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    drop = ((.313 - height).clamp_min(0) - .006).clamp_min(0) / .035
    tilt = (data.projected_gravity_b[:, :2].abs() - .025).clamp_min(0) / .075
    reach = (off_x.abs() - .08).clamp_min(0) / .08
    pair = ((off_x[:, ::2] - off_x[:, 1::2]).abs() - .07).clamp_min(0) / .07
    front_rear = ((off_x[:, :2] - off_x[:, 2:]).abs() - .10).clamp_min(0) / .09
    cost = (drop.square() + tilt.square().sum(1) + reach.square().mean(1)
            + pair.square().mean(1) + .5 * front_rear.square().mean(1))
    active = r.flat.float() * (r.direction == -1).float() * r.ready
    return active * (torch.sqrt(1. + cost) - 1.)


def backward_tracking(env):
    """Match backward speed and suppress drift while reversing level."""
    r = reference(env)
    cmd = env.command_manager.get_term(COMMAND).request
    err = (r.filtered[:, 0] - cmd[:, 0]) / .11
    drift = r.filtered[:, 1] / .08
    yaw = r.filtered[:, 2] / .12
    cost = err.square() + drift.square() + yaw.square()
    active = r.flat.float() * (r.direction == -1).float() * r.ready * (cmd[:, 0] < -.05).float()
    return active * (torch.sqrt(1. + cost) - 1.)


def configure_v25(cfg):
    configure_policy_training(cfg)
    for fn, weight in ((maneuver_onset, 1.65), (ascent_balance, -1.05), (loaded_span, -.60),
                       (backward_posture, -2.00), (backward_tracking, -1.00)):
        cfg.rewards[fn.__name__] = RewardTermCfg(func=fn, weight=weight)
    cfg.rewards["turn_translation"].weight = -1.50
    cfg.rewards["maneuver_accuracy"].weight = 2.45
    cfg.rewards["rear_catch_up"].weight = .45
    # Startup variation only in the training simulator. Never raise rated torque.
    cfg.events["motor_capacity"] = EventTermCfg(
        func=dr.effort_limits, mode="startup",
        params={"operation": "scale", "effort_limit_range": (.92, 1.),
                "asset_cfg": SceneEntityCfg("robot", actuator_ids=[0, 1])})
    for actuator in cfg.scene.entities["robot"].articulation.actuators:
        actuator.delay_max_lag = 2
        actuator.delay_update_period = 400
