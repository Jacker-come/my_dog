"""V31 flat-ground retraining on top of the V27/V25 stair policy.

Persistence keeps references to two separate goals:
- stairs are preserved with a stair-only teacher anchor;
- flat lateral/turn allows ground-contact leg shuffling and must not rely on
  wheel speed, so all positive flat tracking is gated on near-zero wheel output.
"""

import torch
from mjlab.envs.mdp import dr
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.tasks.velocity import mdp as velocity

from common.scene.terrain import _mask
from ...env.locomotion.driving import COMMAND, requested_command
from ...env.locomotion.hybrid import (
    contact_observation,
    loaded_wheel_scrub_cost,
    nominal_wheel_xy,
    skid_steer_cost,
    supported_steps,
    turn_threshold,
    wheel_centers_body,
)
from ...spec.robot import LEG_JOINTS, WHEEL_RADIUS
from ..training.reference import reference
from ..training.sensor import configure_velocity

STAND_Z = 0.313
STAIR_ANCHOR_WEIGHT = 4.0


class V31State:
    """Per-step reward state. Training scoring only; never enters the actor."""

    def __init__(self, env):
        n, dev = env.num_envs, env.device
        self.tick = -1
        self.ground = torch.ones((n, 4), dtype=torch.bool, device=dev)
        self.alternating = torch.zeros((n, 16), device=dev)
        self.prev_action = None
        self.prev_dq = None
        self.jitter = torch.zeros(n, device=dev)

    def update(self, env):
        cmd = requested_command(env)
        flat = _mask(env, "flat")
        threshold = turn_threshold(env)
        self.flat = flat
        self.cmd = cmd
        self.still = cmd.abs().amax(1) <= 0.03
        self.forward = flat & (cmd[:, 0] > 0.05) & (cmd[:, 1].abs() < 0.03) & (cmd[:, 2].abs() < 0.03)
        self.backward = flat & (cmd[:, 0] < -0.05) & (cmd[:, 1].abs() < 0.03) & (cmd[:, 2].abs() < 0.03)
        self.straight = self.forward | self.backward
        # Pure sideways/turning commands never rely on wheel drive, regardless of terrain.
        self.lateral = (cmd[:, 1].abs() > 0.05) & (cmd[:, 0].abs() < 0.03) & (cmd[:, 2].abs() < 0.03)
        self.turn = (cmd[:, 2].abs() > threshold) & (cmd[:, 0].abs() < 0.03) & (cmd[:, 1].abs() < 0.03)
        self.moving = self.straight | self.lateral | self.turn
        self.ground = contact_observation(env).bool()

        action = env.action_manager.action
        dq = env.scene["robot"].data.joint_vel
        if self.prev_action is None:
            self.prev_action = action.clone()
            self.prev_dq = dq.clone()
        dt = env.step_dt
        valid = env.episode_length_buf > 2
        reset = env.episode_length_buf <= 1
        self.alternating = torch.where(
            valid[:, None], -0.8 * self.alternating + 0.1 * (action - self.prev_action), 0.0
        )
        self.alternating.masked_fill_(reset[:, None], 0.0)
        acc = (dq - self.prev_dq) / dt
        hf = self.alternating.square().mean(1) / 0.0025
        self.jitter = torch.where(
            valid, 0.5 * hf + 0.25 * (acc / 100.0).square().mean(1), 0.0
        ).clamp_max(4.0)
        self.prev_action.copy_(action)
        self.prev_dq.copy_(dq)
        self.tick = env.common_step_counter


def v31_state(env):
    if not hasattr(env, "v31_state"):
        env.v31_state = V31State(env)
    state = env.v31_state
    if state.tick != env.common_step_counter:
        state.update(env)
    return state


def _wheel_quiet(env):
    raw = env.action_manager.get_term("wheels").policy_action.abs().amax(1)
    return 1.0 / (1.0 + (raw / 0.18).square())


def _ground_gate(env):
    """Soft gate that allows a small lift but suppresses stepping-height legs."""
    height = env.scene["robot"].data.body_link_pos_w[:, env.stair_progress.wheels, 2]
    clearance = height - env.scene.env_origins[:, 2:3] - WHEEL_RADIUS
    excess = ((clearance - 0.018).clamp_min(0.0) / 0.020).square()
    return torch.exp(-excess).mean(1)


def v31_last_action(env):
    terms = env.action_manager
    parts = (terms.get_term("legs").policy_action, terms.get_term("wheels").policy_action)
    return torch.cat(tuple(part.clamp(-1., 1.) for part in parts), dim=1)


def v31_linear_tracking(env, std, command_name, **kwargs):
    state = v31_state(env)
    base = velocity.track_linear_velocity(env, std=std, command_name=command_name)
    gate = _wheel_quiet(env) * _ground_gate(env)
    return base * torch.where(state.lateral, gate, 1.0)


def v31_yaw_tracking(env, std, command_name, **kwargs):
    state = v31_state(env)
    base = velocity.track_angular_velocity(env, std=std, command_name=command_name)
    gate = _wheel_quiet(env) * _ground_gate(env)
    return base * torch.where(state.turn, gate, 1.0)


def v31_velocity_error(env):
    state = v31_state(env)
    r = reference(env)
    cmd = state.cmd
    active = state.lateral | state.turn | (state.flat & state.straight)
    straight = ((r.filtered[:, 0] - cmd[:, 0]) / 0.10).square() + (r.filtered[:, 1] / 0.08).square() + (r.filtered[:, 2] / 0.12).square()
    lateral = ((r.filtered[:, 1] - cmd[:, 1]) / 0.07).square() + (r.filtered[:, 0] / 0.08).square() + (r.filtered[:, 2] / 0.12).square()
    turn = ((r.filtered[:, 2] - cmd[:, 2]) / 0.12).square() + (r.filtered[:, 0] / 0.06).square() + (r.filtered[:, 1] / 0.06).square()
    cost = torch.where(state.straight, straight, torch.where(state.lateral, lateral, turn))
    gate = torch.where(state.lateral | state.turn, _wheel_quiet(env), torch.ones_like(active))
    return active.float() * r.ready * gate * (torch.sqrt(1.0 + cost) - 1.0).clamp_max(4.0)


def v31_straight_posture(env):
    state = v31_state(env)
    r = reference(env)
    active = state.flat & (r.direction.abs() <= 1)
    data = env.scene["robot"].data
    z = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    z_err = ((z - STAND_Z).abs() - 0.004).clamp_min(0.0) / 0.02
    vz = data.root_link_lin_vel_w[:, 2] / 0.08
    gravity = data.projected_gravity_b[:, :2]
    tilt = ((gravity.abs() - 0.025).clamp_min(0.0) / 0.06).square().sum(1)
    xy = wheel_centers_body(env, env.stair_progress.wheels)[..., :2]
    nominal = nominal_wheel_xy(xy)
    axle_dx = (xy[:, 0, 0] - xy[:, 1, 0]).abs() + (xy[:, 2, 0] - xy[:, 3, 0]).abs()
    side_dy = (xy[:, 0, 1] - xy[:, 2, 1]).abs() + (xy[:, 1, 1] - xy[:, 3, 1]).abs()
    offset = ((xy - nominal).abs() - 0.015).clamp_min(0.0) / 0.05
    sent = env.action_manager.get_term("legs").sent.reshape(env.num_envs, 4, 3)
    symmetry = ((sent[:, [0, 2], 1:] - sent[:, [1, 3], 1:]).square().mean((1, 2))) / 0.02**2
    cost = (
        z_err.square() + vz.square() + tilt
        + ((axle_dx - 0.012).clamp_min(0.0) / 0.05).square()
        + ((side_dy - 0.012).clamp_min(0.0) / 0.05).square()
        + 0.5 * offset.square().mean((1, 2))
        + 0.35 * symmetry
    )
    return active.float() * r.ready * cost.clamp_max(5.0)


def v31_turn_drift(env):
    state = v31_state(env)
    r = reference(env)
    active = state.turn
    radius = (r.radius - 0.020).clamp_min(0.0) / 0.04
    speed = r.filtered[:, :2].norm(dim=1) / 0.05
    return active.float() * r.ready * (torch.sqrt(1.0 + radius.square() + speed.square()) - 1.0).clamp_max(5.0)


def v31_pivot_start(env):
    state = v31_state(env)
    r = reference(env)
    active = state.turn & (r.age < 1.5)
    drift = (r.radius - 0.015).clamp_min(0.0) / 0.05
    back = (-r.forward - 0.006).clamp_min(0.0) / 0.035
    return active.float() * (drift.square() + back.square()).clamp_max(4.0)


def v31_flat_progress(env):
    state = v31_state(env)
    r = reference(env)
    active = state.lateral | state.turn
    lateral = r.filtered[:, 1] * state.cmd[:, 1].sign() / 0.30
    turn = r.filtered[:, 2] * state.cmd[:, 2].sign() / 0.30
    progress = torch.where(state.lateral, lateral, turn).clamp(0.0, 1.0)
    return active.float() * r.ready * _wheel_quiet(env) * _ground_gate(env) * progress


def v31_shuffle_effort(env):
    """Credit grounded leg shuffling; no lift, pairing or leg order is required."""
    state = v31_state(env)
    r = reference(env)
    active = state.lateral | state.turn
    data = env.scene["robot"].data
    wheels = env.stair_progress.wheels
    centers = wheel_centers_body(env, wheels)
    motion = data.body_link_lin_vel_w[:, wheels] - data.root_link_lin_vel_w[:, None]
    relative = quat_apply_inverse(
        data.root_link_quat_w[:, None, :].expand(-1, 4, -1), motion
    )
    side_y = -state.cmd[:, 1].sign()[:, None].expand_as(relative[:, :, 0])
    side = torch.stack((torch.zeros_like(relative[:, :, 0]), side_y), dim=-1)
    yaw_sign = state.cmd[:, 2].sign()[:, None, None]
    tangent = torch.stack((centers[:, :, 1], -centers[:, :, 0]), dim=-1) * yaw_sign
    tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(0.05)
    direction = torch.where(state.lateral[:, None, None], side, tangent)
    along = (relative[:, :, :2] * direction).sum(-1) / 0.20
    perp_dir = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
    perp = (relative[:, :, :2] * perp_dir).sum(-1) / 0.20
    quality = (along.clamp(-1.0, 1.0) - 0.5 * perp.abs().clamp(0.0, 1.0)).clamp(-1.0, 1.0)
    support = state.ground.float()
    supported = (quality * support).sum(1) / support.sum(1).clamp_min(1.0)
    return active.float() * r.ready * _wheel_quiet(env) * _ground_gate(env) * supported


def _leg_excursion(env):
    """Horizontal wheel-center motion relative to a slow per-leg baseline."""
    state = v31_state(env)
    if getattr(state, "geom_tick", -1) != env.common_step_counter:
        centers = wheel_centers_body(env, env.stair_progress.wheels)[..., :2]
        if not hasattr(state, "center_base"):
            state.center_base = centers.clone()
        reset = env.episode_length_buf <= 1
        state.center_base = torch.where(reset[:, None, None], centers, state.center_base)
        state.center_base = state.center_base + 0.05 * (centers - state.center_base)
        state.center_delta = centers - state.center_base
        state.geom_tick = env.common_step_counter
    return state.center_delta


def v31_flat_contact_hold(env):
    state = v31_state(env)
    active = state.flat & (state.lateral | state.turn)
    wheels = env.stair_progress.wheels
    height = env.scene["robot"].data.body_link_pos_w[:, wheels, 2]
    clearance = height - env.scene.env_origins[:, 2:3] - WHEEL_RADIUS
    excess = (clearance - 0.018).clamp_min(0.0) / 0.020
    cost = excess.square() + 0.3 * excess
    return active.float() * cost.mean(1).clamp_max(6.0)


def v31_leg_direction(env):
    """Keep each leg's small shuffle aligned with the command direction."""
    state = v31_state(env)
    r = reference(env)
    active = state.lateral | state.turn
    centers = wheel_centers_body(env, env.stair_progress.wheels)[..., :2]
    nominal = nominal_wheel_xy(centers)[..., :2]
    delta = _leg_excursion(env)
    lateral_along = delta[..., 1]
    lateral_perp = delta[..., 0]
    radial = nominal / nominal.norm(dim=-1, keepdim=True).clamp_min(0.05)
    tangent = torch.stack((-radial[..., 1], radial[..., 0]), dim=-1)
    turn_along = (delta * tangent).sum(-1)
    turn_perp = (delta * radial).sum(-1)
    along = torch.where(state.lateral[:, None], lateral_along, turn_along)
    perp = torch.where(state.lateral[:, None], lateral_perp, turn_perp)
    perp_cost = (((perp.abs() - 0.020).clamp_min(0.0) / 0.030).square()).mean(1)
    along_cost = (((along.abs() - 0.040).clamp_min(0.0) / 0.030).square()).mean(1)
    return active.float() * r.ready * (perp_cost + along_cost).clamp_max(8.0)


def v31_lateral_yaw_drift(env):
    state = v31_state(env)
    r = reference(env)
    data = env.scene["robot"].data
    active = state.lateral
    heading = (r.yaw / 0.12).square().clamp_max(4.0)
    rate = (data.root_link_ang_vel_b[:, 2] / 0.25).square().clamp_max(4.0)
    forward = (r.filtered[:, 0] / 0.10).square().clamp_max(4.0)
    return active.float() * r.ready * (heading + 0.4 * rate + forward).clamp_max(4.0)


def v31_limb_phase_balance(env):
    state = v31_state(env)
    r = reference(env)
    active = state.lateral | state.turn
    delta = _leg_excursion(env)
    if not hasattr(state, "phase_prev"):
        state.phase_prev = delta.clone()
    reset = env.episode_length_buf <= 1
    prev = torch.where(reset[:, None, None], delta, state.phase_prev)
    rate = (delta - prev) / env.step_dt
    state.phase_prev = delta.detach().clone()
    motion = torch.cat((delta, rate / 2.5), dim=-1)
    amp = motion.norm(dim=-1)
    mean_amp = amp.mean(1)
    amp_cost = ((amp - mean_amp[:, None]) / 0.05).square().mean(1).clamp_max(4.0)
    moving = (mean_amp / 0.015).clamp(0.0, 1.0)
    vec = motion / amp[..., None].clamp_min(1e-4)
    pairs = ((0, 2), (1, 3), (0, 1), (2, 3))
    mismatch = sum((1.0 - (vec[:, i] * vec[:, j]).sum(-1)).clamp(0.0, 2.0) for i, j in pairs) / len(pairs)
    phase_quality = (1.0 - 0.5 * mismatch).clamp(0.0, 1.0)
    amp_quality = 1.0 / (1.0 + amp_cost)
    return active.float() * r.ready * moving * phase_quality * amp_quality


def v31_wheel_reliance(env):
    state = v31_state(env)
    active = state.lateral | state.turn
    raw = env.action_manager.get_term("wheels").policy_action.abs()
    # Linear + quadratic keeps a gradient toward zero even at small wheel output.
    cost = raw.mean(1) + raw.square().mean(1)
    return active.float() * cost


def v31_jitter(env):
    state = v31_state(env)
    return state.flat.float() * state.jitter


def v31_flat_tilt(env):
    state = v31_state(env)
    data = env.scene["robot"].data
    tilt = ((data.projected_gravity_b[:, :2].abs() - 0.035).clamp_min(0.0) / 0.07)
    return (state.flat & state.moving).float() * tilt.square().sum(1).clamp_max(4.0)


def v31_skid_steer(env, asset_cfg, **kwargs):
    state = v31_state(env)
    active = (state.lateral | state.turn).float()
    return skid_steer_cost(env, asset_cfg) * (1.0 - active)


def v31_loaded_scrub(env, asset_cfg, **kwargs):
    state = v31_state(env)
    active = (state.lateral | state.turn).float()
    return loaded_wheel_scrub_cost(env, asset_cfg) * (1.0 - active)


def v31_step_clearance(env, asset_cfg, **kwargs):
    state = v31_state(env)
    active = (state.lateral | state.turn).float()
    return supported_steps(env, asset_cfg) * (1.0 - active)


def v31_command_error(env, **kwargs):
    from ...env.locomotion.stairs import command_error
    state = v31_state(env)
    active = (state.lateral | state.turn).float()
    return command_error(env) * (1.0 - active)


def v31_yaw_oscillation(env, **kwargs):
    from ...env.locomotion.stairs import yaw_oscillation
    state = v31_state(env)
    active = (state.lateral | state.turn).float()
    return yaw_oscillation(env) * (1.0 - active)


class StairTeacher:
    """Imitation loss only on samples collected from stair terrain columns."""

    use_mirror_loss = True
    mirror_loss_coeff = 1.0
    weight = STAIR_ANCHOR_WEIGHT

    def __init__(self, symmetry, source, device, env):
        from ...runtime.deploy.policy import Actor
        self.symmetry = symmetry
        if symmetry is not None:
            symmetry.use_data_augmentation = True
            symmetry.mirror_loss_coeff = 1.0
        self.teacher = Actor(source).to(device).requires_grad_(False)
        if self.teacher.task != "M3-Precision":
            raise ValueError("V31 needs an M3-Precision stair teacher")
        self.env = env

    def augment_batch(self, batch, original_batch_size):
        if self.symmetry is not None:
            self.symmetry.augment_batch(batch, original_batch_size)

    def compute_loss(self, actor, batch, original_batch_size):
        obs = batch.observations
        x = obs["actor"][:original_batch_size]
        mean = actor.output_mean[:original_batch_size]
        if "loss_mask" not in obs.keys():
            raise ValueError("V31 needs the training-only loss_mask observation")
        mask = obs["loss_mask"][:original_batch_size].reshape(-1).float()
        # Preserve stairs for straight/idle commands; side/turn commands are
        # retrained as wheel-free ground shuffles on every surface.
        cmd = x[:, 42:45]
        side = (cmd[:, 1].abs() > 0.05) & (cmd[:, 0].abs() < 0.03) & (cmd[:, 2].abs() < 0.03)
        turn = (cmd[:, 2].abs() > 0.08) & (cmd[:, 0].abs() < 0.03) & (cmd[:, 1].abs() < 0.03)
        mask = mask * (~(side | turn)).float()
        with torch.no_grad():
            target = self.teacher(x)
        error = ((mean.clamp(-1, 1) - target).square() + 0.1 * (mean - target).square()).mean(1)
        anchor = (error * mask).sum() / mask.sum().clamp_min(1.0)
        if self.symmetry is None:
            return self.weight * anchor
        mirror = self.symmetry.compute_loss(actor, batch, original_batch_size)
        return 2.0 * self.symmetry.mirror_loss_coeff * mirror + self.weight * anchor


def _randomization(cfg):
    cfg.events["wheel_friction"].params["ranges"] = (0.5, 1.5)
    cfg.events["motor_capacity"] = EventTermCfg(
        func=dr.effort_limits, mode="startup",
        params={"operation": "scale", "effort_limit_range": (0.85, 1.0),
                "asset_cfg": SceneEntityCfg("robot", actuator_ids=[0, 1])},
    )
    cfg.events["encoder_bias"].params["bias_range"] = (-0.02, 0.02)
    cfg.events["base_com"].params["ranges"] = {
        0: (-0.02, 0.02), 1: (-0.015, 0.015), 2: (-0.01, 0.01),
    }
    cfg.events["leg_response"] = EventTermCfg(
        func=dr.pd_gains, mode="startup",
        params=dict(asset_cfg=SceneEntityCfg("robot", actuator_ids=[0, 1]),
                    kp_range=(0.90, 1.10), kd_range=(0.90, 1.10)),
    )
    cfg.events["dry_friction"] = EventTermCfg(
        func=dr.joint_friction, mode="startup",
        params=dict(asset_cfg=SceneEntityCfg("robot", joint_names=LEG_JOINTS),
                    ranges=(0.3, 0.7)),
    )
    cfg.events["payload"] = EventTermCfg(
        func=dr.pseudo_inertia, mode="startup",
        params=dict(asset_cfg=SceneEntityCfg("robot", body_names=("base",)),
                    alpha_range=(-0.0526, 0.0476)),
    )
    for motor in cfg.scene.entities["robot"].articulation.actuators:
        motor.delay_max_lag = 4
        motor.delay_update_period = 400


class V31Joystick:
    """Precision joystick that spends more time on pure sideways and turning commands."""

    def _resample_command(self, env_ids):
        from ..training.precision import PrecisionJoystick
        PrecisionJoystick._resample_command(self, env_ids)
        count = len(env_ids)
        draw = torch.rand((count, 3), device=self.device)
        command = self.desired[env_ids]
        pure_x = (command[:, 0].abs() > 0.03) & (command[:, 1:].abs().amax(1) < 0.03)
        sustained_forward = pure_x & (self.time_left[env_ids] > 20.0)
        standing = command.abs().amax(1) < 0.03
        # Keep straight/reverse sampling; only use half of long forward holds
        # and half of standing samples for extra side/turn practice.
        convert = (standing | sustained_forward) & (draw[:, 0] < 0.5)
        if convert.any():
            ids = env_ids[convert]
            lateral = draw[:, 1][convert] < 0.5
            sign = torch.where(draw[:, 2][convert] < 0.5, -1.0, 1.0)
            goal = torch.zeros_like(command[convert])
            goal[:, 1] = torch.where(lateral, sign, 0.0) * 0.30
            goal[:, 2] = torch.where(lateral, 0.0, sign) * 0.30
            self.desired[ids] = goal
            self.time_left[ids] = 4.0 + 3.0 * draw[:, 0][convert]
            self.pause_at[ids] = -1.0
            self.reanchor[ids] = True


def configure_v31(cfg):
    """Flat V31 configuration: wheel-quiet flat tracking, ground leg shuffling."""
    from ..training.transfer import configure_transfer
    configure_transfer(cfg)
    for group in cfg.observations.values():
        group.terms["last_action"].func = v31_last_action
    if COMMAND in cfg.commands:
        from ..training.precision import PrecisionCfg, PrecisionJoystick

        class V31JoystickImpl(V31Joystick, PrecisionJoystick):
            pass

        class V31Cfg(PrecisionCfg):
            def build(self, env):
                return V31JoystickImpl(self, env)

        cfg.commands[COMMAND].__class__ = V31Cfg
    _randomization(cfg)
    cfg.train_loss_mask = True
    cfg.train_loss_mask_flat = True
    sub = cfg.scene.terrain.terrain_generator.sub_terrains
    for name, delta in (("flat", 0.10), ("blocks", -0.05), ("ramp", -0.05)):
        if name in sub:
            sub[name].proportion += delta

    for name in (
        "lateral_gait", "step_wheels", "phase_gait", "flat_active_lift",
        "diagonal_swing", "side_swing_x", "side_swing_direction", "step_coverage",
        "flat_height_transition", "rolling_height", "axis_tracking", "lateral_line",
        "pivot_center", "pivot_drift", "brake_distance", "stop_wobble",
        "maneuver_progress", "straight_balance", "stance_transfer", "turn_translation",
        "lateral_heading",
    ):
        cfg.rewards.pop(name, None)

    if "step_clearance" in cfg.rewards:
        cfg.rewards["step_clearance"].func = v31_step_clearance
    if "skid_steer" in cfg.rewards:
        cfg.rewards["skid_steer"].func = v31_skid_steer
    if "loaded_wheel_scrub" in cfg.rewards:
        cfg.rewards["loaded_wheel_scrub"].func = v31_loaded_scrub
    if "command_error" in cfg.rewards:
        cfg.rewards["command_error"].func = v31_command_error
    if "yaw_oscillation" in cfg.rewards:
        cfg.rewards["yaw_oscillation"].func = v31_yaw_oscillation

    weights = {
        "linear_tracking": 4.0,
        "yaw_tracking": 2.5,
        "stop_hold": 4.8,
        "idle_motion": -1.2,
        "straight_drive": -0.8,
        "action_rate": -0.08,
        "flat_wheel_sync": -1.2,
        "flat_leg_retraction": -1.2,
        "stance_width": -1.2,
    }
    for name, weight in weights.items():
        if name in cfg.rewards:
            cfg.rewards[name].weight = weight
    cfg.rewards["linear_tracking"].func = v31_linear_tracking
    cfg.rewards["yaw_tracking"].func = v31_yaw_tracking

    added = (
        (v31_velocity_error, -1.0),
        (v31_flat_progress, 6.0),
        (v31_shuffle_effort, 5.0),
        (v31_flat_contact_hold, -2.5),
        (v31_leg_direction, -1.5),
        (v31_lateral_yaw_drift, -1.2),
        (v31_limb_phase_balance, 2.5),
        (v31_straight_posture, -2.5),
        (v31_turn_drift, -5.0),
        (v31_pivot_start, -2.0),
        (v31_wheel_reliance, -20.0),
        (v31_jitter, -0.8),
        (v31_flat_tilt, -1.5),
    )
    for fn, weight in added:
        cfg.rewards[fn.__name__] = RewardTermCfg(func=fn, weight=weight)
    return cfg
