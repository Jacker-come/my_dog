"""V31 flat-ground retraining on top of the V27/V25 stair policy.

This module is deliberately standalone: it does not call the older
configure_v25/v28/v29/v30 chains.  Stair behaviour is preserved with a
stair-only teacher anchor; all flat-ground objectives are retrained here.
"""

import math

import torch
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg

from common.scene.terrain import _has_stairs, _mask
from ...env.locomotion.driving import COMMAND, requested_command
from ...env.locomotion.hybrid import (
    WHEEL_CONTACT,
    _phase,
    _step_targets,
    _stepping,
    contact_observation,
    nominal_wheel_xy,
    turn_threshold,
    wheel_centers_body,
)
from ...spec.robot import LEG_JOINTS, WHEEL_GEOMS, WHEEL_RADIUS
from ..training.reference import reference
from ..training.sensor import configure_velocity

STAND_Z = 0.313
STAIR_ANCHOR_WEIGHT = 1.0


def _wheel_clearance(env):
    robot = env.scene["robot"]
    data = robot.data
    if not hasattr(env, "_v31_geoms"):
        ids, _ = robot.find_geoms(WHEEL_GEOMS, preserve_order=True)
        env._v31_geoms = data.indexing.geom_ids[ids]
    geoms = env._v31_geoms
    axis = data.data.geom_xmat[:, geoms, :, 2]
    az = axis[..., 2].abs().clamp_max(1.0)
    gap = data.data.geom_xpos[:, geoms, 2] - env.scene.env_origins[:, 2:3]
    return (gap - WHEEL_RADIUS * (1.0 - az.square()).sqrt() - 0.0175 * az).clamp_min(0.0)


class V31State:
    """Per-step reward state. Training scoring only; never enters the actor."""

    def __init__(self, env):
        n, dev = env.num_envs, env.device
        self.tick = -1
        self.air = torch.zeros((n, 4), device=dev)
        self.peak = torch.zeros((n, 4), device=dev)
        self.pair_active = torch.zeros((n, 2), dtype=torch.bool, device=dev)
        self.pair_any_time = torch.zeros((n, 2), device=dev)
        self.pair_both_time = torch.zeros((n, 2), device=dev)
        self.pair_peak = torch.zeros((n, 2), device=dev)
        self.pair_start = torch.zeros((n, 2, 2, 2), device=dev)
        self.pair_credit = torch.zeros((n, 2), device=dev)
        self.lead_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pair_lift = torch.zeros(n, device=dev)
        self.step_credit = torch.zeros((n, 4), device=dev)
        self.prev_phase = torch.zeros(n, device=dev)
        self.swing_start = torch.zeros((n, 4, 2), device=dev)
        self.swing_dx = torch.zeros((n, 4), device=dev)
        self.swing_dy = torch.zeros((n, 4), device=dev)
        self.swing_align = torch.zeros((n, 4), device=dev)
        self.allowed_pair = torch.zeros((n, 2), dtype=torch.bool, device=dev)
        self.lateral_dir = torch.zeros(n, device=dev)
        self.lateral_sweep = torch.zeros(n, device=dev)
        self.pair_sign = torch.zeros(n, device=dev)
        self.order_bad = torch.zeros(n, dtype=torch.bool, device=dev)
        self.turn_lift = torch.zeros((n, 4), device=dev)
        self.alternating = torch.zeros((n, 16), device=dev)
        self.prev_action = None
        self.prev_dq = None
        self.jitter = torch.zeros(n, device=dev)

    def update(self, env):
        cmd = requested_command(env)
        flat = _mask(env, "flat")
        threshold = turn_threshold(env)
        still = cmd.abs().amax(1) <= 0.03
        self.flat = flat
        self.still = still
        self.cmd = cmd
        self.forward = flat & (cmd[:, 0] > 0.05) & (cmd[:, 1].abs() < 0.03) & (cmd[:, 2].abs() < 0.03)
        self.backward = flat & (cmd[:, 0] < -0.05) & (cmd[:, 1].abs() < 0.03) & (cmd[:, 2].abs() < 0.03)
        self.straight = self.forward | self.backward
        self.lateral = flat & (cmd[:, 1].abs() > 0.05) & (cmd[:, 0].abs() < 0.03) & (cmd[:, 2].abs() < 0.03)
        self.turn = flat & (cmd[:, 2].abs() > threshold) & (cmd[:, 0].abs() < 0.03) & (cmd[:, 1].abs() < 0.03)
        self.moving = self.straight | self.lateral | self.turn

        robot = env.scene["robot"].data
        xy = wheel_centers_body(env, env.stair_progress.wheels)[..., :2]
        ground = contact_observation(env).bool()
        support = ground.sum(1) >= 2
        airborne = (~ground) & support[:, None]
        clear = _wheel_clearance(env)
        dt = env.step_dt
        reset = env.episode_length_buf <= 1

        self.ground = ground
        self.xy = xy
        cycle = _phase(env)
        phase_reset = cycle < self.prev_phase
        self.prev_phase.copy_(cycle)
        sign = cmd[:, 1].sign()
        takeoff = airborne & (self.air <= 0.0)
        touchdown = ground & (self.air > 0.0)
        self.swing_start = torch.where(takeoff[..., None], xy, self.swing_start)
        closed_xy = xy - self.swing_start
        closed_dx = closed_xy[..., 0]
        closed_dy = closed_xy[..., 1] * sign[:, None]
        self.swing_start = torch.where(airborne[..., None], self.swing_start, xy)
        delta_xy = xy - self.swing_start
        self.swing_dx = delta_xy[..., 0]
        self.swing_dy = delta_xy[..., 1] * sign[:, None]
        self.swing_align = (
            torch.exp(-(self.swing_dx / 0.018).square())
            * (self.swing_dy / 0.040).clamp(0.0, 1.0)
        )
        sweep = (
            ((self.swing_dx.abs() - 0.012).clamp_min(0.0) / 0.030).square()
            + ((-self.swing_dy).clamp_min(0.0) / 0.030).square()
        )
        self.lateral_sweep = (self.lateral * (sweep * airborne.float()).sum(1) / 2.0).clamp_max(4.0)

        # Lateral pair gait: two left legs step left first, then right pair; mirrored right.
        clear_mask = reset | ~self.lateral
        clear_mask |= (sign != self.pair_sign) & self.lateral
        self.pair_sign = torch.where(self.lateral, sign, self.pair_sign)
        self.step_credit.masked_fill_((clear_mask | phase_reset)[:, None], 0.0)
        self.step_credit.sub_(dt).clamp_min_(0.0)
        qualified_w = (
            self.lateral[:, None]
            & touchdown
            & (self.air >= 0.04)
            & (self.peak >= 0.020)
            & (closed_dy >= 0.015)
            & (closed_dx.abs() <= 0.012 + 0.35 * closed_dy.clamp_min(0.0))
        )
        self.step_credit.masked_fill_(qualified_w, 0.75)
        self.air = torch.where(airborne, self.air + dt, 0.0)
        self.peak = torch.where(airborne, torch.maximum(self.peak, clear), 0.0)

        pair_xy = torch.stack((xy[:, [0, 2]], xy[:, [1, 3]]), dim=1)
        pair_air = torch.stack((airborne[:, [0, 2]].any(1), airborne[:, [1, 3]].any(1)), dim=1)
        pair_both = torch.stack((airborne[:, [0, 2]].all(1), airborne[:, [1, 3]].all(1)), dim=1)
        self.pair_sign = torch.where(self.lateral, sign, self.pair_sign)
        self.lead_done.masked_fill_(clear_mask | phase_reset, False)
        self.order_bad.masked_fill_(clear_mask | phase_reset, False)
        # +y is left in the body frame: left pair (FL, RL) leads; mirrored for right.
        lead = (sign < 0).long()
        lead_onehot = torch.zeros((env.num_envs, 2), dtype=torch.bool, device=env.device)
        lead_onehot.scatter_(1, lead[:, None], True)
        trail_onehot = ~lead_onehot
        pair_credit = torch.stack(
            (torch.minimum(self.step_credit[:, 0], self.step_credit[:, 2]),
             torch.minimum(self.step_credit[:, 1], self.step_credit[:, 3])), dim=1)
        trail_idx = (1 - lead)[:, None]
        trail_raw = pair_credit.gather(1, trail_idx).squeeze(1)
        lead_raw = pair_credit.gather(1, lead[:, None]).squeeze(1)
        wrong_air = (pair_air & ~lead_onehot & ~self.lead_done[:, None]).any(1)
        self.order_bad = self.lateral & (((trail_raw > 0) & ~self.lead_done) | wrong_air)
        pair_credit = torch.where(lead_onehot, pair_credit, torch.where(self.lead_done, trail_raw, 0.0)[:, None])
        lead_q = ((pair_credit.gather(1, lead[:, None]).squeeze(1) > 0) & ~self.lead_done)
        self.lead_done = self.lead_done | lead_q
        self.pair_credit = pair_credit
        allowed = (lead_onehot & ~self.lead_done[:, None]) | (trail_onehot & self.lead_done[:, None])
        self.allowed_pair = allowed
        allowed_wheels = torch.stack((allowed[:, 0], allowed[:, 1], allowed[:, 0], allowed[:, 1]), dim=1)
        step_frac = (self.step_credit / 0.75).clamp_max(1.0)
        self.pair_progress = (step_frac.mean(1) + 0.5 * self.pair_credit.mean(1)).clamp_max(1.0)
        lift_score = (clear / 0.035).clamp(0.0, 1.0) * self.swing_align
        self.pair_lift = (self.lateral[:, None] * allowed_wheels * lift_score).mean(1)
        dir_mask = self.lateral[:, None] & allowed_wheels & airborne
        self.lateral_dir = (dir_mask.float() * self.swing_align).sum(1).clamp_max(2.0) / 2.0
        wrong_pair = self.lateral & (pair_air & ~allowed).any(1)
        swing_dx = (airborne.float() * ((self.swing_dx.abs() - 0.012).clamp_min(0.0) / 0.05).square()).mean(1)
        wrong_dir = (airborne.float() * ((-self.swing_dy).clamp_min(0.0) / 0.04).square()).mean(1)
        all_air = (ground.sum(1) == 0).float()
        self.pair_drag = self.lateral * (
            swing_dx + wrong_dir + wrong_pair.float() + 1.5 * all_air + 1.5 * self.order_bad.float()
        ).clamp_max(5.0)

        lifted = (~ground) & (clear > 0.02)
        self.turn_lift = torch.where(lifted, torch.ones_like(self.turn_lift), self.turn_lift * 0.98)
        self.turn_lift.masked_fill_(reset[:, None], 0.0)
        self.turn_cover = self.turn_lift.mean(1)
        self.turn_all = self.turn_lift.amin(1)

        action = env.action_manager.action
        dq = robot.joint_vel
        if self.prev_action is None:
            self.prev_action = action.clone()
            self.prev_dq = dq.clone()
        valid = env.episode_length_buf > 2
        self.alternating = torch.where(
            valid[:, None], -0.8 * self.alternating + 0.1 * (action - self.prev_action), 0.0
        )
        self.alternating.masked_fill_(reset[:, None], 0.0)
        acc = (dq - self.prev_dq) / dt
        hf = self.alternating.square().mean(1) / 0.0025
        self.jitter = torch.where(valid, 0.5 * hf + 0.25 * (acc / 100.0).square().mean(1), 0.0).clamp_max(4.0)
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


def _pair_pattern(env, cycle):
    """Left legs step left in the first half-cycle, right legs in the second; mirrored on right."""
    state = v31_state(env)
    cmd = state.cmd
    right_leads = cmd[:, 1] < 0.0
    def win(offset):
        return (cycle - offset).remainder(1.0) / 0.26
    fl = torch.where(right_leads, win(0.50), win(0.0))
    fr = torch.where(right_leads, win(0.0), win(0.50))
    rl = torch.where(right_leads, win(0.74), win(0.24))
    rr = torch.where(right_leads, win(0.24), win(0.74))
    lat_swing = torch.stack((fl, fr, rl, rr), dim=1)
    lat_height = cycle.new_tensor((0.045, 0.045, 0.045, 0.045))
    turn_swing, turn_target, turn_progress = _step_targets(cycle, cmd[:, 2], turn_threshold(env))
    swing_lat = lat_swing < 1.0
    progress_lat = lat_swing.clamp(0.0, 1.0)
    lift = torch.sin(math.pi * progress_lat).clamp_min(0.0)
    target_lat = lat_height * lift
    use_lat = state.lateral[:, None]
    swing = torch.where(use_lat, swing_lat, turn_swing)
    target = torch.where(use_lat, target_lat, turn_target)
    progress = torch.where(use_lat, progress_lat, turn_progress)
    return swing, target, progress


def _swing_align(env):
    state = v31_state(env)
    return torch.where(state.lateral[:, None], state.swing_align, torch.ones_like(state.swing_align))


def v31_phase_gait(env):
    robot = env.scene["robot"].data
    state = v31_state(env)
    swing, target, progress = _pair_pattern(env, _phase(env))
    height = robot.body_link_pos_w[:, env.stair_progress.wheels, 2] - env.scene.env_origins[:, 2:3]
    clearance = (height - WHEEL_RADIUS).clamp_min(0.0)
    grounded = contact_observation(env).bool()
    z_match = torch.exp(-((clearance - target) / 0.020).square()) * (~grounded).float()
    lift = torch.sin(math.pi * progress.clamp(0.0, 1.0)).clamp_min(0.0)
    target_dy = state.cmd[:, 1].sign()[:, None] * 0.045 * lift
    xy_match = (
        torch.exp(-(state.swing_dx / 0.018).square())
        * torch.exp(-((state.swing_dy - target_dy) / 0.025).square())
    )
    lat_score = z_match * xy_match
    score = torch.where(
        state.lateral[:, None],
        torch.where(swing, lat_score, grounded.float()),
        torch.where(swing, z_match, grounded.float()),
    )
    support = (grounded.sum(dim=1) >= 2).float()
    return _stepping(env) * support * score.mean(dim=1)


def v31_active_lift(env):
    state = v31_state(env)
    swing, target, _ = _pair_pattern(env, _phase(env))
    height = env.scene["robot"].data.body_link_pos_w[:, env.stair_progress.wheels, 2] - env.scene.env_origins[:, 2:3]
    clearance = (height - WHEEL_RADIUS).clamp_min(0.0)
    grounded = contact_observation(env).bool()
    ratio = (clearance / target.clamp_min(0.005)).clamp(0.0, 1.0)
    active = _mask(env, "flat") & _stepping(env) & (grounded.sum(1) >= 2)
    return active * (swing & ~grounded).float().mul(ratio).sum(1)


def v31_diagonal_swing(env):
    # Diagonal lifts are only allowed during turning; lateral must use leg pairs.
    sensor = env.scene[WHEEL_CONTACT]
    indices = [sensor.primary_names.index(name) for name in WHEEL_GEOMS]
    air = sensor.data.current_air_time[:, indices]
    grounded = contact_observation(env).bool()
    swing = (air > 0.05) & (air < 0.25) & ~grounded
    state = v31_state(env)
    return state.turn.float() * (grounded.sum(1) >= 2).float() * swing.float().mean(1)


def v31_velocity_error(env):
    state = v31_state(env)
    r = reference(env)
    cmd = state.cmd
    active = state.flat & state.moving
    straight = ((r.filtered[:, 0] - cmd[:, 0]) / 0.10).square() + (r.filtered[:, 1] / 0.08).square() + (r.filtered[:, 2] / 0.12).square()
    lateral = ((r.filtered[:, 1] - cmd[:, 1]) / 0.07).square() + (r.filtered[:, 0] / 0.08).square() + (r.filtered[:, 2] / 0.12).square()
    turn = ((r.filtered[:, 2] - cmd[:, 2]) / 0.12).square() + (r.filtered[:, 0] / 0.06).square() + (r.filtered[:, 1] / 0.06).square()
    cost = torch.where(state.straight, straight, torch.where(state.lateral, lateral, turn))
    gate = torch.where(state.moving, _wheel_quiet(env), torch.ones_like(active))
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
    radius = (r.radius - 0.025).clamp_min(0.0) / 0.05
    speed = r.filtered[:, :2].norm(dim=1) / 0.06
    return active.float() * r.ready * (torch.sqrt(1.0 + radius.square() + speed.square()) - 1.0).clamp_max(5.0)


def v31_pivot_start(env):
    state = v31_state(env)
    r = reference(env)
    active = state.turn & (r.age < 1.5)
    drift = (r.radius - 0.015).clamp_min(0.0) / 0.05
    back = (-r.forward - 0.006).clamp_min(0.0) / 0.035
    return active.float() * (drift.square() + back.square()).clamp_max(4.0)


def v31_limb_spread(env):
    state = v31_state(env)
    active = state.lateral | state.turn
    xy = wheel_centers_body(env, env.stair_progress.wheels)[..., :2]
    nominal = nominal_wheel_xy(xy)
    tolerance = torch.where(state.lateral, 0.09, 0.08)[:, None, None]
    excess = ((xy - nominal).abs() - tolerance).clamp_min(0.0) / 0.07
    return active.float() * excess.square().mean((1, 2)).clamp_max(4.0)


def _wheel_quiet(env):
    raw = env.action_manager.get_term("wheels").raw_action.abs().amax(1)
    return 1.0 - (raw / 0.15).clamp(0.0, 1.0)


def _step_gate(env, state):
    frac = (state.step_credit / 0.75).clamp_max(1.0).mean(1)
    return (0.20 + 0.80 * frac) * _wheel_quiet(env)


def _turn_gate(env, state):
    return (0.20 + 0.80 * state.turn_cover) * _wheel_quiet(env)


def v31_wheel_reliance(env):
    state = v31_state(env)
    active = state.lateral | state.turn
    robot = env.scene["robot"].data
    wheels = env.action_manager.get_term("wheels")
    raw = wheels.raw_action.abs()
    sent = wheels.sent.abs()
    spin = robot.joint_vel[:, wheels.target_ids].abs() * state.ground.float()
    raw_cost = raw.square().mean(1) + 0.5 * raw.amax(1).square()
    sent_cost = 0.25 * (sent / 2.0).square().mean(1)
    slip_cost = 0.5 * (spin / 3.0).square().mean(1)
    return active.float() * (raw_cost + sent_cost + slip_cost).clamp_max(20.0)


def v31_jitter(env):
    state = v31_state(env)
    return state.flat.float() * state.jitter


def v31_flat_tilt(env):
    state = v31_state(env)
    data = env.scene["robot"].data
    tilt = ((data.projected_gravity_b[:, :2].abs() - 0.025).clamp_min(0.0) / 0.06)
    return (state.flat & state.moving).float() * tilt.square().sum(1).clamp_max(4.0)


def v31_pair_step(env):
    state = v31_state(env)
    return state.lateral.float() * state.pair_progress


def v31_pair_lift(env):
    state = v31_state(env)
    return state.pair_lift


def v31_lateral_dir(env):
    state = v31_state(env)
    return state.lateral_dir


def v31_lateral_sweep(env):
    state = v31_state(env)
    return state.lateral_sweep


def v31_axis_tracking(env):
    r = reference(env)
    state = v31_state(env)
    request = env.command_manager.get_term(COMMAND).request
    axis = (r.direction.abs().long() - 1).clamp_min(0)
    err = (r.filtered - request).gather(1, axis[:, None]).squeeze(1)
    lateral_gate = _step_gate(env, state)
    turn_gate = _turn_gate(env, state)
    gate = torch.where(state.lateral, lateral_gate, torch.where(state.turn, turn_gate, 1.0))
    return state.flat.float() * (r.direction != 0) * r.ready * torch.exp(-(err / .085).square()) * gate


def v31_maneuver_progress(env):
    robot = env.scene["robot"].data
    cmd = requested_command(env)
    state = v31_state(env)
    actual = torch.cat((robot.root_link_lin_vel_b[:, :2], robot.root_link_ang_vel_b[:, 2:3]), dim=1)
    active = cmd.abs() > 0.06
    ratio = actual * cmd.sign() / cmd.abs().clamp_min(0.10)
    score = (1.0 - (ratio - 1.0).abs()).clamp_min(0.0)
    lateral_gate = _step_gate(env, state)
    turn_gate = _turn_gate(env, state)
    gate = torch.where(state.lateral, lateral_gate, torch.where(state.turn, turn_gate, torch.ones_like(lateral_gate)))
    term = (score * active).sum(1) * gate
    return (~_has_stairs(env)) * term / active.sum(1).clamp_min(1)


def v31_linear_tracking(env, asset_cfg, std, command_name, side_steps=False):
    from ..training.proprio import linear_steps
    base = linear_steps(env, asset_cfg, std, command_name, side_steps)
    state = v31_state(env)
    gate = _step_gate(env, state)
    return base * torch.where(state.lateral, gate, 1.0)


def v31_yaw_tracking(env, std, command_name):
    from ..training.proprio import yaw_steps
    base = yaw_steps(env, std, command_name)
    state = v31_state(env)
    gate = _turn_gate(env, state)
    return base * torch.where(state.turn, gate, 1.0)


def v31_pair_drag(env):
    state = v31_state(env)
    return state.lateral.float() * state.pair_drag


def v31_turn_step(env):
    state = v31_state(env)
    r = reference(env)
    yaw = r.filtered[:, 2] * state.cmd[:, 2].sign()
    progress = (yaw / state.cmd[:, 2].abs().clamp_min(0.10)).clamp(0.0, 1.0)
    return state.turn.float() * r.ready * (0.4 * state.turn_cover + 0.6 * state.turn_all) * progress


class StairTeacher:
    """Imitation loss only on samples collected from stair terrain columns."""

    use_mirror_loss = True
    mirror_loss_coeff = 1.0
    weight = STAIR_ANCHOR_WEIGHT

    def __init__(self, symmetry, source, device, env):
        from ...runtime.deploy.policy import Actor
        self.symmetry = symmetry
        if symmetry is not None:
            # Train both lateral/turn directions from mirrored samples on flat terrain.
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
        with torch.no_grad():
            target = self.teacher(x)
        error = ((mean.clamp(-1, 1) - target).square() + 0.1 * (mean - target).square()).mean(1)
        anchor = (error * mask).sum() / mask.sum().clamp_min(1.0)
        if self.symmetry is None:
            return self.weight * anchor
        mirror = self.symmetry.compute_loss(actor, batch, original_batch_size)
        return self.symmetry.mirror_loss_coeff * mirror + self.weight * anchor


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


def configure_v31(cfg):
    """Flat V31 configuration. No version-chain inheritance."""
    from ..training.transfer import configure_transfer
    configure_transfer(cfg)
    configure_velocity(cfg, True)
    _randomization(cfg)
    cfg.train_loss_mask = True
    sub = cfg.scene.terrain.terrain_generator.sub_terrains
    for name, delta in (("flat", 0.10), ("blocks", -0.05), ("ramp", -0.05)):
        if name in sub:
            sub[name].proportion += delta

    weights = {
        "linear_tracking": 4.0,
        "yaw_tracking": 2.5,
        "axis_tracking": 1.8,
        "flat_wheel_sync": -1.2,
        "flat_height_transition": -1.5,
        "rolling_height": -1.5,
        "lateral_line": -1.2,
        "pivot_center": -1.0,
        "step_wheels": -1.0,
        "skid_steer": -6.0,
        "loaded_wheel_scrub": -3.0,
        "flat_leg_retraction": -1.2,
        "lateral_heading": -1.2,
        "idle_motion": -1.2,
        "straight_drive": -0.8,
        "axle_alignment": -1.0,
        "stop_hold": 4.8,
        "step_coverage": 1.1,
        "lateral_gait": 2.0,
        "step_clearance": 1.8,
        "action_rate": -0.08,
    }
    for name in ("lateral_gait", "step_wheels"):
        cfg.rewards.pop(name, None)
    for name, weight in weights.items():
        if name in cfg.rewards:
            cfg.rewards[name].weight = weight
    cfg.rewards["linear_tracking"].func = v31_linear_tracking
    cfg.rewards["yaw_tracking"].func = v31_yaw_tracking
    cfg.rewards["axis_tracking"].func = v31_axis_tracking
    if "maneuver_progress" in cfg.rewards:
        cfg.rewards["maneuver_progress"].func = v31_maneuver_progress
    cfg.rewards["phase_gait"] = RewardTermCfg(func=v31_phase_gait, weight=8.0)
    cfg.rewards["flat_active_lift"] = RewardTermCfg(func=v31_active_lift, weight=3.0)
    cfg.rewards["diagonal_swing"] = RewardTermCfg(func=v31_diagonal_swing, weight=0.2)

    added = (
        (v31_velocity_error, -1.5),
        (v31_straight_posture, -2.5),
        (v31_turn_drift, -2.5),
        (v31_pivot_start, -1.5),
        (v31_limb_spread, -1.2),
        (v31_wheel_reliance, -15.0),
        (v31_jitter, -0.8),
        (v31_flat_tilt, -2.0),
        (v31_pair_step, 6.0),
        (v31_pair_lift, 6.0),
        (v31_pair_drag, -5.0),
        (v31_lateral_dir, 8.0),
        (v31_lateral_sweep, -8.0),
        (v31_turn_step, 8.0),
    )
    for fn, weight in added:
        cfg.rewards[fn.__name__] = RewardTermCfg(func=fn, weight=weight)
    return cfg
