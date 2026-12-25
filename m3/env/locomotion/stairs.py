"""VD stair progress, observations, milestones, and rewards."""

import math

import torch
from mjlab.envs import ManagerBasedRlEnv, mdp
from mjlab.managers import SceneEntityCfg

from common.scene.terrain import (
    FIRST_EDGE, FINISH_X, LANDING, LAST_EDGE, N_RISERS, RISER, TREAD, WIDTH,
    _columns, _course_coordinates, _has_stairs, _mask, _robot_course_pos,
    finished_stairs, missed_stair_corridor, on_top_platform, reset_stair_pose,
    stair_terrain,
)
from .driving import COMMAND, requested_command
from .hybrid import WHEEL_CONTACT, _phase, _stepping
from ...spec.robot import LEGS, WHEEL_GEOMS, WHEEL_HALF_TRACK, WHEEL_RADIUS


def stair_phase_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
    x, _ = _robot_course_pos(env)
    forward = requested_command(env)[:, 0]
    # Fade the timing cue in over the last 14 cm before a front wheel needs to lift.
    approach = ((x - FIRST_EDGE + 0.51) / 0.14).clamp(0, 1)
    departure = ((LAST_EDGE + 0.60 - x) / 0.20).clamp(0, 1)
    near = approach * departure * _has_stairs(env) * (forward > 0.05)
    angle = _phase(env) * (2.0 * math.pi)
    return torch.stack((angle.sin(), angle.cos()), dim=1) * torch.maximum(near, _stepping(env).float())[:, None]


def stair_height_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Handle a nonfinite ray report like an ordinary ray miss."""
    sensor = env.scene["stair_scan"]
    heights = mdp.height_scan(env, sensor_name=sensor.cfg.name, offset=0.65)
    valid = torch.isfinite(heights) & torch.isfinite(sensor.data.distances)
    return torch.where(valid, heights, sensor.cfg.max_distance)


class StairProgress:
    """Per-episode milestones. Updated once before reward computation, cleared on reset."""

    def __init__(self, env):
        robot = env.scene["robot"]
        self.wheels, _ = robot.find_bodies(tuple(f"{leg}_foot" for leg in LEGS), preserve_order=True)
        self.knees, _ = robot.find_bodies(tuple(f"{leg}_calf" for leg in LEGS), preserve_order=True)
        self.shank_samples = torch.linspace(-0.10, 0.90, 11, device=env.device)
        self.platform = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.support = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.bool)
        self.platform_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        sensor = env.scene[WHEEL_CONTACT]
        self.order = [sensor.primary_names.index(name) for name in WHEEL_GEOMS]
        self.refresh_columns(env)
        self.schedule = None
        self.highest = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.long)
        self.lowest = torch.zeros_like(self.highest)
        self.first_lead = torch.zeros_like(self.highest[:, 0])
        self.first_gap = torch.zeros(env.num_envs, device=env.device)
        self.first_counts = torch.zeros(5, device=env.device)
        self.split_time = torch.zeros((env.num_envs, 2, N_RISERS), device=env.device)
        self.front_arrival = torch.full((env.num_envs, 2, N_RISERS), -1, dtype=torch.long, device=env.device)
        self.edges = torch.arange(1, N_RISERS + 1, device=env.device)
        self.stable = torch.zeros_like(self.count)
        self.best_x = torch.full_like(self.count, -torch.inf, dtype=torch.float)
        self.stalled = torch.zeros_like(self.count)
        self.summit = torch.zeros_like(self.single)
        self.attempts = {}
        self.hits = {}
        self.success = torch.zeros_like(self.single)
        self.exit = torch.zeros_like(self.single)

    def refresh_columns(self, env):
        self.single = _mask(env, "single")
        self.ascend = _mask(env, "single", "up", "course")
        self.descend = _mask(env, "course", "top")
        self.full = _mask(env, "course")
        self.down_only = _mask(env, "top")
        self.fixed = self.single.new_tensor([c.target_height for c in _columns(env)])[env.scene.terrain.terrain_types]
        self.count = torch.where(self.single, 1, 3)

    def plan_transfers(self, env):
        columns = tuple(env.scene.terrain.cfg.terrain_generator.sub_terrains)
        if "target" not in columns:
            return
        types = env.scene.terrain.terrain_types
        destination = types.clone()
        threshold = torch.full_like(types, torch.inf, dtype=torch.float)
        # Fractions of the entire population, spread evenly over the transition.
        transfers = {
            "blocks": (("up", 0.04), ("target", 0.01)),
            "ramp": (("course", 0.05),),
        }
        for source, targets in transfers.items():
            ids = (types == columns.index(source)).nonzero().flatten()
            offset = 0
            for target, fraction in targets:
                count = round(env.num_envs * fraction)
                selected = ids[offset:offset + count]
                destination[selected] = columns.index(target)
                threshold[selected] = (torch.arange(len(selected), device=env.device) + 0.5) / max(len(selected), 1)
                offset += count
        self.schedule = (destination, threshold)

    def transfer_on_reset(self, env, ids):
        if self.schedule is None:
            return
        destination, threshold = self.schedule
        fraction = min(env.common_step_counter / env.stair_transition_steps, 1.0)
        selected = ids[threshold[ids] <= fraction]
        if selected.numel():
            terrain = env.scene.terrain
            terrain.terrain_types[selected] = destination[selected]
            terrain.terrain_levels[selected] = 0
            terrain.env_origins[selected] = terrain.terrain_origins[0, destination[selected]]
            threshold[selected] = torch.inf
            self.refresh_columns(env)

    def update(self, env):
        robot = env.scene["robot"].data
        xyz = robot.body_link_pos_w[:, self.wheels]
        x, y, rise = _course_coordinates(env, xyz)
        # Vertical force plus tread height rejects contacts against vertical risers.
        force = env.scene[WHEEL_CONTACT].data.force[:, self.order, 2].abs()
        loaded = (force > 5.0) & (y.abs() < WIDTH / 2)
        bottom = xyz[..., 2] - WHEEL_RADIUS
        count = self.count[:, None]
        crest = FIRST_EDGE + (count - 1) * TREAD
        descent = crest + LANDING
        level = torch.floor((x - FIRST_EDGE) / TREAD).long() + 1
        level = torch.minimum(level.clamp_min(0), count)
        below = (torch.floor((x - descent) / TREAD).long() + 1).clamp(0, 3)
        below = below * self.descend[:, None]
        support = loaded & ((bottom - (level - below) * rise).abs() < 0.022)
        on_step = support & (x > FIRST_EDGE + (level - 1) * TREAD + 0.015)
        advance = self.ascend[:, None] & on_step & (below == 0) & (level > self.highest)
        previous_rear = self.highest[:, 2:, None]
        previous_front = self.highest[:, :2]
        self.highest = torch.where(advance, level, self.highest)
        # Separate clocks for FL->RL and FR->RR. A slow side cannot hide behind
        # the other pair. Track all risers even when a landing skips one.
        front = self.highest[:, :2, None]
        rear = self.highest[:, 2:, None]
        first = (front >= self.edges) & (self.front_arrival < 0)
        self.front_arrival.masked_fill_(first, env.common_step_counter)
        paused = requested_command(env).abs().amax(1) < 0.03
        self.front_arrival.add_((self.front_arrival >= 0) & paused[:, None, None] & ~first)
        age = (env.common_step_counter - self.front_arrival) * env.step_dt
        speed = requested_command(env)[:, 0].clamp(0.20, 0.60)
        allowance = 0.50 / speed[:, None, None] + 0.12
        started = self.front_arrival >= 0
        pending = started & (rear < self.edges)
        delay = (age - allowance).clamp(0, 2)
        self.rear_lag = (pending * delay).amax((1, 2))
        caught = (previous_rear < self.edges) & (rear >= self.edges) & started
        # Keep the total bonus per riser bounded at the original pair value.
        self.catch_up = 0.5 * (caught * torch.exp(-delay)).sum((1, 2))
        self.support = support
        landed = support & self.descend[:, None] & (below > self.lowest)
        self.lowest = torch.where(landed, below, self.lowest)
        self.bonus = advance[:, :2].float().sum(1) + 1.5 * advance[:, 2:].float().sum(1)
        if env.command_manager.get_term(COMMAND).cfg.blind:
            # Allocate 0.4 to the leader and 1.6 to the matching landing.
            # Count only newly paired levels, including simultaneous landings.
            paired = self.highest[:, :2].amin(1) - previous_front.amin(1)
            self.bonus += 1.2 * paired.clamp_max(1) - 0.6 * advance[:, :2].sum(1)
            lead = self.highest[:, 0].sign() - self.highest[:, 1].sign()
            self.first_lead = torch.where(self.first_lead == 0, lead, self.first_lead)
            self.first_gap += (lead != 0) * ~paused * env.step_dt
        self.bonus += 0.6 * landed.float().sum(1)

        on_top = (level == count) & (below == 0) & (x > crest + 0.015)
        # All wheels must reach the platform. Allow a short swing during continuous travel.
        all_landed = (self.highest == count).all(1)
        planted = on_top.all(1) & all_landed & (support.sum(1) >= 3) & self.ascend
        self.stable = torch.where(planted, self.stable + 1, 0)
        reached = (self.stable >= 3) & ~self.summit
        self.summit |= reached
        self.bonus += 3.0 * reached
        at_exit = finished_stairs(env) & (self.lowest == 3).all(1) & (self.down_only | self.summit)
        self.bonus += 2.0 * (at_exit & ~self.exit)
        self.exit |= at_exit
        # A front wheel may roll on the platform while the rear pair catches up.
        # Stop scoring this phase when either front wheel crosses the far edge.
        self.front_ready = (self.ascend & on_top[:, :2].all(1)
                            & (self.highest[:, :2] == count).all(1) & ~all_landed)
        self.platform = on_top.all(1) & self.ascend & all_landed
        self.platform_steps = torch.where(self.platform & self.summit, self.platform_steps + 1, 0)
        # Leave time for posture recovery on the long, ascent-only platforms.
        complete = self.summit & ~self.full
        if env.command_manager.get_term(COMMAND).cfg.blind:
            complete &= (self.platform_steps * env.step_dt >= 0.85) & planted
        self.success = self.exit | complete

        # A fast run-up must not buy more milestone reward than controlled climbing.
        self.bonus *= speed_quality(env)
        # Give a gradient before the first successful crossing, without prescribing a gait.
        gap = FIRST_EDGE + self.highest * TREAD - x
        near = (gap > -0.05) & (gap < 0.30) & (self.highest < count)
        lift = ((bottom - self.highest * rise) / (rise + 0.02)).clamp(0, 1)
        moving = robot.body_link_lin_vel_w[:, self.wheels, 0].clamp(0, 0.3) / 0.3
        # Credit only unloaded wheels swinging over a riser with support on the treads.
        supported = support.sum(1) >= 2
        # Count a blocked wheel only at the next riser, never during a requested pause.
        # Use physical distance to the face, including the tire radius.
        forward = requested_command(env)[:, 0] > 0.10
        blocked = (near & (gap < WHEEL_RADIUS + 0.025)
                   & (bottom < (self.highest + 1) * rise - 0.015)
                   & (robot.body_link_lin_vel_w[:, self.wheels, 0] < 0.06)
                   & (robot.body_link_lin_vel_w[:, self.wheels, 2] < 0.06))
        weights = x.new_tensor((1., 1., 1.3, 1.3))
        self.riser_wait = (self.ascend & forward) * (blocked * weights).sum(1)
        swing_credit = near * ~loaded * lift * moving
        self.lift = swing_credit.sum(1) * self.ascend * supported * speed_quality(env)
        # Only credit the trailing front wheel while it moves up and over its own edge.
        behind = self.highest[:, :2] < self.highest[:, [1, 0]]
        # Start scoring before the first loaded landing. Use the lower front
        # wheel as the reference, independent of which side initiated the step.
        front_z = bottom[:, :2].clamp_min(0)
        dz = front_z.amax(1) - front_z.amin(1)
        dx = (x[:, 0] - x[:, 1]).abs()
        first = self.ascend & forward & (self.highest[:, :2].amin(1) == 0)
        engaged = first & (x[:, :2].amax(1) > FIRST_EDGE - 0.16) & (front_z.amax(1) > 0.03)
        height_error = ((dz - 0.055) / 0.065).clamp(0, 1.5)
        reach_error = ((dx - 0.075) / 0.12).clamp(0, 1.5)
        self.first_coordination = engaged * (height_error.square() + 0.5 * reach_error.square())
        # Do not reward lifting both front wheels with inadequate support.
        self.first_coordination += engaged * (~supported).float()
        self.front_follow = (behind * swing_credit[:, :2]).sum(1) * self.ascend * supported * forward * speed_quality(env)
        self.approach = self.ascend & (x[:, :2].amax(1) < FIRST_EDGE - 0.30)
        self.descending = self.descend & (x[:, :2].amax(1) >= descent[:, 0] - 0.10)
        self.runout = self.descending & (x.amin(1) > LAST_EDGE + 0.05)
        self.climbing = self.ascend & ~self.approach & ~self.summit
        self.unsteady = self.climbing * ((2 - support.sum(1)).clamp_min(0).float()
                                        + robot.root_link_ang_vel_b[:, 0].square().clamp(max=4))
        self.early_lift = self.approach * (bottom.clamp_min(0) / 0.03).square().clamp(max=4).mean(1)
        # Recycle stalled attempts instead of collecting a full episode of idle tracking reward.
        base_x = robot.root_link_pos_w[:, 0]
        advanced = (base_x > self.best_x + 0.04) | advance.any(1) | landed.any(1)
        self.best_x = torch.where(advanced, torch.maximum(base_x, self.best_x), self.best_x)
        self.stalled = torch.where(paused | advanced | ~(self.ascend | self.descend), 0, self.stalled + 1)
        self.impact = ((force - 220).clamp_min(0) / 220).square().clamp(max=4).mean(1)

    def reset(self, env, ids):
        terrain = env.scene.terrain
        valid = torch.isfinite(env.sim.data.qpos[ids]).all(1) & torch.isfinite(env.sim.data.qvel[ids]).all(1)
        attempted = env.episode_length_buf[ids] > 0
        if hasattr(env, "reset_terminated"):
            valid &= ~env.reset_terminated[ids]
        win = self.success[ids] & valid
        metrics = {}
        if env.command_manager.get_term(COMMAND).cfg.blind:
            completed = attempted & self.ascend[ids] & (self.highest[ids, :2].amin(1) > 0)
            lead, gap = self.first_lead[ids], self.first_gap[ids]
            self.first_counts += torch.stack((completed.sum(), (completed & (lead > 0)).sum(),
                (completed & (lead < 0)).sum(), (completed * gap).sum(), (completed & (gap > 0.22)).sum()))
            total, left, right, elapsed, delayed = self.first_counts.unbind()
            denom = total.clamp_min(1)
            metrics.update(first_left_lead=left/denom, first_right_lead=right/denom,
                           first_gap_s=elapsed/denom, first_late_fraction=delayed/denom)
        self.first_lead[ids] = 0
        self.first_gap[ids] = 0
        for name, mask, passed in (
            ("first_front", self.ascend, (self.highest[:, :2] > 0).all(1)),
            ("first_rear", self.ascend, (self.highest[:, 2:] > 0).all(1)),
            ("single", self.single, self.summit),
            ("single_12cm", self.fixed & self.single, self.summit),
            ("summit_12cm", self.fixed & self.ascend & ~self.single, self.summit),
            ("summit", self.ascend & ~self.single, self.summit),
            ("down", self.down_only, self.exit),
            ("full", self.full, self.exit),
            ("full_12cm", self.full & (self.fixed | (terrain.terrain_levels == terrain.max_terrain_level - 1)), self.exit),
        ):
            selected = mask[ids] & attempted
            self.attempts[name] = self.attempts.get(name, 0) + selected.sum()
            achieved = selected & passed[ids]
            if name in ("full", "full_12cm", "down", "single", "single_12cm"):
                achieved &= valid
            self.hits[name] = self.hits.get(name, 0) + achieved.sum()
            metrics[name + "_attempts"] = self.attempts[name].float()
            metrics[name + "_rate"] = self.hits[name] / self.attempts[name].clamp_min(1)
        levels = terrain.terrain_levels[ids]
        adaptive = attempted & ~self.fixed[ids] & (self.ascend | self.descend)[ids]
        terrain.update_env_origins(ids, adaptive & win & (levels < terrain.max_terrain_level - 1),
                                   adaptive & ~win)
        if hasattr(env, "stair_transition_steps"):
            self.transfer_on_reset(env, ids)
        metrics["stairs_fraction"] = (self.ascend | self.descend).float().mean()
        self.front_arrival[ids] = -1
        self.highest[ids] = 0
        self.split_time[ids] = 0
        self.lowest[ids] = 0
        self.stable[ids] = 0
        self.platform_steps[ids] = 0
        self.platform[ids] = False
        self.support[ids] = False
        self.best_x[ids] = -torch.inf
        self.stalled[ids] = 0
        self.summit[ids] = False
        self.success[ids] = False
        self.exit[ids] = False
        mask = (self.ascend | self.descend) & ~self.fixed
        metrics["mean"] = (terrain.terrain_levels * mask).sum() / mask.sum().clamp_min(1)
        return metrics


def course_end(env):
    env.stair_progress.update(env)
    return env.stair_progress.success


def stalled_on_stairs(env):
    return (env.stair_progress.stalled * env.step_dt >= 3.0) & ~env.stair_progress.success


def stair_level_curriculum(env, env_ids):
    if not hasattr(env, "stair_progress"):
        env.stair_progress = StairProgress(env)
        env.stair_progress.plan_transfers(env)
    return env.stair_progress.reset(env, env_ids)


def stair_progress(env):
    x, y = _robot_course_pos(env)
    vx = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
    active = _has_stairs(env) & (x > FIRST_EDGE - 0.75) & (x < FINISH_X) & (y.abs() < WIDTH/2-0.12)
    target = requested_command(env)[:, 0].clamp_min(0)
    return active * torch.minimum(vx.clamp_min(-0.4), target) * speed_quality(env)


def crossing_reward(env):
    # MJLab multiplies rewards by dt. Milestones are one-shot events.
    return env.stair_progress.bonus / env.step_dt


def clearance_reward(env):
    return env.stair_progress.lift


def impact_cost(env):
    return env.stair_progress.impact


def leg_collision(env, sensor):
    return env.scene[sensor].data.found.float().sum(1)


def stair_tilt(env):
    gravity = env.scene["robot"].data.projected_gravity_b
    pitch_weight = torch.where(_has_stairs(env), 0.15, 1.0)
    pitch = gravity[:, 0].abs()
    if env.command_manager.get_term(COMMAND).cfg.blind and hasattr(env, "stair_progress"):
        state = env.stair_progress
        incline = state.climbing | (state.descending & ~state.runout) | _mask(env, "race_grade")
        # Permit up to about 20 degrees on the incline, retain roll stability.
        pitch = torch.where(incline, (pitch - 0.34).clamp_min(0.), pitch)
    return 2.0 * gravity[:, 1].square() + pitch_weight * pitch.square()


def speed_quality(env):
    vx = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
    excess = (vx - requested_command(env)[:, 0] - 0.12).clamp_min(0)
    return torch.exp(-(excess / 0.22).square())


def command_error(env):
    # Measure translation in the yaw frame so pitching on a riser is allowed.
    robot = env.scene["robot"].data
    heading = robot.heading_w
    vx, vy = robot.root_link_lin_vel_w[:, :2].unbind(1)
    forward = vx * heading.cos() + vy * heading.sin()
    sideways = vy * heading.cos() - vx * heading.sin()
    target = env.command_manager.get_command(COMMAND)
    error = torch.stack((forward, sideways, robot.root_link_ang_vel_w[:, 2]), dim=1) - target
    scale = error.new_tensor((0.28, 0.18, 0.45))
    # Permit slowing down to transfer support at a riser, while still penalizing overspeed.
    slow = env.stair_progress.climbing & (forward >= 0) & (forward < target[:, 0])
    error[:, 0] *= torch.where(slow, 0.4, 1.0)
    return ((error / scale).square() + 1).sqrt().sub(1).sum(1).clamp(max=6)


def stair_balance(env):
    return env.stair_progress.unsteady


def approach_motion(env):
    return env.stair_progress.early_lift


def action_excess(env):
    if hasattr(env, "action_excess"):
        return env.action_excess
    return (env.action_manager.action.abs() - 1.0).clamp_min(0).mean(1)


def leg_extension(env):
    # Keep flexion available for the next step instead of locking the legs straight.
    legs = env.action_manager.get_term("legs").raw_action
    return ((legs.abs() - 0.78).clamp_min(0) / 0.22).square().mean(1)


def stance_width_cost(env, asset_cfg):
    from .hybrid import wheel_centers_body
    from ...spec.robot import WHEEL_HALF_TRACK

    centers = wheel_centers_body(env, asset_cfg.body_ids)
    side = centers.new_tensor((1., -1., 1., -1.))
    outward = centers[..., 1] * side - WHEEL_HALF_TRACK
    excess = (outward.abs() - 0.012).clamp_min(0)
    return (excess / 0.025).square().mean(1).clamp(max=6)


def maneuver_progress(env):
    robot = env.scene["robot"].data
    cmd = requested_command(env)
    actual = torch.cat((robot.root_link_lin_vel_b[:, :2], robot.root_link_ang_vel_b[:, 2:3]), dim=1)
    active = cmd.abs() > 0.06
    # Peak at the requested signed speed, including reverse and both turn directions.
    ratio = actual * cmd.sign() / cmd.abs().clamp_min(0.10)
    score = (1 - (ratio - 1).abs()).clamp_min(0)
    return (~_has_stairs(env)) * (score * active).sum(1) / active.sum(1).clamp_min(1)


def rear_lag(env):
    return env.stair_progress.rear_lag


def rear_catch_up(env):
    return env.stair_progress.catch_up * speed_quality(env) / env.step_dt


def rolling_alignment(env):
    from .hybrid import wheel_centers_body, nominal_wheel_xy
    from .driving import is_straight_command

    state = env.stair_progress
    rolling = is_straight_command(env) & (_mask(env, "flat") | state.approach | state.runout)
    centers = wheel_centers_body(env, state.wheels)
    offset = centers[..., :2] - nominal_wheel_xy(centers)
    pair_error = offset[:, :2] - offset[:, 2:]
    parallel = (pair_error / centers.new_tensor((0.06, 0.025))).square().mean((1, 2))
    height = (centers[:, :2, 2] - centers[:, 2:, 2]) / 0.035
    alignment = parallel + height.square().mean(1) + (offset[..., 0] / 0.07).square().mean(1)
    return rolling * alignment.clamp(max=5)


def support_collapse(env):
    from .hybrid import wheel_centers_body
    state = env.stair_progress
    depth = -wheel_centers_body(env, state.wheels)[..., 2]
    # A swinging leg may tuck. A supporting leg should keep the chassis up.
    minimum = torch.where(state.climbing, 0.18, 0.215)
    short = ((minimum[:, None] - depth).clamp_min(0) / 0.045).square()
    return (short * state.support).amax(1).clamp(max=4)


def yaw_oscillation(env):
    command = requested_command(env)
    error = (env.scene["robot"].data.root_link_ang_vel_b[:, 2] - command[:, 2]) / 0.10
    maneuver = (command[:, 1].abs() > 0.05) | (command[:, 2].abs() > 0.10)
    return maneuver * error.square().clamp(max=4)



def stair_pair_delay(env):
    """Allow alternating steps. Time each axle and riser independently."""
    state = env.stair_progress
    landed = state.highest.reshape(-1, 2, 2, 1) >= state.edges
    split = (landed[:, :, 0] ^ landed[:, :, 1]) & state.climbing[:, None, None]
    moving = requested_command(env).abs().amax(1) >= 0.03
    state.split_time.add_(moving[:, None, None] * env.step_dt).mul_(split)
    excess = (state.split_time - 0.35).clamp(0, 0.65) / 0.65
    return excess.square().sum((1, 2)).clamp(max=2)

def front_pair_wait(env):
    """Read timers updated by stair_pair_delay. Allow an ordinary alternating step."""
    state = env.stair_progress
    moving = requested_command(env)[:, 0] > 0.10
    delay = state.split_time[:, 0].amax(1)
    late = ((delay - 0.22) / 0.30).clamp(0, 1)
    gap = (state.highest[:, 0] - state.highest[:, 1]).abs()
    return state.climbing * moving * (late.square() + 1.5 * (gap >= 2))


def first_front_wait(env):
    """Use the first-riser clock only, after stair_pair_delay updates it."""
    state = env.stair_progress
    age = state.split_time[:, 0, 0]
    late = ((age - 0.20) / 0.18).clamp(0, 1)
    moving = requested_command(env)[:, 0] > 0.10
    return state.first_coordination + moving * late.square()


def front_follow(env):
    return env.stair_progress.front_follow


def climb_symmetry_reward(env):
    """Reward left-right wheel height, joint and progress symmetry on stairs."""
    state = env.stair_progress
    data = env.scene["robot"].data
    z = data.body_link_pos_w[:, state.wheels, 2]
    front_z = (z[:, 0] - z[:, 1]).abs()
    rear_z = (z[:, 2] - z[:, 3]).abs()
    gravity = data.projected_gravity_b
    roll = torch.atan2(gravity[:, 1], -gravity[:, 2]).abs()
    legs = env.action_manager.get_term("legs")
    q = data.joint_pos[:, legs.target_ids].reshape(-1, 4, 3)
    delta = q[:, ::2] - q[:, 1::2] * q.new_tensor((-1.0, 1.0, 1.0))
    joint = delta.abs().mean(dim=(1, 2))
    front_step = (state.highest[:, 0] - state.highest[:, 1]).abs()
    rear_step = (state.highest[:, 2] - state.highest[:, 3]).abs()
    rear_sync = 1.0 / (1.0 + state.split_time[:, 1].amax(dim=1) / 0.15)
    quality = (1.0 / (1.0 + front_z / 0.02)
               + 1.0 / (1.0 + rear_z / 0.02)
               + 2.0 / (1.0 + roll / 0.02)
               + 1.0 / (1.0 + joint / 0.12)
               + 1.0 / (1.0 + (front_step + rear_step) / 0.5)
               + 2.0 * rear_sync) / 8.0
    active = state.climbing | state.descending | state.platform
    return active * quality


def climb_splay_cost(env):
    """Penalize supported wheels splaying outward past the nominal track on stairs."""
    from .hybrid import wheel_centers_body

    state = env.stair_progress
    centers = wheel_centers_body(env, state.wheels)
    side = centers.new_tensor((1.0, -1.0, 1.0, -1.0))
    outward = centers[..., 1] * side - WHEEL_HALF_TRACK
    excess = (outward - 0.012).clamp_min(0.0)
    penalty = (excess / 0.025).square().clamp(max=6.0)
    support = state.support.float()
    cost = (penalty * support).sum(dim=1) / support.sum(dim=1).clamp_min(1.0)
    active = state.climbing | state.platform
    return active * cost


def rear_pair_delay(env):
    """Penalize the rear wheels staying on different stair levels."""
    state = env.stair_progress
    moving = requested_command(env).abs().amax(1) >= 0.03
    excess = ((state.split_time[:, 1] - 0.12).clamp_min(0.0) / 0.15).square()
    return state.climbing * moving * excess.sum(dim=1).clamp(max=3.0)


def climb_coordination(env):
    """Limit overreach in the body frame without penalizing the stair slope."""
    from .hybrid import nominal_wheel_xy, wheel_centers_body

    state = env.stair_progress
    centers = wheel_centers_body(env, state.wheels)
    dx = centers[..., 0] - nominal_wheel_xy(centers)[:, 0]
    stretch = dx[:, :2] - dx[:, 2:]
    excess = ((stretch - 0.12).clamp_min(0) / 0.18).square().amax(1)
    trail = ((-dx[:, 2:] - 0.09).clamp_min(0) / 0.15).square().amax(1)
    skew = ((stretch[:, 0] - stretch[:, 1]).abs() - 0.16).clamp_min(0)
    pitch_rate = env.scene["robot"].data.root_link_ang_vel_b[:, 1].abs()
    rocking = (pitch_rate - 0.85).clamp_min(0).square()
    return (state.climbing | state.descending | state.platform) * (0.45*excess + 0.35*trail + 0.20*(skew/0.16).square()
                             + 0.10*rocking).clamp(max=3)


def descent_follow(env):
    """Discourage one axle running away or folding during descent and exit."""
    from .hybrid import wheel_centers_body
    state = env.stair_progress
    x = wheel_centers_body(env, state.wheels)[..., 0]
    spacing = x[:, :2] - x[:, 2:]
    margin = torch.where(state.runout, 0.055, 0.14)
    error = ((spacing - 0.50).abs() - margin[:, None]).clamp_min(0)
    return state.descending * (error / 0.15).square().mean(1).clamp(max=3)

def shank_clearance(env):
    """Training-only approximation of the calf envelope over treads and nosings."""
    state = env.stair_progress
    data = env.scene["robot"].data
    knee = data.body_link_pos_w[:, state.knees]
    wheel = data.body_link_pos_w[:, state.wheels]
    points = torch.lerp(knee[:, :, None], wheel[:, :, None], state.shank_samples[None, None, :, None])
    x, y, rise = _course_coordinates(env, points.flatten(1, 2))
    # Expand the step edges by 2 cm to include near misses at vertical faces.
    up = ((x + 0.02 - FIRST_EDGE) / TREAD).floor().add(1).clamp_min(0)
    up = torch.minimum(up, state.count[:, None])
    down = ((x - 0.02 - FIRST_EDGE - 2*TREAD - LANDING) / TREAD).floor().add(1).clamp(0, 3)
    ground = (up - down * state.descend[:, None]) * rise
    gap = points[..., 2].flatten(1) - ground
    # Approx. 3 cm radius plus 2.5 cm margin. The wheel itself is excluded.
    error = ((0.055 - gap) / 0.035).clamp(0, 1.5) * (y.abs() < WIDTH/2)
    worst = error.reshape(env.num_envs, 4, -1).amax(2)
    return (state.ascend | state.descend) * worst.square().sum(1).clamp(max=4)


def platform_recovery(env):
    from .hybrid import nominal_wheel_xy, wheel_centers_body
    state = env.stair_progress
    wheels = wheel_centers_body(env, state.wheels)
    dx = (wheels[..., 0] - nominal_wheel_xy(wheels)[:, 0]).abs()
    reach = ((dx - 0.05).clamp_min(0) / 0.10).square()
    height = ((wheels[..., 2] + 0.256).abs() - 0.035).clamp_min(0)
    return state.platform * (reach + (height / 0.075).square()).mean(1).clamp(max=3)

def front_knee_support(env):
    """A loaded front wheel should have a raised knee even before contact occurs."""
    state = env.stair_progress
    data = env.scene["robot"].data
    knee = data.body_link_pos_w[:, state.knees[:2], 2]
    axle = data.body_link_pos_w[:, state.wheels[:2], 2]
    deficit = ((0.105 - (knee - axle)) / 0.085).clamp(0., 1.8)
    active = state.climbing | state.descending | state.platform
    return active * (state.support[:, :2] * deficit.square()).mean(1)


def front_platform_motion(env):
    """Limit repeated front lifting and sideways scrubbing, allowing forward roll."""
    state = env.stair_progress
    data = env.scene["robot"].data
    v = data.body_link_lin_vel_w[:, state.wheels[:2]]
    up = ((v[..., 2].abs() - 0.10).clamp_min(0.) / 0.30).square()
    side = ((v[..., 1].abs() - 0.10).clamp_min(0.) / 0.25).square()
    both_air = ~state.support[:, :2].any(1)
    return state.front_ready * ((up + side).clamp(max=3.).mean(1) + 0.4 * both_air)


def stop_balance(env):
    """Train support and roll-back resistance during a commanded stair stop."""
    state = env.stair_progress
    term = env.command_manager.get_term(COMMAND)
    raw = term.request
    stopping = raw.abs().amax(1)<.03
    active = stopping & (state.climbing | state.descending | state.platform)
    data = env.scene["robot"].data
    gravity = data.projected_gravity_b
    roll = (gravity[:,1]/.18).square().clamp(max=4.)
    pitch = ((gravity[:,0].abs()-.50).clamp_min(0)/.15).square().clamp(max=4.)
    rocking = .25*(data.root_link_ang_vel_b[:,1]/.6).square().clamp(max=4.)
    rollback = .35*((-data.root_link_lin_vel_b[:,0]-.02).clamp_min(0)/.12).square().clamp(max=4.)
    support = .35*(3-state.support.sum(1)).clamp_min(0)
    return active*(roll+pitch+rocking+rollback+support)


def riser_wait(env):
    return env.stair_progress.riser_wait


def rolling_speed_error(env):
    """Match each wheel to forward travel on straight, level approaches."""
    from .driving import is_straight_command
    from ...spec.robot import WHEEL_JOINTS

    state = env.stair_progress
    data = env.scene["robot"].data
    if not hasattr(state, "rolling_ids"):
        state.rolling_ids, _ = env.scene["robot"].find_joints(WHEEL_JOINTS, preserve_order=True)
    ids = state.rolling_ids
    active = is_straight_command(env) & (_mask(env, "flat") | state.approach | state.runout)
    # Compare measured spin to chassis speed and commanded spin to the request.
    slip = data.joint_vel[:, ids] * WHEEL_RADIUS - data.root_link_lin_vel_b[:, :1]
    error = data.joint_vel_target[:, ids] * WHEEL_RADIUS - requested_command(env)[:, :1]
    cost = torch.sqrt(1 + (slip / 0.12).square() + (error / 0.18).square()) - 1
    return active * (0.6 * cost.mean(1) + 0.4 * cost.amax(1))


def ascent_stretch(env):
    """Keep the rear axle following through the transition onto the landing."""
    from .hybrid import wheel_centers_body
    from ...spec.robot import FRONT_WHEEL_X, REAR_WHEEL_X

    state = env.stair_progress
    x = wheel_centers_body(env, state.wheels)[..., 0]
    extra = x[:, :2] - x[:, 2:] - (FRONT_WHEEL_X - REAR_WHEEL_X)
    active = (state.climbing | state.front_ready | state.platform) & (requested_command(env)[:, 0] > 0.10)
    return active * ((extra.amax(1) - 0.075).clamp_min(0) / 0.10).square().clamp_max(4)


def stop_settle(env):
    """Allow a final support step, then discourage repeated lifting on level ground."""
    from .hybrid import contact_observation

    term = env.command_manager.get_term(COMMAND)
    state = env.stair_progress
    data = env.scene["robot"].data
    stop = term.request.abs().amax(1) <= 0.03
    entering = stop & ((term.stop_age == 0) | (env.episode_length_buf <= 1))
    term.stop_age = torch.where(stop, torch.where(entering, 0., term.stop_age) + env.step_dt, 0.)
    front = data.body_link_pos_w[:, state.wheels[:2], 0]
    term.stop_front.copy_(torch.where(entering[:, None], front, term.stop_front))
    term.stop_on_top = stop & torch.where(entering, state.platform, term.stop_on_top)
    ramp = ((term.stop_age - 0.18) / 0.22).clamp(0, 1)
    z = data.body_link_pos_w[:, state.wheels, 2]
    lift = ((z.amax(1) - z.amin(1) - 0.012) / 0.035).clamp(0, 2)
    missing = (1. - contact_observation(env)).mean(1)
    speed = data.body_link_lin_vel_w[:, state.wheels].norm(dim=2)
    motion = ((speed - 0.04).clamp_min(0) / 0.22).clamp_max(2).mean(1)
    level = _mask(env, "flat") | state.approach | state.runout | state.platform
    return level * ramp * (lift + missing + motion)


def landing_brake(env):
    """Keep measuring after a wheel leaves the platform. Anchors set by stop_settle."""
    state = env.stair_progress
    term = env.command_manager.get_term(COMMAND)
    data = env.scene["robot"].data
    front = data.body_link_pos_w[:, state.wheels[:2], 0]
    reach = (front - term.stop_front).amax(1)
    travel = data.root_link_pos_w[:, 0] - term.stop_anchor[:, 0]
    excess = ((torch.maximum(reach, travel) - 0.045) / 0.07).clamp(0, 2)
    speed = ((data.root_link_lin_vel_w[:, 0] - 0.04) / 0.25).clamp(0, 2)
    return term.stop_on_top * (excess.square() + 0.5 * speed.square())


def reset_blind_approach(env, env_ids, pose_range, velocity_range):
    grade = _mask(env, "race_grade")[env_ids]
    if grade.any():
        mdp.reset_root_state_uniform(env, env_ids[grade],
            {"x": (-0.30, 0.19), "y": (-0.025, 0.025), "yaw": (-0.035, 0.035)}, velocity_range)
    env_ids = env_ids[~grade]
    # Keep full approaches, plus short starts at randomized angles.
    short = _mask(env, "single", "up", "course")[env_ids] & (torch.rand(len(env_ids), device=env.device) < 0.35)
    reset_stair_pose(env, env_ids[~short], pose_range, velocity_range)
    if short.any():
        mdp.reset_root_state_uniform(env, env_ids[short],
            {**pose_range, "x": (-0.15, 0.30), "yaw": (-0.16, 0.16)}, velocity_range)
