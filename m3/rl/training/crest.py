"""V15: race-size stairs, straight rolling and stable operator stops."""
from .factory import typed
import torch
from mjlab.managers import RewardTermCfg
from common.scene.terrain import FIRST_EDGE, TREAD, LANDING, _course_coordinates, _mask
from ...env.locomotion.driving import COMMAND, is_straight_command, requested_command
from ...env.locomotion.hybrid import wheel_centers_body
from .maneuver import Joystick, JoystickCfg, ManeuverRunner, maneuver_env
from ...env.locomotion.stairs import reset_blind_approach
from mjlab.envs import mdp

TASK = "M3-Crest"


class CrestRunner(ManeuverRunner):
    task_name = TASK

    def _initialize_stair_actor(self, path):
        super()._initialize_stair_actor(path)
        # Keep the accumulated V13 input scales from being overwritten by one rollout.
        with torch.no_grad():
            self.alg.get_policy().state_dict()["obs_normalizer.count"].fill_(2_000_000)


class CrestJoystick(Joystick):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Timed operator stops sampled on ALL surfaces, independent of robot pose.
        r = torch.rand((len(env_ids), 2), device=self.device)
        selected = (self.time_left[env_ids] > 20.) & (r[:, 0] < .55)
        self.pause_at[env_ids] = torch.where(selected, 5.3 + 1.8*r[:, 1],
                                             self.pause_at[env_ids])


class CrestCfg(JoystickCfg):
    def build(self, env):
        return CrestJoystick(self, env)


def narrow(env):
    state = env.stair_progress
    return state.fixed & state.ascend & ~state.single & ~state.full


def reset_pose(env, env_ids, pose_range, velocity_range):
    target = (_mask(env, 'up') & env.stair_progress.fixed)[env_ids]
    reset_blind_approach(env, env_ids[~target], pose_range, velocity_range)
    if target.any():
        mdp.reset_root_state_uniform(env, env_ids[target],
            {"x": (-.14, .15), "y": (-.035, .035), "yaw": (-.035, .035)}, velocity_range)


def axle_alignment(env):
    state = env.stair_progress
    active = is_straight_command(env) & (_mask(env, "flat") | state.approach | state.runout)
    p = wheel_centers_body(env, state.wheels)
    dx = p[:, ::2, 0] - p[:, 1::2, 0]
    dy = p[:, :2, 1] - p[:, 2:, 1]
    def error(delta):
        return ((delta.abs()-.012).clamp_min(0)/.045).square().amax(1)
    return active * (error(dx) + .75*error(dy)).clamp_max(4)


def stair_line(env):
    s = env.stair_progress
    data = env.scene["robot"].data
    cmd = requested_command(env)
    active = (s.climbing | s.front_ready | s.platform | s.descending) & (cmd[:,1:].abs().amax(1)<.03)
    heading = data.heading_w
    err = torch.atan2(heading.sin(), heading.cos())
    yaw = (err/.115).square() + .25*(data.root_link_ang_vel_b[:,2]/.35).square()
    side = (data.root_link_lin_vel_w[:,1]/.12).square()
    # Penalize lateral wheel encroachment using the race width on all stair variants.
    xyz = data.body_link_pos_w[:,s.wheels]
    y = (xyz[...,1] - env.scene.env_origins[:,1:2]).abs().amax(1)
    margin = ((y-.31).clamp_min(0)/.07).square()
    return active * (.45*yaw + .35*side + margin).clamp_max(4)


def landing_hold(env):
    s = env.stair_progress
    data = env.scene["robot"].data
    stick = env.command_manager.get_term(COMMAND).stick
    stopped = stick.abs().amax(1) < .001
    active = stopped & (s.front_ready | s.platform | (s.summit & ~s.descending))
    x = _course_coordinates(env, data.body_link_pos_w[:,s.wheels])[0]
    front = x[:,:2].amax(1)
    edge = FIRST_EDGE + 2*TREAD + LANDING
    risk = ((front - (edge-.09))/.08).clamp(0,2).square()
    drift = (data.root_link_lin_vel_b[:,:2]/.17).square().sum(1)
    pitch = (data.root_link_ang_vel_b[:,1]/.6).square()
    return active * ~s.single * (risk + .4*drift + .3*pitch).clamp_max(4)


def end_course(env):
    s = env.stair_progress
    s.update(env)
    moving = env.command_manager.get_term(COMMAND).stick[:,0] > .10
    planted = s.platform & (s.support.sum(1)>=3)
    # Don't require blind forward motion across the far edge to finish the drill.
    # When released, require sustained support instead of ending on first touch.
    stable = planted & (s.platform_steps*env.step_dt >= .85)
    quiet = env.scene["robot"].data.root_link_lin_vel_b[:,:2].norm(dim=1)<.08
    passed = torch.where(moving, planted & s.summit, stable & quiet)
    s.success = torch.where(narrow(env), passed, s.success)
    return s.success


def crest_env(cfg, play):
    cfg = maneuver_env(cfg, play)
    if play:
        return cfg
    cfg.commands[COMMAND] = typed(CrestCfg, cfg.commands[COMMAND])
    terrain = cfg.scene.terrain.terrain_generator.sub_terrains
    terrain["up_target"].tread_width = .80
    terrain["up_target"].up_landing = .80
    terrain["up_target"].proportion += .06
    terrain["single"].proportion -= .03
    terrain["blocks"].proportion -= .03
    cfg.events["reset_base"].func = reset_pose
    cfg.terminations["stair_course_finished"].func = end_course
    cfg.rewards["axle_alignment"] = RewardTermCfg(func=axle_alignment, weight=-.85)
    cfg.rewards["stair_line"] = RewardTermCfg(func=stair_line, weight=-1.05)
    cfg.rewards["landing_hold"] = RewardTermCfg(func=landing_hold, weight=-1.2)
    return cfg
