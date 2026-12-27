"""Shared building blocks. A recipe owns the full list of reward terms."""
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable
from mjlab.managers import RewardTermCfg, SceneEntityCfg
from mjlab.envs import mdp
from ...env import task
from ...env.locomotion import driving, hybrid, stairs, ramp
from ...spec.constants import WHEEL_JOINTS, WHEEL_BODIES
from ..training import crest, precision, proprio, transfer
from ..training.factory import typed
from . import shuffle


@dataclass(frozen=True)
class Recipe:
    version: int
    command: type
    leg_action: type
    wheel_action: type
    teacher: type
    mask: tuple[str, ...]
    last_action: Callable
    rewards: Callable
    randomize: Callable
    corridor: Callable
    width: float
    zero_wheels: bool
    std: float
    adapt: Callable | None = None
    lateral_handover: float = 1.
    critic_features: Callable | None = None


def build(cfg, spec):
    cfg.m3_recipe = spec
    cfg.lateral_handover = spec.lateral_handover
    cfg.m3_version = spec.version
    cfg.train_loss_mask = bool(spec.mask)
    cfg.train_loss_mask_flat_only = spec.mask == ('flat',)
    cfg.train_loss_mask_flat = 'flat' in spec.mask
    cfg.commands['twist'] = typed(spec.command,cfg.commands['twist'],
        init_velocity_prob=0.,turn_threshold=.08)
    cfg.actions = {'legs':typed(spec.leg_action,cfg.actions['legs']),
                   'wheels':typed(spec.wheel_action,cfg.actions['wheels'])}
    for key in ('wheel_contact','wheel_air_time'):
        terms = cfg.observations['actor'].terms
        terms[key] = type(terms[key])(func=proprio.reserved)
    cfg.observations['critic'] = deepcopy(cfg.observations['actor'])
    for group in cfg.observations.values():
        group.terms['last_action'].func = spec.last_action
    cfg.sim.mujoco.timestep = .0025
    cfg.decimation = 8
    cfg.scene.entities['robot'].spec_fn = precision.servo_spec
    cfg.events['wheel_friction'].params['shared_random'] = False
    cfg.events['reset_base'].func = crest.reset_pose
    cfg.terminations['stair_course_finished'].func = transfer.finish
    cfg.terminations['missed_stair_corridor'].func = spec.corridor
    terrain = cfg.scene.terrain.terrain_generator
    terrain.size = (10.5,spec.width)
    sub = terrain.sub_terrains
    sub['race_grade'] = ramp.RaceGrade(proportion=.10)
    sub['up_target'].tread_width = sub['up_target'].up_landing = .80
    for key,weight in dict(single=.07,up_target=.10,flat=.40,blocks=.02,ramp=.05).items():
        sub[key].proportion = weight
    spec.randomize(cfg)
    cfg.rewards = spec.rewards()
    return cfg


def term(fn, weight, **params):
    return RewardTermCfg(func=fn, weight=weight, params=params)


def shared_rewards(*, flat_clearance=0.018):
    wheels = SceneEntityCfg('robot', body_names=WHEEL_BODIES,
                            joint_names=WHEEL_JOINTS, preserve_order=True)
    return {
        "linear_tracking": term(shuffle.linear_tracking, 4.0, asset_cfg=wheels, side_steps=True, std=0.4, command_name="twist", flat_clearance=flat_clearance),
        "yaw_tracking": term(shuffle.yaw_tracking, 2.5, std=0.45, command_name="twist", flat_clearance=flat_clearance),
        "tilt": term(stairs.stair_tilt, -0.7),
        "leg_posture": term(mdp.posture, 0.24, asset_cfg=task._legs(), std={".*_hip_joint":.20,".*_thigh_joint":.35,".*_calf_joint":.40}),
        "action_rate": term(mdp.action_rate_l2, -0.08),
        "motor_effort": term(mdp.joint_torques_l2, -8e-05),
        "leg_limits": term(mdp.joint_pos_limits, -3.0, asset_cfg=task._legs()),
        "leg_speed": term(task._joint_speed_excess, -1.0, asset_cfg=task._legs()),
        "fall": term(mdp.is_terminated, -300.0),
        "straight_drive": term(driving.straight_drive_cost, -0.8, asset_cfg=wheels),
        "stop_motion": term(driving.stop_motion_reward, 2.5, asset_cfg=wheels),
        "stop_hold": term(driving.stop_hold_reward, 4.8, asset_cfg=wheels),
        "stop_stance": term(hybrid.stop_stance_reward, 7.0, asset_cfg=wheels),
        "stop_wheel": term(hybrid.stop_wheel_reward, 10.0, asset_cfg=wheels),
        "step_clearance": term(shuffle.step_clearance, 1.8, asset_cfg=wheels, side_steps=True),
        "loaded_wheel_scrub": term(shuffle.loaded_scrub, -1.2, asset_cfg=wheels),
        "skid_steer": term(shuffle.skid_steer, -1.5, asset_cfg=wheels),
        "wheel_placement": term(hybrid.wheel_placement_cost, -0.8, asset_cfg=wheels),
        "parking_pose": term(hybrid.parking_pose_cost, -1.2, asset_cfg=wheels),
        "stair_progress": term(stairs.stair_progress, 2.1),
        "stop_settle": term(stairs.stop_settle, -2.0),
        "landing_brake": term(stairs.landing_brake, -3.0),
        "rolling_speed_error": term(stairs.rolling_speed_error, -0.85),
        "riser_wait": term(stairs.riser_wait, -1.5),
        "ascent_stretch": term(stairs.ascent_stretch, -0.9),
        "rolling_alignment": term(stairs.rolling_alignment, -0.65),
        "front_knee_support": term(stairs.front_knee_support, -1.05),
        "front_platform_motion": term(stairs.front_platform_motion, -0.55),
        "stair_stop_balance": term(stairs.stop_balance, -0.8),
        "shank_clearance": term(stairs.shank_clearance, -0.95),
        "platform_recovery": term(stairs.platform_recovery, -1.1),
        "support_collapse": term(stairs.support_collapse, -0.85),
        "descent_follow": term(stairs.descent_follow, -0.65),
        "climb_coordination": term(stairs.climb_coordination, -0.65),
        "rear_lag": term(stairs.rear_lag, -0.85),
        "rear_catch_up": term(stairs.rear_catch_up, 0.6),
        "yaw_oscillation": term(shuffle.yaw_oscillation, -0.8),
        "stair_pair_delay": term(stairs.stair_pair_delay, -1.0),
        "first_front_wait": term(stairs.first_front_wait, -1.5),
        "front_pair_wait": term(stairs.front_pair_wait, -1.8),
        "front_follow": term(stairs.front_follow, 1.0),
        "rear_pair_delay": term(stairs.rear_pair_delay, -1.8),
        "blind_path": term(driving.blind_path_cost, -0.28),
        "ramp_tracking": term(ramp.ramp_tracking, 1.25),
        "ramp_alignment": term(ramp.ramp_alignment, -1.2),
        "stair_balance": term(stairs.stair_balance, -0.65),
        "climb_symmetry": term(stairs.climb_symmetry_reward, 4.0),
        "climb_splay": term(stairs.climb_splay_cost, -4.0),
        "early_lift": term(stairs.approach_motion, -0.45),
        "edge_lift": term(stairs.clearance_reward, 1.2),
        "action_excess": term(stairs.action_excess, -1.2),
        "leg_extension": term(stairs.leg_extension, -0.6),
        "command_error": term(shuffle.command_error, -1.4),
        "stance_width": term(stairs.stance_width_cost, -1.2, asset_cfg=wheels),
        "crossing": term(stairs.crossing_reward, 0.24),
        "landing_impact": term(stairs.impact_cost, -0.35),
        "hip_collision": term(stairs.leg_collision, -2.5, sensor="hip_contact"),
        "thigh_collision": term(stairs.leg_collision, -2.5, sensor="thigh_contact"),
        "calf_collision": term(stairs.leg_collision, -2.5, sensor="calf_contact"),
        "flat_wheel_sync": term(proprio.rolling, -1.2),
        "flat_leg_retraction": term(proprio.placement, -1.2, asset_cfg=wheels),
        "axle_alignment": term(crest.axle_alignment, -0.85),
        "stair_line": term(crest.stair_line, -1.05),
        "landing_hold": term(crest.landing_hold, -1.2),
        "idle_motion": term(precision.idle_motion, -1.2),
        "step_braking": term(precision.step_braking, -1.35),
        "stair_support": term(transfer.stair_support, -0.7),
    }
