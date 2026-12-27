"""Velocity-tracking tasks with separate leg and wheel actions."""

import math

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers import (
    CurriculumTermCfg, EventTermCfg, ObservationGroupCfg, ObservationTermCfg,
    RewardTermCfg, SceneEntityCfg, TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp as velocity
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.terrains.config import hf_pyramid_slope, pyramid_stairs, pyramid_stairs_inv, random_rough
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

from .locomotion.ramp import RaceGrade, ramp_alignment, ramp_tracking
from .locomotion.driving import COMMAND, M3VelocityCommandCfg, blind_path_cost, lateral_heading_cost, stop_hold_reward, stop_motion_reward, straight_drive_cost
from .locomotion.hybrid import (
    WHEEL_CONTACT, supported_steps, contact_observation, air_time_observation, diagonal_swing_reward,
    skid_steer_cost, stop_stance_reward, stop_wheel_reward, late_swing_placement_reward, loaded_wheel_scrub_cost,
    parking_pose_cost, phase_observation, step_clearance_reward, wheel_placement_cost, lateral_gait_reward,
)
from ..spec.robot import BASE_GEOM, LEGS, LEG_JOINTS, LEG_ACTION_SCALE, LEG_SPEED_LIMIT, WHEEL_GEOMS, WHEEL_JOINTS, WHEEL_TARGET_LIMIT, robot_cfg
from .locomotion.stairs import (
    rolling_speed_error, riser_wait, ascent_stretch, stop_settle, landing_brake,
    reset_blind_approach, first_front_wait, front_pair_wait, front_follow, front_knee_support, front_platform_motion, stop_balance, climb_symmetry_reward, climb_splay_cost,
    rolling_alignment, support_collapse, rear_lag, rear_catch_up, rear_pair_delay, shank_clearance, platform_recovery, descent_follow, climb_coordination, yaw_oscillation, stair_pair_delay,
    command_error, stance_width_cost, maneuver_progress, stair_balance, approach_motion, leg_extension, action_excess,
    course_end, stalled_on_stairs, stair_height_observation, impact_cost, stair_level_curriculum,
    stair_phase_observation, stair_progress, clearance_reward, crossing_reward, stair_tilt, leg_collision,
)
from common.scene.terrain import missed_stair_corridor, reset_stair_pose, stair_terrain


def _legs() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)


def _joint_speed_excess(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    speeds = env.scene["robot"].data.joint_vel[:, asset_cfg.joint_ids]
    return ((speeds.abs() - LEG_SPEED_LIMIT).clamp_min(0.0) / LEG_SPEED_LIMIT).square().sum(dim=1)


def _base_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (env.scene["base_contact"].data.found > 0).any(dim=1)


def _terrain(rough: bool, play: bool) -> TerrainEntityCfg:
    if not rough:
        return TerrainEntityCfg(terrain_type="plane")
    return TerrainEntityCfg(
        terrain_type="generator",
        max_init_terrain_level=0 if play else 1,
        terrain_generator=TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=3.0,
            num_rows=4 if play else 8,
            num_cols=4,
            curriculum=True,
            sub_terrains={
                "ramps": hf_pyramid_slope(slope_range=(0.04, 0.20), platform_width=3.0),
                "uneven": random_rough(noise_range=(0.005, 0.025), noise_step=0.005),
                "stairs_up": pyramid_stairs(step_height_range=(0.02, 0.08), step_width=0.36),
                "stairs_down": pyramid_stairs_inv(step_height_range=(0.02, 0.08), step_width=0.36),
            },
        ),
    )


def _observations(rough: bool, play: bool, hybrid: bool, stairs: bool, blind: bool) -> dict[str, ObservationGroupCfg]:
    proprioception = {
        "base_ang_vel": ObservationTermCfg(
            func=mdp.base_ang_vel, scale=0.25, noise=UniformNoiseCfg(n_min=-0.15, n_max=0.15),
        ),
        "gravity": ObservationTermCfg(
            func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.04, n_max=0.04),
        ),
        "command": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": COMMAND}),
        "leg_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel, params={"biased": True, "asset_cfg": _legs()},
            noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
        ),
        "leg_vel": ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": _legs()}, scale=0.1),
        "wheel_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel, scale=0.05,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINTS, preserve_order=True)},
        ),
        "last_action": ObservationTermCfg(func=mdp.last_action),
    }
    if hybrid and not blind:
        proprioception["step_phase"] = ObservationTermCfg(func=stair_phase_observation if stairs else phase_observation)
    if hybrid and blind:
        proprioception["wheel_contact"] = ObservationTermCfg(func=contact_observation)
        proprioception["wheel_air_time"] = ObservationTermCfg(func=air_time_observation)
        proprioception["step_phase"] = ObservationTermCfg(func=phase_observation)
    if stairs and not blind:
        proprioception["stair_height_scan"] = ObservationTermCfg(
            func=stair_height_observation,
            noise=UniformNoiseCfg(n_min=-0.012, n_max=0.012), scale=2.0,
        )
    critic = {
        **proprioception,
        "leg_pos": ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": _legs()}),
        "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
    }
    if rough:
        critic["height_scan"] = ObservationTermCfg(
            func=mdp.height_scan, params={"sensor_name": "terrain_scan"},
        )
    if hybrid:
        critic["wheel_contact"] = ObservationTermCfg(func=contact_observation)
    return {
        "actor": ObservationGroupCfg(terms=proprioception, enable_corruption=not play, history_length=5 if blind else None),
        "critic": ObservationGroupCfg(terms=critic, enable_corruption=False),
    }


def make_env(rough: bool = False, play: bool = False, hybrid: bool = False, stairs: bool = False, foundation: bool = False, blind: bool = False, *, base_only=False) -> ManagerBasedRlEnvCfg:
    sensors = [
        ContactSensorCfg(
            name="base_contact",
            primary=ContactMatch(mode="geom", pattern=BASE_GEOM, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",),
            num_slots=1,
        ),
    ]
    if rough:
        sensors.append(
            RayCastSensorCfg(
                name="terrain_scan", frame=ObjRef(type="body", name="base", entity="robot"),
                ray_alignment="yaw", pattern=GridPatternCfg(size=(1.4, 0.9), resolution=0.18),
                include_geom_groups=(0,), max_distance=2.0, debug_vis=False,
            )
        )
    if hybrid:
        sensors.append(ContactSensorCfg(
            name=WHEEL_CONTACT,
            primary=ContactMatch(mode="geom", pattern=WHEEL_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force") if stairs else ("found",),
            reduce="netforce" if stairs else "maxforce", num_slots=1, track_air_time=True,
        ))
    if stairs and not blind:
        sensors.append(RayCastSensorCfg(
            name="stair_scan", frame=ObjRef(type="site", name="stair_probe", entity="robot"),
            ray_alignment="yaw", pattern=GridPatternCfg(size=(1.60, 0.80), resolution=0.16),
            include_geom_groups=(0,), max_distance=1.5,
        ))

    if stairs and not play:
        for link in (("hip", "thigh", "calf") if blind else ("hip", "calf")):
            sensors.append(ContactSensorCfg(
                name=f"{link}_contact",
                primary=ContactMatch(mode="geom", pattern=f".*_{link}_collision_.*", entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found",), num_slots=1,
            ))

    events = {
        "reset_base": EventTermCfg(
            func=mdp.reset_root_state_uniform, mode="reset",
            params={
                "pose_range": {} if play else {
                    "x": (-0.20, 0.20), "y": (-0.20, 0.20), "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {},
            },
        ),
        "reset_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset, mode="reset",
            params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
        ),
    }
    if not play:
        events.update(
            wheel_friction=EventTermCfg(
                mode="startup", func=dr.geom_friction,
                params={
                    "asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS),
                    "operation": "abs", "ranges": (0.55, 1.0), "shared_random": True,
                },
            ),
            encoder_bias=EventTermCfg(
                mode="startup", func=dr.encoder_bias,
                params={"asset_cfg": _legs(), "bias_range": (-0.012, 0.012)},
            ),
            base_com=EventTermCfg(
                mode="startup", func=dr.body_com_offset,
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                    "operation": "add", "ranges": {0: (-0.015, 0.015), 1: (-0.01, 0.01), 2: (-0.01, 0.01)},
                },
            ),
        )
    if hybrid:
        events["wheel_friction"] = EventTermCfg(
            mode="startup", func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS),
                "operation": "abs", "ranges": (1.1, 1.1) if play else (0.60, 1.35),
                "shared_random": True,
            },
        )
    if stairs and not play:
        events["reset_base"].func = reset_blind_approach if blind else reset_stair_pose
        events["reset_base"].params["pose_range"] = {
            "x": (-0.06, 0.06), "y": (-0.12, 0.12), "yaw": (-0.12, 0.12),
        }

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": math.radians(55)}),
        "base_contact": TerminationTermCfg(func=_base_contact),
    }
    if rough:
        terminations["out_of_terrain"] = TerminationTermCfg(func=velocity.out_of_terrain_bounds, time_out=True)

    curriculum = {}
    if rough and not play:
        curriculum["terrain_level"] = CurriculumTermCfg(
            func=velocity.terrain_levels_vel, params={"command_name": COMMAND},
        )
    if stairs and not play:
        terminations["stair_course_finished"] = TerminationTermCfg(func=course_end, time_out=True)
        terminations["stalled_on_stairs"] = TerminationTermCfg(func=stalled_on_stairs)
        terminations["missed_stair_corridor"] = TerminationTermCfg(func=missed_stair_corridor)
        curriculum["stair_levels"] = CurriculumTermCfg(func=stair_level_curriculum)
    if stairs:
        terminations["invalid_physics"] = TerminationTermCfg(func=mdp.nan_detection)

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            entities={"robot": robot_cfg()}, sensors=tuple(sensors),
            terrain=stair_terrain(play, foundation=foundation) if stairs else _terrain(rough, play),
            num_envs=1 if play else 512, env_spacing=3.0,
        ),
        observations=_observations(rough, play, hybrid, stairs, blind),
        actions={
            "legs": JointPositionActionCfg(
                entity_name="robot", actuator_names=LEG_JOINTS,
                scale=LEG_ACTION_SCALE, use_default_offset=True,
            ),
            "wheels": JointVelocityActionCfg(
                entity_name="robot", actuator_names=WHEEL_JOINTS,
                scale=WHEEL_TARGET_LIMIT, use_default_offset=False,
                clip={".*": (-WHEEL_TARGET_LIMIT, WHEEL_TARGET_LIMIT)},
            ),
        },
        commands={
            COMMAND: M3VelocityCommandCfg(
                entity_name="robot", resampling_time_range=(2.0, 5.0) if hybrid and not play else (3.0, 7.0),
                rel_standing_envs=0.30 if hybrid and not play else (0.20 if not rough and not play else 0.12),
                rel_straight_envs=(0.25 if hybrid else 0.45) if not rough and not play else 0.0,
                rel_lateral_envs=0.30 if hybrid and not play else 0.0,
                rel_turn_envs=0.25 if hybrid and not play else 0.0,
                stop_after_motion_prob=0.20 if hybrid and not play else 0.0,
                rel_heading_envs=0.0, rel_forward_envs=0.0,
                heading_command=False, debug_vis=False,
                ranges=velocity.UniformVelocityCommandCfg.Ranges(
                    lin_vel_x=(-0.65, 1.0) if rough else (-0.85, 1.2),
                    lin_vel_y=(-0.32, 0.32) if hybrid else (0.0, 0.0),
                    ang_vel_z=(-0.7, 0.7) if rough else (-1.0, 1.0),
                ),
            ),
        },
        events=events,
        rewards={} if base_only else {
            "linear_tracking": RewardTermCfg(
                func=velocity.track_linear_velocity, weight=2.5,
                params={"std": 0.40, "command_name": COMMAND},
            ),
            "yaw_tracking": RewardTermCfg(
                func=velocity.track_angular_velocity, weight=1.5,
                params={"std": 0.45, "command_name": COMMAND},
            ),
            "tilt": RewardTermCfg(func=mdp.flat_orientation_l2, weight=-0.6 if rough else -1.2),
            "leg_posture": RewardTermCfg(
                func=mdp.posture, weight=0.20 if rough else 0.45,
                params={"asset_cfg": _legs(), "std": {
                    ".*_hip_joint": 0.20, ".*_thigh_joint": 0.35, ".*_calf_joint": 0.40,
                }},
            ),
            "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.035),
            "motor_effort": RewardTermCfg(func=mdp.joint_torques_l2, weight=-0.00008),
            "leg_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-3.0, params={"asset_cfg": _legs()}),
            "leg_speed": RewardTermCfg(func=_joint_speed_excess, weight=-1.0, params={"asset_cfg": _legs()}),
            "fall": RewardTermCfg(func=mdp.is_terminated, weight=-30.0),
        },
        terminations=terminations, curriculum=curriculum,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot",
            body_name="base", distance=2.7, elevation=-17.0, azimuth=115.0,
        ),
        sim=SimulationCfg(
            nconmax=None, njmax=512, contact_sensor_maxmatch=64,
            mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=16, ccd_iterations=40),
        ),
        decimation=4, episode_length_s=3600.0 if play else 28.0 if stairs else 20.0,
    )
    if not rough and not base_only:
        wheels = SceneEntityCfg(
            "robot", body_names=tuple(f"{leg}_foot" for leg in LEGS),
            joint_names=WHEEL_JOINTS, preserve_order=True,
        )
        cfg.rewards["straight_drive"] = RewardTermCfg(
            func=straight_drive_cost, weight=-0.30, params={"asset_cfg": wheels},
        )
        cfg.rewards["stop_motion"] = RewardTermCfg(
            func=stop_motion_reward, weight=2.5, params={"asset_cfg": wheels},
        )
        if hybrid:
            cfg.rewards["leg_posture"].weight = 0.22
            cfg.rewards["stop_motion"].weight = 2.5
            cfg.rewards["stop_hold"] = RewardTermCfg(
                func=stop_hold_reward, weight=4.0, params={"asset_cfg": wheels},
            )
            cfg.rewards["stop_stance"] = RewardTermCfg(
                func=stop_stance_reward, weight=7.0, params={"asset_cfg": wheels},
            )
            cfg.rewards["stop_wheel"] = RewardTermCfg(
                func=stop_wheel_reward, weight=10.0, params={"asset_cfg": wheels},
            )
            cfg.rewards["fall"].weight = -300.0
            cfg.rewards["step_clearance"] = RewardTermCfg(
                func=step_clearance_reward, weight=0.85, params={"asset_cfg": wheels},
            )
            cfg.rewards["loaded_wheel_scrub"] = RewardTermCfg(
                func=loaded_wheel_scrub_cost, weight=-1.20, params={"asset_cfg": wheels},
            )
            cfg.rewards["skid_steer"] = RewardTermCfg(
                func=skid_steer_cost, weight=-1.50, params={"asset_cfg": wheels},
            )
            cfg.rewards["diagonal_swing"] = RewardTermCfg(func=diagonal_swing_reward, weight=1.20)
            cfg.rewards["wheel_placement"] = RewardTermCfg(
                func=wheel_placement_cost, weight=-0.80, params={"asset_cfg": wheels},
            )
            cfg.rewards["parking_pose"] = RewardTermCfg(
                func=parking_pose_cost, weight=-1.20, params={"asset_cfg": wheels},
            )
            cfg.rewards["phase_gait"] = RewardTermCfg(
                func=step_clearance_reward, weight=1.80, params={"asset_cfg": wheels},
            )
            cfg.rewards["lateral_gait"] = RewardTermCfg(
                func=lateral_gait_reward, weight=2.00, params={"asset_cfg": wheels},
            )
            cfg.rewards["late_swing_placement"] = RewardTermCfg(
                func=late_swing_placement_reward, weight=0.45, params={"asset_cfg": wheels},
            )
    if stairs:
        command = cfg.commands[COMMAND]
        command.stair_scene = True
        command.sample_stairs = not play
        if blind:
            command.blind = True
        if not play:
            command.rel_standing_envs = 0.30
            command.stop_after_motion_prob = 0.45 if blind else 0.25
            command.rel_straight_envs = 0.20
            command.rel_lateral_envs = 0.35
            command.rel_turn_envs = 0.35
        if base_only:
            return cfg
        cfg.rewards["linear_tracking"].weight = 3.5
        cfg.rewards["yaw_tracking"].weight = 1.8
        cfg.rewards["leg_posture"].weight = 0.24
        cfg.rewards["tilt"] = RewardTermCfg(func=stair_tilt, weight=-0.70)
        cfg.rewards["straight_drive"].weight = -0.16
        cfg.rewards["step_clearance"] = RewardTermCfg(
            func=supported_steps, weight=1.80, params={"asset_cfg": wheels},
        )
        del cfg.rewards["late_swing_placement"]
        cfg.rewards["stair_progress"] = RewardTermCfg(func=stair_progress, weight=2.1)
        if not play:
            if blind:
                cfg.rewards["stop_settle"] = RewardTermCfg(func=stop_settle, weight=-2.0)
                cfg.rewards["landing_brake"] = RewardTermCfg(func=landing_brake, weight=-3.0)
                cfg.rewards["rolling_speed_error"] = RewardTermCfg(func=rolling_speed_error, weight=-0.85)
                cfg.rewards["riser_wait"] = RewardTermCfg(func=riser_wait, weight=-1.5)
                cfg.rewards["ascent_stretch"] = RewardTermCfg(func=ascent_stretch, weight=-0.9)
                cfg.rewards["rolling_alignment"] = RewardTermCfg(func=rolling_alignment, weight=-0.65)
                cfg.rewards["front_knee_support"] = RewardTermCfg(func=front_knee_support, weight=-1.05)
                cfg.rewards["front_platform_motion"] = RewardTermCfg(func=front_platform_motion, weight=-0.55)
                cfg.rewards["stair_stop_balance"] = RewardTermCfg(func=stop_balance,weight=-.80)
                cfg.rewards["shank_clearance"] = RewardTermCfg(func=shank_clearance, weight=-0.95)
                cfg.rewards["platform_recovery"] = RewardTermCfg(func=platform_recovery, weight=-1.1)
                cfg.rewards["support_collapse"] = RewardTermCfg(func=support_collapse, weight=-0.85)
                cfg.rewards["descent_follow"] = RewardTermCfg(func=descent_follow, weight=-0.65)
                cfg.rewards["climb_coordination"] = RewardTermCfg(func=climb_coordination, weight=-0.65)
                cfg.rewards["rear_lag"] = RewardTermCfg(func=rear_lag, weight=-0.85)
                cfg.rewards["rear_catch_up"] = RewardTermCfg(func=rear_catch_up, weight=0.60)
                cfg.rewards["yaw_oscillation"] = RewardTermCfg(func=yaw_oscillation, weight=-0.80)
                cfg.rewards["stair_pair_delay"] = RewardTermCfg(func=stair_pair_delay, weight=-1.0)
                cfg.rewards["first_front_wait"] = RewardTermCfg(func=first_front_wait, weight=-1.5)
                cfg.rewards["front_pair_wait"] = RewardTermCfg(func=front_pair_wait, weight=-1.8)
                cfg.rewards["front_follow"] = RewardTermCfg(func=front_follow, weight=1.0)
                cfg.rewards["rear_pair_delay"] = RewardTermCfg(func=rear_pair_delay, weight=-1.8)
                # Retain all stair columns and the original shallow slopes.
                terrains = cfg.scene.terrain.terrain_generator.sub_terrains
                terrains["flat"].proportion -= 0.10
                terrains["race_grade"] = RaceGrade(proportion=0.10)
                cfg.rewards["blind_path"] = RewardTermCfg(func=blind_path_cost, weight=-0.28)
                cfg.rewards["ramp_tracking"] = RewardTermCfg(func=ramp_tracking, weight=1.25)
                cfg.rewards["ramp_alignment"] = RewardTermCfg(func=ramp_alignment, weight=-1.2)
                cfg.rewards["lateral_heading"] = RewardTermCfg(func=lateral_heading_cost, weight=-0.90)
            cfg.rewards["stair_balance"] = RewardTermCfg(func=stair_balance, weight=-0.65)
            cfg.rewards["climb_symmetry"] = RewardTermCfg(func=climb_symmetry_reward, weight=4.0)
            cfg.rewards["climb_splay"] = RewardTermCfg(func=climb_splay_cost, weight=-4.0)
            cfg.rewards["early_lift"] = RewardTermCfg(func=approach_motion, weight=-0.45)
            cfg.rewards["edge_lift"] = RewardTermCfg(func=clearance_reward, weight=1.20)
            cfg.rewards["action_excess"] = RewardTermCfg(func=action_excess, weight=-1.2)
            cfg.rewards["leg_extension"] = RewardTermCfg(func=leg_extension, weight=-0.60)
            cfg.rewards["command_error"] = RewardTermCfg(func=command_error, weight=-1.40)
            cfg.rewards["maneuver_progress"] = RewardTermCfg(func=maneuver_progress, weight=1.6)
            cfg.rewards["stance_width"] = RewardTermCfg(
                func=stance_width_cost, weight=-4.5, params={"asset_cfg": wheels},
            )
            cfg.rewards["crossing"] = RewardTermCfg(func=crossing_reward, weight=0.24)
            cfg.rewards["landing_impact"] = RewardTermCfg(func=impact_cost, weight=-0.35)
            for link in (("hip", "thigh", "calf") if blind else ("hip", "calf")):
                cfg.rewards[f"{link}_collision"] = RewardTermCfg(
                    func=leg_collision, weight=-2.5 if blind else -1.0, params={"sensor": f"{link}_contact"},
                )
    return cfg
