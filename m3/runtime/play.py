"""Replay M3 checkpoints or check the robot with a fixed wheel command."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer

from ..env.locomotion.driving import COMMAND
from ..env.locomotion.hybrid import wheel_centers_body
from ..registry import BLIND_TASK, FOUNDATION_TASK, HYBRID_TASK, STAIRS_TASK, MANEUVER_TASK, CREST_TASK, PRECISION_TASK, TASKS
from ..spec.robot import LEGS, STAND_CALF_OFFSET, WHEEL_HALF_TRACK, WHEEL_RADIUS, WHEEL_TARGET_LIMIT
from ..env.locomotion.stairs import StairProgress
from common.scene.terrain import stair_terrain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--agent", choices=("trained", "zero", "drive"), default="trained")
    parser.add_argument("--checkpoint-file", type=Path)
    parser.add_argument("--command", nargs=2, type=float, metavar=("VX", "YAW"))
    parser.add_argument("--lateral-speed", type=float, default=0.0, metavar="VY")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--headless-steps", type=int, default=0)
    parser.add_argument("--follow-camera", action="store_true")
    parser.add_argument("--wheel-friction", type=float, help="Override wheel friction for M3-Hybrid or M3-Stairs replay.")
    parser.add_argument("--stairs-start", choices=("single", "up", "course", "top", "flat", "race"), default="course")
    parser.add_argument("--stairs-distance", type=float, default=3.0)
    parser.add_argument("--spawn", type=int, choices=(1, 2, 3), default=1,
                        help="1 stairs, 2 ramp, 3 pit entrance")
    # Older launcher windows may still send this retired flag. No pose override.
    parser.add_argument("--match-stand-height", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-stand-controller", action="store_true",
                        help="Disable deterministic flat-ground zero-command standing.")
    parser.add_argument("--stand-debug", action="store_true",
                        help="Print standing controller transitions.")
    parser.add_argument("--mirror-symmetry", action="store_true",
                        help="Enable left-right mirror symmetry mapping (not recommended).")
    args = parser.parse_args()
    if not 0.6 <= args.stairs_distance <= 4:
        parser.error("stairs distance must be between 0.6 and 4 m")
    if args.agent == "trained" and (args.checkpoint_file is None or not args.checkpoint_file.is_file()):
        parser.error("trained mode requires an existing --checkpoint-file")
    if args.headless_steps < 0:
        parser.error("--headless-steps must be non-negative")
    stairs = args.task in (STAIRS_TASK, FOUNDATION_TASK, BLIND_TASK, "M3-Proprio", MANEUVER_TASK, CREST_TASK, PRECISION_TASK)
    hybrid = args.task in (HYBRID_TASK, STAIRS_TASK, FOUNDATION_TASK, BLIND_TASK, "M3-Proprio", MANEUVER_TASK, CREST_TASK, PRECISION_TASK)
    vx, yaw = args.command if args.command is not None else (0.0 if hybrid else 0.5, 0.0)
    vy = args.lateral_speed
    if not (-1.5 <= vx <= 1.5 and -1.5 <= yaw <= 1.5):
        parser.error("command values must be between -1.5 and 1.5")
    if not (-0.32 <= vy <= 0.32):
        parser.error("--lateral-speed must be between -0.32 and 0.32 m/s")
    if vy and (not hybrid or args.agent == "drive"):
        parser.error("lateral stepping requires a M3-Hybrid policy")
    if args.wheel_friction is not None and (not hybrid or not 0.4 <= args.wheel_friction <= 1.6):
        parser.error("--wheel-friction requires M3-Hybrid and a value between 0.4 and 1.6")

    configure_torch_backends()
    cfg = load_env_cfg(args.task, play=True)
    if args.agent == "trained" and args.task == PRECISION_TASK:
        from .deploy.policy import Actor
        from .deploy.sensor_filter import PROFILE
        actor = Actor(args.checkpoint_file).to(args.device)
        cfg.lateral_handover = actor.lateral_handover
        if actor.profile == PROFILE:
            from ..rl.training.sensor import configure_velocity
            configure_velocity(cfg)
    race_spawn = args.spawn if args.stairs_start == "race" else None
    if race_spawn is not None:
        from common.replay.race import configure_race_replay
        configure_race_replay(cfg, race_spawn)
    elif stairs:
        cfg.scene.terrain = stair_terrain(play=True, start=args.stairs_start, distance=args.stairs_distance)
        cfg.viewer.distance = 5.4
    if args.wheel_friction is not None:
        cfg.events["wheel_friction"].params["ranges"] = (args.wheel_friction, args.wheel_friction)
    agent_cfg = load_rl_cfg(args.task)
    command = cfg.commands[COMMAND]
    command.rel_standing_envs = 0.0
    command.resampling_time_range = (1e6, 1e6)
    command.ranges.lin_vel_x = (vx, vx)
    command.ranges.lin_vel_y = (vy, vy)
    command.ranges.ang_vel_z = (yaw, yaw)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    trace = None
    race = None
    if race_spawn is not None:
        from common.replay.race import RaceReplay, RaceReplayViewer, spawn_position
        race = RaceReplay(env, race_spawn)
    try:
        if os.environ.get("ROBOT_REPLAY_COMMAND_FILE"):
            from common.replay.replay_control import ReplayControl

            term = env.command_manager.get_term(COMMAND)
            command_filter = term.apply_replay_target
            control = ReplayControl.from_environment(lateral=hybrid)
            if race is not None:
                race.control = control
                control.attach_mjlab(env, command_filter, reset_handler=race.select_spawn)
            else:
                control.attach_mjlab(env, command_filter)
        follow = args.follow_camera or bool(race is not None and race.control and race.control.follow_camera)
        if follow:
            cfg.viewer.origin_type = cfg.viewer.OriginType.ASSET_ROOT
        elif race is not None:
            x, y, z = spawn_position(env, race_spawn).tolist()
            cfg.viewer.lookat = (x, y, z + 0.25)
        elif not args.follow_camera:
            x, y, z = env.scene.env_origins[0].tolist()
            cfg.viewer.origin_type = cfg.viewer.OriginType.WORLD
            cfg.viewer.lookat = (x, y, z + 0.25)
        if stairs and cfg.viewer.origin_type == cfg.viewer.OriginType.WORLD and args.stairs_start == "course":
            x, y, z = env.scene.env_origins[0].tolist()
            cfg.viewer.lookat = (x + 1.5, y, z + 0.25)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        if args.agent == "trained" and args.task == PRECISION_TASK:
            # Identical path for regular replay, standalone simulation and export.
            if actor.stride is not None:
                print("[M3] V20 stride policy")
            elif actor.rolling is not None:
                print("[M3] V19 rolling policy")
            else:
                print("[M3] Direct network actions, no parking override")
            def policy(obs):
                return actor(obs["actor"])
        elif args.agent == "trained":
            runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device=args.device)
            runner.load(str(args.checkpoint_file), load_cfg={"actor": True}, map_location=args.device)
            policy = runner.get_inference_policy(device=args.device)
        else:
            policy = _diagnostic_policy(env, wrapped.num_actions, args.agent, vx, yaw)
        if hybrid and args.mirror_symmetry:
            from common.replay.symmetry import MirrorPolicy

            policy = MirrorPolicy(policy, env)
        if args.task == CREST_TASK and not args.no_stand_controller and args.agent == "trained":
            from ..env.locomotion.park import ProprioPark
            policy = ProprioPark(env).wrap(policy)
        elif hybrid and args.task not in (MANEUVER_TASK, CREST_TASK, PRECISION_TASK) and not args.no_stand_controller:
            from common.replay.stand import FlatStandController

            policy = FlatStandController(env, stand_calf_offset=STAND_CALF_OFFSET, debug=args.stand_debug).wrap(policy)

        if args.agent == "trained" and os.environ.get("ROBOT_REPLAY_COMMAND_FILE"):
            from common.replay.tracking import VelocityTrace

            trace = VelocityTrace(args.checkpoint_file, "replay")
            from common.replay.path_trace import PathTrace
            path_trace = PathTrace()
            robot = env.scene["robot"]
            if hybrid:
                from ..spec.constants import WHEEL_JOINTS
                wheel_ids,_ = robot.find_joints(WHEEL_JOINTS,preserve_order=True)
            step = wrapped.step

            def tracked_step(actions):
                request = term.request.clone()
                transition = step(actions)
                if not transition[2][0]:
                    data = robot.data
                    trace.record(data, request)
                    if hybrid and trace.step % 2 == 0:
                        g = data.projected_gravity_b[0]
                        sample = torch.cat((request[0],data.root_link_pos_w[0,:2],
                            data.heading_w[:1],torch.stack((torch.atan2(-g[1],-g[2]),g[0].clamp(-1,1).asin())),
                            data.joint_vel[0,wheel_ids],data.joint_vel_target[0,wheel_ids])).tolist()
                        path_trace.record(trace.actual,trace.step,sample[:3],sample[3:5],
                                          *sample[5:8],sample[8:12],sample[12:])
                else:
                    path_trace.reset()
                return transition

            wrapped.step = tracked_step
        if args.headless_steps:
            _run_headless(env, wrapped, policy, args.headless_steps)
        elif race is not None:
            print("[race] 1 楼梯前 · 2 斜坡前 · 3 坑区入口前 · 空格回到当前重生点", flush=True)
            RaceReplayViewer(wrapped, policy, race).run()
        else:
            NativeMujocoViewer(wrapped, policy).run()
    finally:
        if trace is not None:
            trace.close()
        env.close()


def _diagnostic_policy(env, num_actions: int, agent: str, vx: float, yaw: float):
    action = torch.zeros((env.num_envs, num_actions), device=env.device)
    if agent == "zero":
        return lambda _obs: action

    leg_dim = env.action_manager.get_term("legs").action_dim
    wheel_names = env.action_manager.get_term("wheels").target_names
    sides = action.new_tensor([-1.0 if name.startswith(("FL_", "RL_")) else 1.0 for name in wheel_names])
    robot = env.scene["robot"]

    def drive(_obs):
        measured_yaw = robot.data.root_link_ang_vel_b[:, 2:3]
        # Proportional correction compensates for skid-steering losses.
        corrected_yaw = yaw + 2.5 * (yaw - measured_yaw)
        wheel_speeds = (vx + sides * WHEEL_HALF_TRACK * corrected_yaw) / WHEEL_RADIUS
        action[:, leg_dim:] = wheel_speeds / WHEEL_TARGET_LIMIT
        return action

    return drive


def _run_headless(env, wrapped, policy, steps: int) -> None:
    robot = env.scene["robot"]
    obs = wrapped.get_observations()
    resets = torch.zeros((), device=env.device)
    velocity_sum = torch.zeros(3, device=env.device)
    stairs = (env.cfg.commands[COMMAND].stair_scene
              and "flat" not in env.scene.terrain.cfg.terrain_generator.sub_terrains)
    if stairs:
        progress = StairProgress(env)
        milestones = torch.zeros(4, device=env.device, dtype=torch.bool)
        wheel_ids = env.action_manager.get_term("wheels").target_ids
        leg_ids = env.action_manager.get_term("legs").target_ids
        peaks = torch.zeros(5, device=env.device)
    with torch.inference_mode():
        for step in range(steps):
            obs, _, dones, _ = wrapped.step(policy(obs))
            resets += dones.sum()
            if stairs:
                if dones[0]:
                    progress = StairProgress(env)
                progress.update(env)
                milestones[0] |= (progress.highest[0, :2] > 0).all()
                milestones[1] |= (progress.highest[0, 2:] > 0).all()
                milestones[2] |= progress.summit[0]
                milestones[3] |= progress.exit[0]
                data = robot.data
                lateral = data.root_link_pos_w[0, 1] - env.scene.env_origins[0, 1]
                peaks = torch.maximum(peaks, torch.stack((
                    lateral.abs(), data.joint_vel_target[0, wheel_ids].abs().max(),
                    data.joint_vel[0, wheel_ids].abs().max(), data.qfrc_actuator[0, wheel_ids].abs().max(),
                    data.qfrc_actuator[0, leg_ids].abs().max(),
                )))
            if step >= steps // 2:
                velocity_sum[:2] += robot.data.root_link_lin_vel_b[0, :2]
                velocity_sum[2] += robot.data.root_link_ang_vel_b[0, 2]
    vx, vy, yaw = (velocity_sum / (steps - steps // 2)).tolist()
    height = (robot.data.root_link_pos_w[0, 2] - env.scene.env_origins[0, 2]).item()
    joints = robot.data.joint_vel[0]
    if not torch.isfinite(joints).all() or not torch.isfinite(velocity_sum).all():
        raise RuntimeError("仿真状态出现 NaN 或 Inf。")
    print(f"完成 {steps} 步 · 后半段均速 vx={vx:+.3f} m/s, vy={vy:+.3f} m/s, yaw={yaw:+.3f} rad/s "
          f"· 末帧机身相对出生地面高度 {height:.3f} m · 重置 {int(resets.item())} 次")
    body_ids, _ = robot.find_bodies(tuple(f"{leg}_foot" for leg in LEGS), preserve_order=True)
    centers = wheel_centers_body(env, body_ids)[0]
    rear_offset = abs(centers[2, 0] - centers[3, 0]).item()
    wheel_targets = robot.data.joint_vel_target[0, env.action_manager.get_term("wheels").target_ids]
    print(f"末帧左右后轮纵向差 {rear_offset * 100:.1f} cm · 最大绝对轮速目标 {wheel_targets.abs().max().item():.3f} rad/s")
    if stairs:
        labels = ("双前轮过首阶", "双后轮过首阶", "稳定登顶", "到达下楼出口")
        scene = next(iter(env.scene.terrain.cfg.terrain_generator.sub_terrains))
        checks = list(zip(labels, milestones.tolist()))
        if scene == "top":
            checks = checks[3:]
        elif scene != "course":
            checks = checks[:3]
        print(" · ".join(f"{name} {'是' if reached else '否'}" for name, reached in checks))
        drift, target, speed, wheel_torque, leg_torque = peaks.tolist()
        print(f"最大侧偏 {drift:.3f} m · 轮速峰值目标/实测 {target:.2f}/{speed:.2f} rad/s "
              f"· 轮/腿力矩峰值 {wheel_torque:.2f}/{leg_torque:.2f} N·m")


if __name__ == "__main__":
    main()
