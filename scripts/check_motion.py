"""Compare six pure commands on flat terrain with the deterministic stair actor."""

import argparse
from dataclasses import asdict
import importlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from common.registry import package_for_path
from common.terrain import stair_terrain


@torch.inference_mode()
def measure(env, wrapped, policy, trace=None, keyboard=False, *,
            command, wheel_bodies, wheel_centers_body):
    robot = env.scene["robot"]
    ids, _ = robot.find_bodies(wheel_bodies, preserve_order=True)
    speeds = [0.30, 0.30, 0.30] if keyboard else [0.30, 0.20, 0.50]
    target = torch.diag(torch.tensor(speeds, device=env.device)).repeat_interleave(2, 0)
    target[1::2] *= -1
    wrapped.reset()
    term = env.command_manager.get_term(command)
    term.apply_replay_target(target)
    obs = wrapped.get_observations()
    samples = []
    resets = torch.zeros(6, device=env.device)
    for step in range(150):
        actions = policy(obs)
        obs, _, done, _ = wrapped.step(actions)
        if trace is not None:
            trace.record(robot.data, target, ("Test/W", "Test/S", "Test/A", "Test/D", "Test/Q", "Test/E"))
        resets += done
        term.apply_replay_target(target)
        if step >= 30:
            wheels = wheel_centers_body(env, ids)
            width = wheels[:, 0, 1] - wheels[:, 1, 1]
            samples.append(torch.stack((
                robot.data.root_link_lin_vel_b[:, 0], robot.data.root_link_lin_vel_b[:, 1],
                robot.data.root_link_ang_vel_b[:, 2], width,
            ), dim=1))
    values = torch.stack(samples).mean(0)
    print("指令       vx(m/s)   vy(m/s)   yaw(rad/s)   前轮距(cm)   重置")
    for name, row, count in zip(("前进", "后退", "左移", "右移", "左转", "右转"), values.tolist(), resets.tolist()):
        vx, vy, yaw, width = row
        print(f"{name}      {vx:+.3f}    {vy:+.3f}      {yaw:+.3f}       {width*100:.1f}       {int(count)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--keyboard", action="store_true", help="Use the launcher keyboard speeds")
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--task", default=None)
    args = parser.parse_args()
    packages = {package_for_path(f) for f in args.checkpoints}
    if len(packages) != 1:
        parser.error("Test checkpoints from one robot in separate calls.")
    package = packages.pop()
    robot_mod = importlib.import_module(f"{package}.robot")
    hybrid_mod = importlib.import_module(f"{package}.hybrid")
    registry_mod = importlib.import_module(f"{package}.registry")
    driving_mod = importlib.import_module(f"{package}.driving")
    command = driving_mod.COMMAND
    blind_task, stairs_task = registry_mod.BLIND_TASK, registry_mod.STAIRS_TASK
    if args.task is not None:
        if args.task not in (blind_task, stairs_task):
            parser.error(f"Task must be {blind_task} or {stairs_task}.")
        task = args.task
    else:
        parser_tasks = {
            blind_task if "blind" in str(f.resolve()).lower() else stairs_task
            for f in args.checkpoints
        }
        if len(parser_tasks) != 1:
            parser.error("Test blind and scanned checkpoints in separate calls, or pass --task.")
        task = parser_tasks.pop()
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 6
    cfg.scene.terrain = stair_terrain(True, "flat")
    cfg.commands[command].resampling_time_range = (1e6, 1e6)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        agent = load_rl_cfg(task)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=device)
        for checkpoint in args.checkpoints:
            runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=device)
            print(checkpoint)
            trace = None
            if args.tensorboard:
                from common.tracking import VelocityTrace
                trace = VelocityTrace(checkpoint, "keyboard" if args.keyboard else "test")
            try:
                measure(env, wrapped, runner.get_inference_policy(device=device), trace, args.keyboard,
                        command=command, wheel_bodies=robot_mod.WHEEL_BODIES,
                        wheel_centers_body=hybrid_mod.wheel_centers_body)
            finally:
                if trace is not None:
                    trace.close()
    finally:
        env.close()


if __name__ == "__main__":
    main()
