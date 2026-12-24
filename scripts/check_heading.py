"""Flat keyboard replay with heading and displacement relative to launch."""
import importlib
from check_motion import (torch, Path, argparse, load_env_cfg, load_rl_cfg,
    ManagerBasedRlEnv, RslRlVecEnvWrapper, MjlabOnPolicyRunner, asdict)
from common.registry import package_for_path
from common.terrain import stair_terrain
from common.tracking import VelocityTrace
from mjlab.utils.torch import configure_torch_backends


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    package = package_for_path(args.checkpoint)
    registry_mod = importlib.import_module(f"{package}.registry")
    driving_mod = importlib.import_module(f"{package}.driving")
    blind_task = registry_mod.BLIND_TASK
    command = driving_mod.COMMAND
    configure_torch_backends()
    cfg = load_env_cfg(blind_task, play=True)
    cfg.scene.num_envs = 1
    cfg.scene.terrain = stair_terrain(True, "flat")
    cmd = cfg.commands[command]
    cmd.resampling_time_range = (1e6, 1e6)
    cmd.rel_standing_envs = 0.
    cmd.ranges.lin_vel_x = cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0., 0.)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg, device=device)
    trace = VelocityTrace(args.checkpoint, "heading")
    try:
        agent = load_rl_cfg(blind_task)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=device)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=device)
        actor = runner.get_inference_policy(device=device)
        data = env.scene["robot"].data
        term = env.command_manager.get_term(command)
        print("key mean MAE final_deg peak_abs_deg along_m left_m path_deg")
        for key, unit in zip("WSADQE", torch.eye(3, device=device).repeat_interleave(2, 0)):
            if key in "SDE":
                unit = -unit
            wrapped.reset()
            obs = wrapped.get_observations()
            target = unit[None] * 0.3
            samples = []
            trace.step = 0
            for i in range(-round(1/env.step_dt), round(4/env.step_dt)):
                if i == 0:
                    start = data.root_link_pos_w[0,:2].clone()
                    h = data.heading_w[0].clone()
                    axis = torch.stack((h.cos(), h.sin()))
                    left = torch.stack((-h.sin(), h.cos()))
                    direction = axis*unit[0] + left*unit[1]
                term.apply_replay_target(target if i >= 0 else target*0)
                obs, _, done, _ = wrapped.step(actor(obs))
                if done.item():
                    raise RuntimeError(f"{key} reset at step {i}")
                if i < 0:
                    continue
                prefix = "Test/" + key
                trace.record(data, target, (prefix,))
                delta = data.root_link_pos_w[0,:2] - start
                angle = data.heading_w[0] - h
                deg = torch.atan2(angle.sin(), angle.cos()).rad2deg()
                along = delta @ direction
                cross = delta @ torch.stack((-direction[1], direction[0]))
                speed = data.root_link_lin_vel_w[0,:2] @ direction + data.root_link_ang_vel_w[0,2]*unit[2]
                samples.append(torch.stack((speed, deg)))
                if key in "WSAD" and i % 2:
                    for label, val in (("heading_deg", deg), ("cross_cm", cross*100)):
                        trace.actual.add_scalar(f"{prefix}/{label}", val.item(), i+1)
                        trace.target.add_scalar(f"{prefix}/{label}", 0., i+1)
            values = torch.stack(samples)
            v = values[round(.6/env.step_dt):,0]
            print(key, *(round(x.item(), 4) for x in (v.mean(), (v-.3).abs().mean(), deg,
                values[:,1].abs().max(), along, cross, torch.atan2(cross, along).rad2deg())), flush=True)
    finally:
        trace.close()
        env.close()


if __name__ == "__main__":
    main()
