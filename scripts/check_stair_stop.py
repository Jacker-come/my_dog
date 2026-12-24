"""Test uphill stop and restart at three release timings and four speeds."""
import importlib
from check_motion import (torch, Path, argparse, load_env_cfg, load_rl_cfg,
    ManagerBasedRlEnv, RslRlVecEnvWrapper, MjlabOnPolicyRunner, asdict)
from common.registry import package_for_path
from common.terrain import stair_terrain
from mjlab.utils.torch import configure_torch_backends


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pause-seconds",type=float,default=2.)
    args = parser.parse_args()
    package = package_for_path(args.checkpoint)
    registry_mod = importlib.import_module(f"{package}.registry")
    driving_mod = importlib.import_module(f"{package}.driving")
    stairs_mod = importlib.import_module(f"{package}.stairs")
    blind_task = registry_mod.BLIND_TASK
    command = driving_mod.COMMAND
    StairProgress = stairs_mod.StairProgress
    configure_torch_backends()
    cfg = load_env_cfg(blind_task, play=True)
    cfg.seed = args.seed
    cfg.scene.num_envs = 12
    cfg.scene.terrain = stair_terrain(True, "course", 1.7)
    cmd = cfg.commands[command]
    cmd.resampling_time_range = (1e6, 1e6)
    cmd.rel_standing_envs = 0.
    cmd.ranges.lin_vel_x = cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0., 0.)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        agent = load_rl_cfg(blind_task)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=device)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=device)
        actor = runner.get_inference_policy(device=device)
        data = env.scene["robot"].data
        term = env.command_manager.get_term(command)
        n = env.num_envs
        speeds = torch.tensor([0.30, 0.28, 0.32, 0.35] * 3, device=device)
        delay = torch.arange(n, device=device) // 4 * round(0.14 / env.step_dt)
        when = torch.full_like(delay, -1)
        alive = torch.ones_like(delay, dtype=torch.bool)
        state = StairProgress(env)
        hold = round(args.pause_seconds / env.step_dt)
        warmup = round(1 / env.step_dt)
        horizon = hold+round(3/env.step_dt)
        history = []
        compute = env.command_manager.compute

        def send_command(*args, **kwargs):
            compute(*args, **kwargs)
            # Apply the command before observations are collected, like replay_control.
            hit = (state.highest[:, :2].amin(1) == 3) & (when < 0) & alive
            when[hit] = tick + delay[hit]
            pause = (when >= 0) & (tick >= when) & (tick < when + hold)
            raw = torch.zeros_like(term.request)
            raw[:, 0] = speeds * (~pause) * (tick >= 0)
            term.apply_replay_target(raw)

        tick = -warmup
        env.command_manager.compute = send_command
        wrapped.reset()
        obs = wrapped.get_observations()
        for tick in range(-warmup, round((14+args.pause_seconds) / env.step_dt)):
            action = actor(obs).clamp(-1, 1)
            obs, _, done, _ = wrapped.step(action)
            state.update(env)
            alive &= ~done.bool()
            history.append(torch.cat((
                state.highest.float(), data.root_link_pos_w[:, :1], alive[:, None],
                state.summit[:, None], data.projected_gravity_b[:, :1].asin().rad2deg(),
            ), dim=1))
        samples = torch.stack(history).cpu()
        print("速度  延迟(s)  松键时已到级数(左前/右前/左后/右后)  停车位移(cm)  最大仰角(度)  结果")
        for j, t in enumerate(when.tolist()):
            r = samples[t+warmup:t+warmup+horizon, j]
            if t < 0 or len(r) < horizon:
                print(j, "未覆盖")
                continue
            valid = r[r[:, 5] > 0]
            drift = (r[hold, 4] - r[0, 4]).item()*100 if len(valid) > hold else float("nan")
            peak = -valid[:, 7].min().item() if len(valid) else float("nan")
            result = "重置" if len(valid) < horizon else ("登顶" if r[-1, 6] else "未登顶")
            print(f"{speeds[j]:.2f} {delay[j]*env.step_dt:.2f} {r[0,:4].int().tolist()} "
                  f"{drift:+.1f} {peak:.1f} {result}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
