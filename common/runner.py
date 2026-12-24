"""Shared runner for recording code, robot assets, and dependencies used by a run."""

from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner

from .rollout import MirrorRollout, RobotRollout
from .snapshot import PROJECT, write_snapshot


class RobotRunner(MjlabOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        source = train_cfg.get("initial_actor")
        if source and train_cfg.get("resume"):
            raise ValueError("Choose actor initialization or full checkpoint resume.")
        symmetry = bool(getattr(env.unwrapped.cfg, "symmetry_mirror", False))
        if "invalid_physics" in env.unwrapped.termination_manager.active_terms:
            env.unwrapped.stair_transition_steps = 3000 * train_cfg["num_steps_per_env"]
            env = RobotRollout(env.env, clip_actions=env.clip_actions, symmetry=symmetry)
        elif symmetry:
            env = MirrorRollout(env.env, clip_actions=env.clip_actions)
        super().__init__(env, train_cfg, log_dir, device)
        if source:
            self._initialize_stair_actor(Path(source).expanduser())

    def learn(self,*args,**kwargs):
        try:
            result = super().learn(*args,**kwargs)
        except KeyboardInterrupt:
            if self.logger.log_dir:
                path=str(Path(self.logger.log_dir)/"model_interrupted.pt")
                self.save(path)
                print(f"[train] Saved interrupted training to {path}",flush=True)
                self._write_source_snapshot()
            raise
        self._write_source_snapshot()
        return result

    def _initialize_stair_actor(self, path: Path) -> None:
        source = torch.load(path, map_location=self.device, weights_only=True)["actor_state_dict"]
        actor = self.alg.get_policy()
        target = actor.state_dict()
        old_input = source["mlp.0.weight"].shape[1]
        new_input = target["mlp.0.weight"].shape[1]
        if old_input > new_input:
            raise ValueError("Initial actor has more observations than the target task.")
        if source["mlp.6.bias"].numel() != target["mlp.6.bias"].numel():
            raise ValueError("Actor initialization expects matching action outputs.")
        if any(source[name].shape != target[name].shape for name in target
               if name.startswith("mlp.") and not name.startswith("mlp.0.")):
            raise ValueError("Initial actor hidden layers do not match the target network.")
        for name, value in target.items():
            if name.startswith("distribution."):
                continue  # Start with the stair task's exploration scale.
            if name == "obs_normalizer.count":
                value.fill_(4096)
            elif name == "mlp.0.weight":
                value.zero_()
                value[:, :old_input].copy_(source[name])
            elif name.startswith("obs_normalizer."):
                value[..., :old_input].copy_(source[name])
            else:
                value.copy_(source[name])
        actor.load_state_dict(target)
        print(f"[INFO] Initialized actor from {path} (observations {old_input} -> {new_input}); "
              f"critic and optimizer start fresh.", flush=True)

    def _write_source_snapshot(self, overwrite: bool = False) -> None:
        if self.logger.disable_logs or not self.logger.log_dir:
            return
        write_snapshot(
            Path(self.logger.log_dir), project=PROJECT, overwrite=overwrite,
            extra={"experiment": self.cfg["experiment_name"],
                   "initial_actor": self.cfg.get("initial_actor")},
        )

    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        # The standard MJLab entry point lives in the reused Python environment.
        self.logger.git_status_repos[:] = [__file__]
        self._write_source_snapshot()
