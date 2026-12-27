"""Rollout wrappers for invalid-physics recovery and left-right mirror symmetry."""

import math

import torch
from mjlab.rl import RslRlVecEnvWrapper

from ..replay.symmetry import MirrorSymmetry
from ..scene.terms import COMMAND
from ..scene.terrain import _has_stairs, _mask


def _bad_rows(observations, num_envs: int) -> torch.Tensor:
    bad = None
    for values in observations.values():
        invalid = ~torch.isfinite(values).reshape(num_envs, -1).all(dim=1)
        bad = invalid if bad is None else bad | invalid
    return bad


class MirrorRollout(RslRlVecEnvWrapper):
    """Present left lateral commands in the mirrored right-lateral frame."""

    def __init__(self, env, clip_actions, symmetry=True):
        super().__init__(env, clip_actions=clip_actions)
        self.symmetry = MirrorSymmetry(self.unwrapped) if symmetry else None
        self._refresh()

    def _command(self) -> torch.Tensor:
        return self.unwrapped.command_manager.get_term(COMMAND).command

    def _refresh(self):
        if self.symmetry is not None:
            self.symmetry.flag = self.symmetry.command_flag(self._command())
        return self.symmetry

    def _mirror_obs(self, obs):
        if self.symmetry is None:
            return obs
        self._refresh()
        return self.symmetry.mirror_observation(obs)

    def _with_loss_mask(self, obs):
        if not getattr(self.unwrapped.cfg, "train_loss_mask", False):
            return obs
        cfg = self.unwrapped.cfg
        if getattr(cfg, "train_loss_mask_flat_only", False):
            mask = _mask(self.unwrapped, "flat")
        else:
            mask = _has_stairs(self.unwrapped)
            if getattr(cfg, "train_loss_mask_flat", False):
                mask = mask | _mask(self.unwrapped, "flat")
        obs["loss_mask"] = mask.float().unsqueeze(1)
        extra = getattr(getattr(cfg,"m3_recipe",None),"critic_features",None)
        if extra is not None:
            if self.symmetry is not None:
                raise ValueError("Unmirrored critic features require unmirrored rollout")
            obs["critic"] = torch.cat((obs["critic"],extra(self.unwrapped)),dim=-1)
        return obs

    def get_observations(self):
        return self._with_loss_mask(self._mirror_obs(super().get_observations()))

    def reset(self):
        obs, extras = super().reset()
        return self._with_loss_mask(self._mirror_obs(obs)), extras

    def step(self, actions: torch.Tensor):
        if self.symmetry is not None:
            actions = self.symmetry.mirror_actions(actions)
        obs, rewards, dones, extras = super().step(actions)
        return self._mirror_obs(obs), rewards, dones, extras


class RobotRollout(MirrorRollout):
    """Keep numerical physics failures local to their episode."""

    def __init__(self, env, clip_actions, symmetry=True):
        super().__init__(env, clip_actions=clip_actions, symmetry=symmetry)

    def step(self, actions: torch.Tensor):
        if self.symmetry is not None:
            actions = self.symmetry.mirror_actions(actions)
        if not torch.isfinite(actions).all():
            raise ValueError("Policy produced NaN/Inf actions before the physics step.")

        # The wrapper clips before the action manager. Preserve excess for the reward.
        excess = (actions.abs() - 1.0).clamp_min(0)
        self.unwrapped.action_excess = excess.clamp_max(5).mean(1)
        bounded = actions.clamp(-self.clip_actions, self.clip_actions) if self.clip_actions is not None else actions
        obs, rewards, dones, extras = RslRlVecEnvWrapper.step(self, bounded)
        if "time_outs" in extras:
            failed_physics = self.unwrapped.termination_manager.get_term("invalid_physics")
            extras["time_outs"] = extras["time_outs"] & ~failed_physics
        invalid = _bad_rows(obs, self.num_envs) | ~torch.isfinite(rewards)
        if not invalid.any():
            return self._with_loss_mask(self._mirror_obs(obs)), rewards, dones, extras

        ids = invalid.nonzero(as_tuple=False).flatten()
        if ids.numel() > max(1, int(self.num_envs * 0.02)):
            raise ValueError(f"Found nonfinite rollout data in {ids.numel()}/{self.num_envs} environments.")

        first = int(ids[0].item())
        terms = [
            name for name, values in self.unwrapped.observation_manager.get_active_iterable_terms(first)
            if not all(math.isfinite(value) for value in values)
        ]
        print(f"[rollout] Resetting {ids.numel()} invalid env(s), first={first}, "
              f"observation terms={terms}, step={self.unwrapped.common_step_counter}.", flush=True)

        # reset() can reuse the underlying extras dictionary and simulator buffers.
        extras = dict(extras)
        extras["log"] = dict(extras.get("log", {}))
        if "time_outs" in extras:
            extras["time_outs"] = extras["time_outs"].clone()
            extras["time_outs"][ids] = False
        reset_obs, _ = self.env.reset(env_ids=ids)
        if _bad_rows(reset_obs, self.num_envs)[ids].any():
            raise ValueError(f"Reset still produced invalid observations for env(s) {ids.tolist()}.")

        for key in obs.keys():
            obs[key][ids] = reset_obs[key][ids]
        rewards[ids] = -1.0
        dones[ids] = 1
        extras["log"]["Diagnostics/late_nonfinite_resets"] = ids.numel()
        return self._with_loss_mask(self._mirror_obs(obs)), rewards, dones, extras
