"""Legacy/shared left-right mirror symmetry utility for wheeled quadruped observations and actions."""

from __future__ import annotations

import re
import torch

from ..scene.terms import COMMAND

SIDE_SWAP = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}


def _swap_side(name: str) -> str:
    match = re.match(r"^(FL|FR|RL|RR)([_-].*)$", name)
    if match is None:
        raise ValueError(f"Cannot mirror non-leg name: {name}")
    return SIDE_SWAP[match.group(1)] + match.group(2)


def _is_hip(name: str) -> bool:
    return bool(re.search(r"[_-]hip[_-]joint$", name))


def _joint_mapping(names: list[str]):
    index = {name: i for i, name in enumerate(names)}
    perm = torch.empty(len(names), dtype=torch.long)
    sign = torch.ones(len(names))
    for i, name in enumerate(names):
        other = _swap_side(name)
        if other not in index:
            raise ValueError(f"Missing mirrored joint: {other}")
        perm[i] = index[other]
        if _is_hip(name):
            sign[i] = -1.0
    return perm, sign


def _side_swap_order(count: int):
    if count != 4:
        raise ValueError("Expected four wheels")
    return torch.tensor([1, 0, 3, 2], dtype=torch.long), torch.ones(4)


class MirrorSymmetry:
    """Mirror state/action between left and right halves of a symmetric robot."""

    def __init__(self, env):
        unwrapped = getattr(env, "unwrapped", env)
        self.env = unwrapped
        actions = unwrapped.action_manager
        legs = actions.get_term("legs")
        wheels = actions.get_term("wheels")
        self.action_names = list(legs.target_names) + list(wheels.target_names)
        self.action_perm = torch.cat([
            _joint_mapping(list(legs.target_names))[0],
            _joint_mapping(list(wheels.target_names))[0],
        ])
        self.action_sign = torch.cat([
            _joint_mapping(list(legs.target_names))[1],
            _joint_mapping(list(wheels.target_names))[1],
        ])
        self.specs: dict[str, list[tuple[int, int, torch.Tensor, torch.Tensor]]] = {}
        manager = unwrapped.observation_manager
        for group, term_names in manager._group_obs_term_names.items():
            dims = manager._group_obs_term_dim[group]
            cfgs = manager._group_obs_term_cfgs[group]
            offset = 0
            specs = []
            for name, dim, cfg in zip(term_names, dims, cfgs):
                size = dim[0] if isinstance(dim, tuple) else int(dim)
                frame_perm, frame_sign = self._term_mapping(name, cfg)
                frame = len(frame_perm)
                if size % frame:
                    raise ValueError(f"Unexpected observation size for {name}: {size}/{frame}")
                frames = size // frame
                perm = frame_perm.repeat(frames)
                sign = frame_sign.repeat(frames)
                specs.append((offset, offset + size, perm, sign))
                offset += size
            self.specs[group] = specs
        self.flag = torch.zeros(unwrapped.num_envs, dtype=torch.bool, device=unwrapped.device)

    def _term_mapping(self, name: str, cfg):
        if name == "base_ang_vel":
            return torch.arange(3), torch.tensor([-1.0, 1.0, -1.0])
        if name in ("gravity", "projected_gravity"):
            return torch.arange(3), torch.tensor([1.0, -1.0, 1.0])
        if name == "command":
            return torch.arange(3), torch.tensor([1.0, -1.0, -1.0])
        if name == "base_lin_vel":
            return torch.arange(3), torch.tensor([1.0, -1.0, 1.0])
        if name in ("leg_pos", "leg_vel", "wheel_vel"):
            params = getattr(cfg, "params", {}) or {}
            asset_cfg = params.get("asset_cfg") if isinstance(params, dict) else None
            names = list(asset_cfg.joint_names)
            return _joint_mapping(names)
        if name in ("wheel_contact", "wheel_air_time"):
            return _side_swap_order(4)
        if name == "last_action":
            return self.action_perm.clone(), self.action_sign.clone()
        if name == "step_phase":
            return torch.arange(2), torch.ones(2)
        raise ValueError(f"Mirror symmetry does not support observation term: {name}")

    def command_flag(self, command: torch.Tensor) -> torch.Tensor:
        return ((command[:, 1] > 0.05)
                & (command[:, 0].abs() < 0.05)
                & (command[:, 2].abs() < 0.03))

    def _mirror_flat(self, group: str, values: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(values)
        for start, end, perm, sign in self.specs[group]:
            width = len(perm)
            block = values[:, start:end].reshape(values.shape[0], -1, width)
            out[:, start:end] = (block[:, :, perm.to(values.device)] * sign.to(values)).reshape(values.shape[0], -1)
        return out

    def mirror_actions(self, actions: torch.Tensor, flag: torch.Tensor | None = None) -> torch.Tensor:
        flag = self.flag if flag is None else flag
        if not flag.any():
            return actions
        out = actions.clone()
        out[flag] = actions[flag][:, self.action_perm.to(actions.device)] * self.action_sign.to(actions)
        return out

    def mirror_observation(self, obs, flag: torch.Tensor | None = None):
        flag = self.flag if flag is None else flag
        if not flag.any():
            return obs
        out = obs.clone()
        for group in self.specs:
            values = self._mirror_flat(group, out[group])
            values[~flag] = out[group][~flag]
            out[group] = values
        return out

    def observe(self, obs, command: torch.Tensor):
        self.flag = self.command_flag(command)
        return self.mirror_observation(obs, self.flag)

    def act(self, actions: torch.Tensor) -> torch.Tensor:
        return self.mirror_actions(actions, self.flag)


class MirrorPolicy:
    """Mirror observation/action around a policy so left lateral uses the right gait."""

    def __init__(self, policy, env):
        self.policy = policy
        self.symmetry = MirrorSymmetry(env)
        self.command = env.command_manager.get_term(COMMAND)

    def __call__(self, obs):
        symmetry = self.symmetry
        symmetry.flag = symmetry.command_flag(self.command.command)
        mirrored = symmetry.mirror_observation(obs, symmetry.flag)
        actions = self.policy(mirrored)
        return symmetry.mirror_actions(actions, symmetry.flag)
