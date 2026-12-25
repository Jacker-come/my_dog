"""Replay-only deterministic flat-ground standing controller for zero velocity commands."""

from __future__ import annotations

import math
import re

import torch
from mjlab.envs import ManagerBasedRlEnv

from ..scene.terms import COMMAND, WHEEL_CONTACT


class FlatStandController:
    """Blend policy actions to the default stance when stopped on flat ground."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        *,
        stand_calf_offset: float,
        command_deadband: float = 0.03,
        max_tilt_deg: float = 6.0,
        max_wheel_height_spread: float = 0.03,
        max_planar_speed: float = 0.09,
        min_stable_time: float = 0.12,
        blend_in_time: float = 0.25,
        blend_out_time: float = 0.15,
        reset_grace_time: float = 0.12,
        debug: bool = False,
    ):
        self.env = env
        self.command = env.command_manager.get_term(COMMAND)
        self.robot = env.scene["robot"]
        legs = env.action_manager.get_term("legs")
        leg_pairs = [
            (match.group(1), match.group(2)) for name in legs.target_names
            if (match := re.match(r"^(.+)([_-])hip\2joint$", name))
        ]
        separator = leg_pairs[0][1]
        leg_names = list(dict.fromkeys(leg for leg, _ in leg_pairs))
        self.wheel_ids, _ = self.robot.find_bodies(
            tuple(f"{leg}{separator}foot" for leg in leg_names), preserve_order=True
        )
        self.command_deadband = command_deadband
        self.upright_limit = math.sin(math.radians(max_tilt_deg))
        self.max_wheel_height_spread = max_wheel_height_spread
        self.max_planar_speed = max_planar_speed
        self.min_stable_time = min_stable_time
        self.blend_in_time = blend_in_time
        self.blend_out_time = blend_out_time
        self.reset_grace_steps = max(1, round(reset_grace_time / env.step_dt))
        self.debug = debug
        self.stand_action = torch.zeros(
            (env.num_envs, env.action_manager.total_action_dim), device=env.device
        )
        scale = legs.cfg.scale
        if isinstance(scale, float):
            scales = [scale] * len(legs.target_names)
        else:
            from mjlab.utils.lab_api.string import resolve_matching_names_values
            indices, _, values = resolve_matching_names_values(scale, legs.target_names)
            scales = [1.0] * len(legs.target_names)
            for index, value in zip(indices, values):
                scales[index] = value
        for index, name in enumerate(legs.target_names):
            if re.search(r"[_-]calf[_-]joint$", name):
                self.stand_action[:, index] = stand_calf_offset / scales[index]
        self.alpha = torch.zeros(env.num_envs, device=env.device)
        self.stable_time = torch.zeros(env.num_envs, device=env.device)
        self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._announced = False

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.alpha[env_ids] = 0.0
        self.stable_time[env_ids] = 0.0
        self.active[env_ids] = False

    def _gate(self) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.robot.data
        zero_command = self.command.request.abs().amax(dim=1) <= self.command_deadband
        found = (self.env.scene[WHEEL_CONTACT].data.found > 0).bool()
        support = found.sum(dim=1) >= 3
        upright = data.projected_gravity_b[:, :2].norm(dim=1) <= self.upright_limit
        z = data.body_link_pos_w[:, self.wheel_ids, 2]
        level = (z.amax(dim=1) - z.amin(dim=1)) <= self.max_wheel_height_spread
        speed = data.root_link_lin_vel_b[:, :2].norm(dim=1)
        settled = speed <= self.max_planar_speed
        at_reset = self.env.episode_length_buf <= self.reset_grace_steps
        ready = zero_command & upright & level & (support | at_reset) & (settled | at_reset)
        # Keep standing through brief wheel-contact glitches on flat ground.
        unsafe = ~zero_command | (~support & ~at_reset) | ~upright | ~level
        return ready, unsafe, at_reset

    def apply(self, action: torch.Tensor) -> torch.Tensor:
        ready, unsafe, at_reset = self._gate()
        dt = self.env.step_dt
        self.stable_time = torch.where(
            ready, self.stable_time + dt, torch.zeros_like(self.stable_time)
        )
        engaged = (self.stable_time >= self.min_stable_time) | (at_reset & ready)
        self.active = torch.where(self.active, ~unsafe, engaged)
        self.alpha = torch.where(
            self.active,
            (self.alpha + dt / self.blend_in_time).clamp_max(1.0),
            (self.alpha - dt / self.blend_out_time).clamp_min(0.0),
        )
        self.alpha = torch.where(at_reset & self.active & ready, 1.0, self.alpha)
        if self.debug:
            state = bool(self.active[0].item())
            if state != self._announced:
                print("[stand] 进入平地站定" if state else "[stand] 退出平地站定", flush=True)
                self._announced = state
        if self.alpha.any():
            alpha = self.alpha[:, None]
            action = action * (1.0 - alpha) + self.stand_action * alpha
        return action

    def wrap(self, policy):
        def controlled(obs):
            return self.apply(policy(obs))

        return controlled
