"""Shared policy-only encoder filtering and deferred sensor sampling for M3 training."""
from .factory import typed

import torch

from mjlab.utils.noise import UniformNoiseCfg

from ...runtime.deploy.sensor_filter import LEG_HZ, WHEEL_HZ, gain
from .transfer import TransferLegCfg, TransferLegs


class EncoderLegs(TransferLegs):
    """Sample before each physics step. At observation time include the final sample once."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.dq = env.scene['robot'].data.joint_vel.clone()
        self.alpha = torch.full_like(self.dq, gain(WHEEL_HZ, env.physics_dt))
        self.alpha[:, self.target_ids] = gain(LEG_HZ, env.physics_dt)
        self.fresh = torch.ones_like(self.dq[:, :1], dtype=torch.bool)
        # Sensor transport jitter: independent of motor command delay.
        self.lag = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        if env.cfg.observations['actor'].enable_corruption:
            self.lag.random_(0, 5)
        self.samples = self.dq.unsqueeze(0).repeat(5, 1, 1)
        self.ids = torch.arange(env.num_envs, device=env.device)
        self.cursor = 0

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.fresh[env_ids] = True
        ids = slice(None) if env_ids is None else env_ids
        self.samples[:, ids] = self.sim_env.scene['robot'].data.joint_vel[ids]

    def apply_actions(self):
        raw = self.sim_env.scene['robot'].data.joint_vel
        # A reset must never read the previous episode's delayed observations.
        self.samples[self.cursor].copy_(raw)
        delayed = self.samples[(self.cursor - self.lag) % 5, self.ids]
        self.dq.copy_(torch.where(self.fresh, raw, self.dq.lerp(delayed, self.alpha)))
        self.fresh.fill_(False)
        self.cursor = (self.cursor + 1) % 5
        super().apply_actions()


class EncoderCfg(TransferLegCfg):
    def build(self, env):
        return EncoderLegs(self, env)


def policy_velocity(env, asset_cfg):
    term = env.action_manager.get_term('legs')
    raw = env.scene['robot'].data.joint_vel
    sample = torch.where((term.lag == 0)[:, None], raw,
                         term.samples[(term.cursor - term.lag) % 5, term.ids])
    return torch.where(term.fresh, raw, term.dq.lerp(sample, term.alpha))[:, asset_cfg.joint_ids]


def configure_velocity(cfg, training=False):
    cfg.actions['legs'] = typed(EncoderCfg, cfg.actions['legs'])
    for group in cfg.observations.values():
        for key, sigma in [('leg_vel', .22), ('wheel_vel', .35)]:
            group.terms[key].func = policy_velocity
            if training:
                group.terms[key].noise = UniformNoiseCfg(n_min=-sigma, n_max=sigma)
