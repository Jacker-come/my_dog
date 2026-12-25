"""Legacy M3-Blind reflection path (`m3.rl.pair_training:reflect`). Keep for old M3-Blind runs."""
import torch
from common.train.runner import RobotRunner
from common.replay.symmetry import MirrorSymmetry
from ..spec.robot import LEG_JOINTS, WHEEL_JOINTS


class M3BlindRunner(RobotRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        # Use reflected examples for an auxiliary loss, not as on-policy samples
        # from the asymmetric V10 checkpoint.
        train_cfg["algorithm"]["symmetry_cfg"] = dict(
            data_augmentation_func="m3.rl.pair_training:reflect",
            use_mirror_loss=True, mirror_loss_coeff=0.10,
        )
        super().__init__(env, train_cfg, log_dir, device)


def _mapping(env):
    base = env.unwrapped
    if hasattr(base, "_pair_reflection"):
        return base._pair_reflection
    m = MirrorSymmetry(base)
    if set(m.action_names[:12]) != set(LEG_JOINTS) or set(m.action_names[12:]) != set(WHEEL_JOINTS):
        raise ValueError(f"Check M3 action order: {m.action_names}")
    # The generic helper numbers wheels within their own four-element block.
    m.action_perm[12:] += 12
    device = base.device
    maps = {}
    for group, terms in m.specs.items():
        names = base.observation_manager._group_obs_term_names[group]
        indices, signs = [], []
        configs = base.observation_manager._group_obs_term_cfgs[group]
        for name, cfg, (lo, hi, _, _) in zip(names, configs, terms, strict=True):
            perm, sign = m._term_mapping(name, cfg)
            width = len(perm)
            offsets = torch.arange(lo, hi, width)[:, None]
            indices.append((offsets + perm).flatten())
            signs.append(sign.repeat(len(offsets)))
        maps[group] = (torch.cat(indices).to(device), torch.cat(signs).to(device))
    maps["actions"] = (m.action_perm.to(device), m.action_sign.to(device))
    for key, (idx, sign) in maps.items():
        if not torch.equal(idx[idx], torch.arange(len(idx), device=device)) or not (sign * sign[idx] == 1).all():
            raise ValueError(f"Invalid M3 reflection for {key}")
    base._pair_reflection = maps
    return maps


def reflect(env, obs=None, actions=None):
    maps = _mapping(env)
    if obs is not None:
        mirrored = obs.clone()
        for group in obs.keys():
            if group not in maps:
                continue
            idx, sign = maps[group]
            mirrored[group] = obs[group].index_select(-1, idx) * sign
        obs = torch.cat((obs, mirrored), dim=0)
    if actions is not None:
        idx, sign = maps["actions"]
        actions = torch.cat((actions, actions.index_select(-1, idx) * sign), dim=0)
    return obs, actions
