"""Blind M3 V34. Teacher observations and mirror pairs exist only during PPO updates."""

from pathlib import Path

import torch

from ...runtime.deploy.policy import Actor
from ..pair_training import _mapping
from ..training.proprio import executed
from ..training.reference import reference
from ..training.transfer import TransferLegCfg, TransferWheelCfg
from . import shuffle
from .builder import Recipe, shared_rewards, term
from .lateral import (
    component,
    corridor,
    lateral_line,
    start_continuity,
    stride_cost,
)
from .motion import MotionCfg, tracking

FLAT_CLEARANCE = 0.035
SIDE_TEACHER = Path(__file__).resolve().parents[2] / "models/v34/lateral_teacher.pt"


def swing(env):
    """Score moderate unloaded travel along the requested direction on flat ground."""
    s, r = shuffle.shuffle_state(env), reference(env)
    centers = shuffle.wheel_centers_body(env, env.stair_progress.wheels)
    data = env.scene["robot"].data
    gap = (
        data.body_link_pos_w[:, env.stair_progress.wheels, 2]
        - env.scene.env_origins[:, 2:3]
        - shuffle.WHEEL_RADIUS
    )
    if not hasattr(s, "previous_centers"):
        s.previous_centers = centers.clone()
    v = (centers - s.previous_centers) / env.step_dt
    s.previous_centers.copy_(centers)
    tangent = (centers[:, :, 0] * v[:, :, 1] - centers[:, :, 1] * v[:, :, 0]) / centers[
        :, :, :2
    ].norm(dim=2).clamp_min(0.1)
    advance = torch.where(
        s.turn[:, None],
        tangent * s.cmd[:, 2:3].sign(),
        v[:, :, 1] * s.cmd[:, 1:2].sign(),
    )
    lift = ((gap - 0.006) / 0.024).clamp(0, 1)
    # Reject diagonal swings during translation and radial swings during a pivot.
    speed2 = v[:, :, :2].square().sum(2)
    aligned = advance.square() / (speed2 + 0.0025)
    useful = lift * (advance / 0.32).clamp(0, 1) * aligned * (~s.ground)
    excess = ((gap - 0.055).relu() / 0.03).square().mean(1)
    valid = (
        s.flat
        & (s.turn | s.lateral)
        & (s.ground.sum(1) >= 2)
        & (env.episode_length_buf > 2)
    )
    # Discount repeated contributions by the same leg over about one stride.
    # Reset the memory at each command change and episode boundary.
    if not hasattr(s, "swing_credit"):
        s.swing_credit = torch.zeros_like(useful)
    keep = valid & (r.age > env.step_dt)
    s.swing_credit = torch.where(keep[:, None], s.swing_credit, 0.0)
    balanced = useful / (0.5 + 6.0 * s.swing_credit)
    s.swing_credit.lerp_(useful * valid[:, None], env.step_dt / (0.55 + env.step_dt))
    return (
        valid
        * r.ready
        * (
            balanced.sum(1).clamp_max(2.0) * shuffle._wheel_quiet(env)
            - excess.clamp_max(3)
        )
    )


class DualTeacher:
    use_mirror_loss = True
    mirror_loss_coeff = 1.0

    def __init__(self, symmetry, source, device, env):
        self.base = Actor(source).to(device).requires_grad_(False)
        self.side = Actor(SIDE_TEACHER).to(device).requires_grad_(False)
        if any(
            t.task != "M3-Precision" or t.profile != "raw"
            for t in (self.base, self.side)
        ):
            raise ValueError("Expected two raw M3-Precision teachers")
        maps = _mapping(env)
        self.obs_map = maps["actor"]
        self.action_map = maps["actions"]

    def augment_batch(self, batch, original_batch_size):
        # Only the auxiliary objective sees mirrored data, never PPO likelihoods.
        pass

    def compute_loss(self, actor, batch, original_batch_size):
        x = batch.observations["actor"][:original_batch_size]
        flat = batch.observations["loss_mask"][:original_batch_size, 0].bool()
        vx, vy, w = x[:, 42:45].unbind(1)
        side = flat & (vy.abs() > 0.25) & (vx.abs() < 0.03) & (w.abs() < 0.03)
        turn = flat & (w.abs() > 0.08) & (vx.abs() < 0.03) & (vy.abs() < 0.03)
        with torch.no_grad():
            target = torch.where(side[:, None], self.side(x), self.base(x))
            idx, sign = self.obs_map
            mirrored = x.index_select(1, idx) * sign
        mean = actor.output_mean[:original_batch_size]
        err = (mean.clamp(-1, 1) - target).square().mean(1)
        weight = torch.where(side, 1800.0, torch.where(turn, 450.0, 3200.0))
        idx, sign = self.action_map
        pred = actor.mlp(actor.obs_normalizer(mirrored))
        mirror = (pred - mean.index_select(1, idx) * sign).square().mean(1)
        return (weight * err).mean() + 0.3 * ((side | turn) * mirror).mean()


def adapt(alg):
    # Preserve sensor calibration and R65 high-frequency filtering.
    actor = alg.get_policy()
    actor.requires_grad_(False)
    # Lateral/yaw history and the existing gait clock are zero in straight
    # rolling. Compensate normalization so their zero-input response is preserved.
    layer = actor.mlp[0]
    layer.weight.requires_grad_(True)
    columns = torch.arange(315, device=layer.weight.device)
    mask = (columns >= 30) & (columns < 45) & (columns % 3 != 0)
    mask = mask | (columns >= 305)
    layer.weight.register_hook(lambda grad: grad * mask)
    initial = layer.weight.detach().clone()
    bias = layer.bias.detach().clone()
    norm = actor.obs_normalizer
    offset = (norm._mean / (norm._std + 0.01)).reshape(-1)

    @torch.no_grad()
    def project(*_):
        delta = ((layer.weight - initial) * mask).clamp(-0.0006, 0.0006)
        layer.weight.copy_(initial + delta)
        layer.bias.copy_(bias + delta @ offset)

    alg.optimizer.register_step_post_hook(project)
    # The critic starts from scratch. Do not give it the tiny actor fine-tune LR.
    # A fixed schedule keeps the actor and critic learning rates independent.
    optimizer = alg.optimizer
    actor_params = set(actor.parameters())
    if len(optimizer.param_groups) != 1:
        raise ValueError("Unexpected PPO optimizer layout")
    group = optimizer.param_groups[0]
    original = group["params"]
    critic = [p for p in original if p not in actor_params]
    if not critic or set(critic) != set(alg.critic.parameters()):
        raise ValueError("V34 expects disjoint actor and critic parameters")
    # Warm starts use the actor only. The new optimizer saves both groups.
    group["params"] = [p for p in original if p in actor_params]
    optimizer.add_param_group({"params": critic, "lr": 1e-4})


def rewards():
    return {
        **shared_rewards(flat_clearance=FLAT_CLEARANCE),
        "velocity_error": term(shuffle.velocity_error, -1.0),
        "tracking_quality": term(tracking, 5.0),
        "swing_travel": term(swing, 6.0),
        "leg_direction": term(shuffle.leg_direction, -1.5),
        "limb_balance": term(shuffle.limb_phase_balance, 2.5),
        "straight_posture": term(shuffle.straight_posture, -2.5),
        "turn_drift": term(shuffle.turn_drift, -6.0),
        "pivot_start": term(shuffle.pivot_start, -2.5),
        "wheel_reliance": term(shuffle.wheel_reliance, -18.0),
        "alternating_motion": term(shuffle.jitter, -1.2),
        "flat_tilt": term(shuffle.flat_tilt, -2.0),
        "stride_axis": term(stride_cost, -4.0),
        "start_continuity": term(start_continuity, -6.0),
        "side_line": term(lateral_line, -2.0, flat_clearance=FLAT_CLEARANCE),
        "side_match": term(component, 3.0, key="side_match"),
        "side_level": term(component, -1.4, key="side_level"),
    }


def recipe():
    return Recipe(
        version=34,
        command=MotionCfg,
        leg_action=TransferLegCfg,
        wheel_action=TransferWheelCfg,
        teacher=DualTeacher,
        mask=("flat",),
        last_action=executed,
        rewards=rewards,
        randomize=shuffle._randomization,
        corridor=corridor,
        width=16.0,
        zero_wheels=False,
        std=0.041,
        adapt=adapt,
        lateral_handover=0.55,
    )
