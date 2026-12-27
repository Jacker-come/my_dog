"""Blind M3 V35. Teacher observations and mirror pairs exist only during PPO updates."""

import os
from copy import deepcopy
from pathlib import Path

import torch

from common.scene.terrain import _has_stairs, _mask

from ...env.locomotion.hybrid import contact_observation
from ...runtime.deploy.policy import Actor
from ...spec.constants import WHEEL_BODIES, WHEEL_RADIUS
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

FLAT_CLEARANCE = 0.040
SIDE_TEACHER = Path(__file__).resolve().parents[2] / "models/v34/lateral_teacher.pt"


# Fixed per-run choices, never selected from terrain or deployment observations.
PROFILE = os.environ.get("M3_GAIT_PROFILE", "balanced")
# step reward, line cost, pivot cost, tilt cost, auxiliary loss
SETTINGS = {
    "cadence": (12.0, 3.8, 10.0, 4.5, 0.07),
    "stride": (11.0, 3.4, 9.0, 4.2, 0.12),
    "balanced": (8.0, 2.0, 6.0, 3.0, 0.0),
    "lift": (13.0, 2.2, 7.0, 3.5, 0.040),
    "line": (10.0, 3.2, 8.0, 4.0, 0.018),
    "stability": (9.0, 2.5, 9.0, 5.0, 0.012),
}
STEP, LINE, PIVOT, TILT, AUX = SETTINGS[PROFILE]


def swing_loss(mean, x, active):
    # Training-only kinematics. Score knee flexion during the existing swing
    # while limiting sagittal excursion. No target is added at inference.
    past = x[:, 185:265].reshape(-1, 5, 16)

    def geometry(a):
        thigh = 0.8 + 0.5 * a[..., 1:12:3]
        shank = thigh - 1.5 + 0.5 * a[..., 2:12:3]
        l = a.new_tensor([0.225, 0.221, 0.235, 0.226])
        return (
            -0.212 * thigh.sin() - l * shank.sin(),
            0.212 * thigh.cos() + l * shank.cos(),
        )

    old_x, old_z = geometry(past)
    fore, down = geometry(mean.clamp(-1, 1))
    lift = (old_z[:, 0] - old_z[:, -1]).detach()
    swing = ((lift - 0.001) / 0.010).clamp(0, 1)
    shortfall = ((down - old_z[:, 0] + 0.025).relu() / 0.025).square().clamp_max(4.0)
    side = (x[:, 43].abs() > 0.08) & (x[:, 44].abs() < 0.03)
    skew = ((fore - old_x[:, 0]).abs() - 0.012).relu() / 0.025
    penalty = swing * (shortfall + side[:, None] * skew.square().clamp_max(4.0))
    return (active * penalty.mean(1)).sum() / active.sum().clamp_min(1)


class MotionTeachers:
    use_mirror_loss = True
    mirror_loss_coeff = 1.0

    def __init__(self, symmetry, source, device, env):
        self.base = Actor(source).to(device).requires_grad_(False)
        self.side = Actor(SIDE_TEACHER).to(device).requires_grad_(False)
        self.turn = (
            Actor(SIDE_TEACHER.parents[1] / "v35/turn_teacher.pt")
            .to(device)
            .requires_grad_(False)
        )
        self.env = env
        self.gait_anchor = None
        if any(
            t.task != "M3-Precision" or t.profile != "raw"
            for t in (self.base, self.side, self.turn)
        ):
            raise ValueError("Expected three raw M3-Precision teachers")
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
        side = flat & (vy.abs() > 0.08) & (vx.abs() < 0.03) & (w.abs() < 0.03)
        turn = flat & (w.abs() > 0.08) & (vx.abs() < 0.03) & (vy.abs() < 0.03)
        with torch.no_grad():
            base = self.base(x)
            target = (
                base
                if self.gait_anchor is not None
                else torch.where(
                    side[:, None],
                    self.side(x),
                    torch.where(turn[:, None], self.turn(x), base),
                )
            )
            idx, sign = self.obs_map
            mirrored = x.index_select(1, idx) * sign
        mean = actor.output_mean[:original_batch_size]
        err = (mean.clamp(-1, 1) - target).square().mean(1)
        decay = max(0.28, 1 - self.env.common_step_counter / (24 * 260))
        weight = torch.where(side | turn, 1000.0 * decay, 3200.0)
        if PROFILE in ("stride", "cadence"):
            # The same blind command also appears on non-flat tiles. Anchoring those
            # samples to the old shuffling policy would erase the learned swing.
            stepping = (vx.abs() < 0.03) & ((vy.abs() > 0.05) | (w.abs() > 0.08))
            with torch.no_grad():
                gait = self.gait_anchor(actor.obs_normalizer(x)).clamp(-1, 1)
            target = torch.where(stepping[:, None], gait, target)
            # Wheel drive, non-stepping modes and terrain transfer retain the anchor.
            delta = mean.clamp(-1, 1) - target
            legs = delta[:, :12].square().mean(1)
            wheels = delta[:, 12:].square().mean(1)
            if PROFILE == "cadence":
                # Blend gait retention with the reference policy's action penalty.
                old_error = err
                imitation = torch.where(
                    stepping, 120 * legs + 120 * old_error + 500 * wheels, 3200 * err
                )
            else:
                imitation = torch.where(stepping, 350 * legs + 500 * wheels, 3200 * err)
        else:
            imitation = weight * err
        idx, sign = self.action_map
        pred = actor.mlp(actor.obs_normalizer(mirrored))
        mirror = (pred - mean.index_select(1, idx) * sign).square().mean(1)
        loss = imitation.mean() + 0.3 * ((side | turn) * mirror).mean()
        if AUX:
            loss = loss + AUX * swing_loss(mean, x, side | turn)
        return loss


def critic_features(env):
    # Training value estimates only. No privileged tensor enters the actor.
    robot = env.scene["robot"]
    if not hasattr(env, "value_wheels"):
        env.value_wheels = robot.find_bodies(WHEEL_BODIES, preserve_order=True)[0]
    d = robot.data
    h = (
        d.body_link_pos_w[:, env.value_wheels, 2]
        - env.scene.env_origins[:, 2:3]
        - WHEEL_RADIUS
    )
    terrain = torch.stack(
        (_mask(env, "flat"), _has_stairs(env), _mask(env, "ramp", "race_grade")), 1
    )
    return torch.cat(
        (d.root_link_lin_vel_b, contact_observation(env), h, terrain.float()), 1
    )


class StepTracker:
    """Reward completed, well-supported swings in the body frame."""

    def __init__(self, xy):
        self.origin = xy.clone()
        self.previous = xy.clone()
        self.time = torch.zeros_like(xy[:, :, 0])
        self.peak = self.time.clone()
        self.recent = self.time.clone()
        self.loaded = self.time.bool()
        self.interval = torch.full_like(self.time, 1.0)

    def update(self, xy, gap, ground, cmd, active, turn, dt):
        keep = active[:, None] & (ground.sum(1) >= 2)[:, None]
        start = keep & self.loaded & ~ground
        self.origin = torch.where(start[:, :, None], self.previous, self.origin)
        self.previous.copy_(xy)
        self.loaded.copy_(ground & keep)
        airborne = keep & ~ground & (start | (self.time > 0))
        landed = keep & ground & (self.time >= 0.06) & (self.time <= 0.34)
        tangent = torch.stack((-self.origin[:, :, 1], self.origin[:, :, 0]), 2)
        direction = tangent * cmd[:, None, 2:3]
        direction[:, :, 1] += cmd[:, 1:2]
        direction = torch.nn.functional.normalize(direction, dim=2)
        delta = xy - self.origin
        reach = (delta * direction).sum(2)
        off = (
            delta[:, :, 0] * direction[:, :, 1] - delta[:, :, 1] * direction[:, :, 0]
        ).abs()
        goal = torch.where(turn[:, None], 0.030, 0.040)
        travel = (reach / goal).clamp(0, 1) * torch.exp(
            -((reach - 2 * goal).relu() / 0.04).square()
        )
        alignment = torch.exp(-((off - 0.005).relu() / 0.018).square())
        self.peak = torch.where(airborne, torch.maximum(self.peak, gap), self.peak)
        height = torch.where(turn[:, None], 0.020, 0.025)
        lift = (self.peak / height).clamp(0, 1) * torch.exp(
            -((self.peak - height - 0.015).relu() / 0.02).square()
        )
        quality = travel * alignment * lift
        completed = landed * quality
        good = (
            landed
            & (reach >= goal)
            & (reach <= 2 * goal)
            & (off <= 0.005 + 0.35 * reach)
            & (self.peak >= height)
            & (self.peak <= height + 0.015)
        )
        novelty = (1 - self.recent).clamp(0, 1)
        self.good = good
        bonus = (
            (good * (0.5 + novelty) + novelty * completed).sum(1)
            if PROFILE in ("stride", "cadence")
            else 0.0
        )
        # Clock the interval between two takeoffs of the same leg. Do not
        # reward higher step count when forward travel is inadequate.
        self.interval = torch.where(active[:, None], self.interval + dt, 1.0)
        desired = torch.where(turn[:, None], 0.48, 0.38)
        self.rushing = (
            start * ((desired - self.interval).relu() / 0.18).square().clamp_max(3.0)
        ).sum(1)
        self.interval.masked_fill_(start, 0.0)
        self.recent = torch.where(
            keep, torch.maximum(self.recent - dt / 0.84, completed).relu(), 0.0
        )
        self.time = torch.where(airborne, self.time + dt, 0.0)
        self.peak = torch.where(airborne, self.peak, 0.0)
        # Landing credit plus continuous guidance until first success.
        return (
            bonus
            + 2 * completed.sum(1)
            + 0.35 * (airborne * quality).sum(1)
            + 0.6 * self.recent.mean(1)
            + 0.4 * self.recent.amin(1)
        ), completed


def completed_steps(env):
    s, r = shuffle.shuffle_state(env), reference(env)
    wheels = env.stair_progress.wheels
    xy = shuffle.wheel_centers_body(env, wheels)[:, :, :2]
    gap = (
        env.scene["robot"].data.body_link_pos_w[:, wheels, 2]
        - env.scene.env_origins[:, 2:3]
        - WHEEL_RADIUS
    )
    if not hasattr(s, "steps"):
        s.steps = StepTracker(xy)
    active = s.flat & (s.lateral | s.turn) & (r.age > 0) & (env.episode_length_buf > 2)
    score, landed = s.steps.update(
        xy, gap, s.ground, s.cmd, active, s.turn, env.step_dt
    )
    env.extras["log"]["Steps/quality_per_second"] = (
        landed.sum() / active.sum().clamp_min(1) / env.step_dt
    )
    for key, mask in (("lateral", active & s.lateral), ("turn", active & s.turn)):
        env.extras["log"]["Steps/" + key + "_complete_per_sec"] = (
            (s.steps.good * mask[:, None]).sum() / mask.sum().clamp_min(1) / env.step_dt
        )
    out = score * shuffle._wheel_quiet(env)
    if PROFILE == "cadence":
        # Use a rolling velocity rather than instantaneous swing-induced ripple.
        diff = r.filtered - s.cmd
        tracking = 1 / (
            1 + (diff / diff.new_tensor([0.055, 0.06, 0.07])).square().sum(1)
        )
        out = out * (0.15 + 0.85 * tracking) - 0.45 * s.steps.rushing
        env.extras["log"]["Steps/rushed"] = (
            active * s.steps.rushing
        ).sum() / active.sum().clamp_min(1)
    return out * active * r.ready


def adapt(alg):
    print(f"[V35] gait profile {PROFILE}, settings {SETTINGS[PROFILE]}")
    actor = alg.get_policy()
    actor.requires_grad_(False)
    first, hidden, head = [actor.mlp[i].weight for i in (0, 4, 6)]
    cols = torch.arange(315, device=first.device)
    mask = ((cols >= 30) & (cols < 45) & (cols % 3 != 0)) | (cols >= 305)
    legs = (torch.arange(16, device=first.device) < 12)[:, None]
    for w in (first, hidden, head):
        w.requires_grad_(True)
    first.register_hook(lambda grad: grad * mask)
    head.register_hook(lambda grad: grad * legs)
    optimizer = alg.optimizer
    group = optimizer.param_groups[0]
    adapt_stride = PROFILE in ("stride", "cadence")
    if adapt_stride:
        alg.symmetry.gait_anchor = deepcopy(actor.mlp).requires_grad_(False).eval()
    lr = group["lr"]
    group["params"] = [first]
    if adapt_stride:
        # Protect command calibration, allow larger leg-specific parameter updates.
        group["lr"] = lr * 0.08
    optimizer.add_param_group({"params": [hidden], "lr": lr * 0.15})
    optimizer.add_param_group({"params": [head], "lr": lr * 0.4})
    optimizer.add_param_group({"params": list(alg.critic.parameters()), "lr": 1e-4})

    # Use Adam's saved step so progressive unfreezing also works after resume.
    def schedule(opt, *_):
        step = opt.state[first].get("step", 0)
        if isinstance(step, torch.Tensor):
            step = step.item()
        opt.param_groups[1]["lr"] = (
            lr * 0.25 if adapt_stride else (lr * 0.15 if step >= 400 else 0.0)
        )
        opt.param_groups[2]["lr"] = (
            lr if adapt_stride else (lr * 0.4 if step >= 200 else 0.0)
        )

    optimizer.register_step_pre_hook(schedule)


def rewards():
    return {
        **shared_rewards(flat_clearance=FLAT_CLEARANCE),
        "velocity_error": term(shuffle.velocity_error, -1.0),
        "tracking_quality": term(tracking, 5.0),
        "swing_travel": term(completed_steps, STEP),
        "leg_direction": term(shuffle.leg_direction, -1.5),
        "limb_balance": term(shuffle.limb_phase_balance, 2.5),
        "straight_posture": term(shuffle.straight_posture, -2.5),
        "turn_drift": term(shuffle.turn_drift, -PIVOT),
        "pivot_start": term(shuffle.pivot_start, -2.5),
        "wheel_reliance": term(shuffle.wheel_reliance, -18.0),
        "alternating_motion": term(shuffle.jitter, -1.2),
        "flat_tilt": term(shuffle.flat_tilt, -TILT),
        "stride_axis": term(stride_cost, -4.0),
        "start_continuity": term(start_continuity, -6.0),
        "side_line": term(lateral_line, -LINE, flat_clearance=FLAT_CLEARANCE),
        "side_match": term(component, 3.0, key="side_match"),
        "side_level": term(component, -2.0, key="side_level"),
    }


def recipe():
    return Recipe(
        version=35,
        command=MotionCfg,
        leg_action=TransferLegCfg,
        wheel_action=TransferWheelCfg,
        teacher=MotionTeachers,
        critic_features=critic_features,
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
