"""V21 reward-only fine tuning. No teacher, action editing or new observations."""
import torch
from mjlab.managers import RewardTermCfg
from .balance import configure_balance
from ...env.locomotion.driving import requested_command
from ...env.locomotion.hybrid import wheel_centers_body
from .precision import reference


def landed_stride(env):
    """Score each leading wheel for 0.4 s after a new loaded tread contact."""
    s = env.stair_progress
    body = wheel_centers_body(env, s.wheels)[:, :2, 0]
    world = env.scene["robot"].data.body_link_pos_w[:, s.wheels[:2], 0]
    arrival = s.front_arrival.amax(2)
    new = (arrival == env.common_step_counter) | (env.episode_length_buf[:, None] <= 1)
    if not hasattr(s, "stride_origin"):
        s.stride_origin = body.clone()
        s.stride_peak = world.clone()
    s.stride_origin = torch.where(new, body, s.stride_origin)
    s.stride_peak = torch.where(new, world, torch.maximum(world, s.stride_peak))
    age = (env.common_step_counter-arrival)*env.step_dt
    active = (arrival >= 0) & (age < .4) & s.ascend[:, None] & ~s.descending[:, None]
    active &= (requested_command(env)[:, :1] > .08)
    # Body moving over a planted wheel is normal. Score actual retreat along
    # the training course separately from excessive body-relative outreach.
    throw = (body-s.stride_origin-.015).clamp_min(0)/.045
    reach = (body-.255).clamp_min(0)/.055
    back = (s.stride_peak-world-.012).clamp_min(0)/.055
    loss = throw.square()+.5*reach.square()+back.square()
    return (active*loss.clamp_max(4)).amax(1)


def pivot_start(env):
    r = reference(env)
    # Include the first 200 ms omitted by the steady-state tracking scores.
    active = r.flat & (r.direction.abs() == 3) & (r.age < 1.5)
    back = (-r.forward-.006).clamp_min(0)/.035
    drift = (r.radius-.015).clamp_min(0)/.055
    return active*(back.square()+drift.square()).clamp_max(4)


def configure_policy_training(cfg):
    configure_balance(cfg)
    for fn, weight in ((landed_stride, -1.4), (pivot_start, -.85)):
        cfg.rewards[fn.__name__] = RewardTermCfg(func=fn, weight=weight)
    # Replace the overlapping instantaneous pivot penalty. Keep sustained
    # position error and use the existing stop score for both speed and drift.
    del cfg.rewards["pivot_drift"]
    cfg.rewards["turn_translation"].weight = -1.25
    cfg.rewards["stop_hold"].weight = 4.8
    cfg.rewards["idle_motion"].weight = -.95
