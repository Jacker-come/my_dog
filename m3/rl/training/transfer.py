"""V17 M3-Precision fine-tuning. Only the reward path reads terrain and root pose."""
from .factory import typed
import torch
from mjlab.managers import RewardTermCfg
from common.scene.terrain import FIRST_EDGE, TREAD, _course_coordinates
from ...runtime.deploy.motion import RISE_SECONDS
from ...env.locomotion.driving import COMMAND
from .reference import reference
from .actions import Legs, Wheels, LegCfg, WheelCfg


class Handover:
    """Apply the first RL handover before the existing EMA and servo limits."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sim_env = env
        self.elapsed = self.sent.new_full((env.num_envs,), -1.)
        self.side_duration = getattr(env.cfg,"lateral_handover",RISE_SECONDS)
        self.duration = torch.full_like(self.elapsed,RISE_SECONDS)
        self.policy_action = torch.zeros_like(self._raw_actions)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.elapsed[env_ids] = -1.
        self.policy_action[env_ids] = 0.

    def process_actions(self, actions):
        # Keep the unclipped motor command for training-only regularization.
        # Executed targets match deployment: clamp the motor command to [-1, 1]
        # before applying the one-time handover gain.
        self.policy_action = actions
        env = self.sim_env
        cmd = env.command_manager.get_term(COMMAND).request
        active = cmd.abs().amax(1) > .03
        if self.side_duration != RISE_SECONDS:
            side = (cmd[:,0].abs() <= .001) & (cmd[:,2].abs() <= .001)
            self.duration = torch.where((self.elapsed < 0) & active,
                                        torch.where(side,self.side_duration,RISE_SECONDS),self.duration)
        self.elapsed = torch.where(self.elapsed < 0, torch.where(active, 0., -1.),
                                   self.elapsed + env.step_dt).clamp_max(RISE_SECONDS)
        t = (self.elapsed / self.duration).clamp(0,1)
        gain = t**3 * (10. + t * (-15. + 6.*t))
        super().process_actions(actions.clamp(-1., 1.) * gain[:,None])


class TransferLegs(Handover, Legs):
    pass


class TransferWheels(Handover, Wheels):
    pass


class TransferLegCfg(LegCfg):
    def build(self, env):
        return TransferLegs(self, env)


class TransferWheelCfg(WheelCfg):
    def build(self, env):
        return TransferWheels(self, env)


def straight_balance(env):
    r = reference(env)
    data = env.scene["robot"].data
    # Independent roll/pitch costs. Do not demand a level body on steps or slopes.
    tilt = ((data.projected_gravity_b[:,:2].abs()-.025).clamp_min(0)/.075).square()
    rate = (data.root_link_ang_vel_b[:,:2]/.55).square().mean(1)
    return r.flat * (r.direction.abs()<=1) * (tilt.sum(1)+.2*rate).clamp_max(5)


def stance_transfer(env):
    r = reference(env)
    # Zero residual means the loaded PD target used at stand and park.
    # Common extension and front/rear disagreement both matter during straight drives.
    legs = env.action_manager.get_term("legs")
    if not hasattr(r, "pairs"):
        names = list(legs.target_names)
        r.pairs = torch.tensor([[names.index(f"{leg}_{j}_joint") for j in ("thigh","calf")]
                                for leg in ("FL","FR","RL","RR")], device=env.device)
    delta = legs.sent[:,r.pairs]
    common = delta.mean(1)
    split = delta[:,:2].mean(1)-delta[:,2:].mean(1)
    loss = (common/.11).square().mean(1) + .45*(split/.14).square().mean(1)
    return r.flat * (r.direction.abs()<=1) * loss.clamp_max(4)


def turn_translation(env):
    r = reference(env)
    # Include displacement during the command ramp; avoid a flat cost beyond 20 cm.
    error = (r.radius-.018).clamp_min(0)/.075
    return r.flat * (r.direction.abs()==3) * (torch.sqrt(1+error.square())-1).clamp_max(5)


def stair_support(env):
    s = env.stair_progress
    d = env.scene["robot"].data
    roll = ((d.projected_gravity_b[:,1].abs()-.05).clamp_min(0)/.12).square()
    wobble = (d.root_link_ang_vel_b[:,:2]/1.1).square().mean(1)
    # Permit pitch while climbing. Reward rear clearance only after reaching the crest.
    x = _course_coordinates(env,d.body_link_pos_w[:,s.wheels])[0]
    margin = x[:,2:].amin(1) - (FIRST_EDGE+(s.count-1)*TREAD)
    risk = ((.08-margin)/.08).clamp(0,1)
    missing = (3-s.support.sum(1)).clamp_min(0)
    hold = s.summit & ~s.descending
    active = (s.climbing | s.front_ready | hold) & ~s.single
    return active * (roll + .3*wobble + hold*(risk+.5*missing)).clamp_max(4)


def finish(env):
    from .crest import end_course, narrow
    end_course(env)
    s = env.stair_progress
    # Moving runs used to end after three samples, concealing immediate rollback.
    # Require continuous loaded support. Retain the longer stopped check.
    s.success &= ~narrow(env) | (s.stable*env.step_dt >= .40)
    return s.success


def configure_handover(cfg):
    cfg.actions["legs"] = typed(TransferLegCfg, cfg.actions["legs"])
    cfg.actions["wheels"] = typed(TransferWheelCfg, cfg.actions["wheels"])


def configure_transfer(cfg):
    configure_handover(cfg)
    cfg.terminations["stair_course_finished"].func = finish
    for fn, weight in [(straight_balance,-.9), (stance_transfer,-.65),
                       (turn_translation,-.95), (stair_support,-.7)]:
        cfg.rewards[fn.__name__] = RewardTermCfg(func=fn,weight=weight)
