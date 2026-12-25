"""V18 training only. No controller or actor input changes."""
import torch
from mjlab.managers import RewardTermCfg
from ...env.locomotion.hybrid import wheel_centers_body
from .reference import reference
from ...env.locomotion.driving import requested_command
from .transfer import configure_transfer


class RetainManeuvers:
    """Add regression to frozen reference actions to the existing PPO auxiliary loss."""
    use_mirror_loss = True
    mirror_loss_coeff = 1.

    def __init__(self, symmetry, source, device):
        from ...runtime.deploy.policy import Actor
        self.symmetry = symmetry
        self.teacher = Actor(source).to(device).requires_grad_(False)
        if self.teacher.rolling is not None:
            raise ValueError("Use a training checkpoint as teacher, not a V19/V20 inference package")
        if self.teacher.task != 'M3-Precision' or self.teacher.turn_threshold != .08:
            raise ValueError("Expected an M3-Precision teacher with 0.08 rad/s phase threshold")

    def augment_batch(self, batch, original_batch_size):
        self.symmetry.augment_batch(batch, original_batch_size)

    def compute_loss(self, actor, batch, original_batch_size):
        # PPO has already evaluated this minibatch. Use the differentiable mean
        # before symmetry augments the observations. Only the student is exported.
        x = batch.observations['actor'][:original_batch_size]
        mean = actor.output_mean[:original_batch_size]
        cmd = x[:,42:45]
        maneuver = (cmd[:,0].abs()<.03) & (cmd[:,1:].abs().amax(1)>.03)
        with torch.no_grad():
            target = self.teacher(x)
        mse = (mean.clamp(-1,1)-target).square().mean(1)
        anchor = (mse*maneuver).sum()/maneuver.sum().clamp_min(1)
        mirror = self.symmetry.compute_loss(actor,batch,original_batch_size)
        return self.symmetry.mirror_loss_coeff*mirror + 12.*anchor


def rolling_level(env):
    r = reference(env)
    d = env.scene['robot'].data
    # Smooth slope beyond 10 degrees, where the old squared penalty saturated.
    g = d.projected_gravity_b[:,:2]
    err = (g.abs()-.015).clamp_min(0)/.055
    rate = d.root_link_ang_vel_b[:,:2]/.55
    return r.flat * (r.direction.abs()<=1) * (
        (torch.sqrt(1+err.square())-1).sum(1) + .1*rate.square().mean(1).clamp_max(4))


def level_support(env):
    # On level ground, matched left/right leg extension reduces sustained roll.
    # Never enforce equal heights on steps, in a turn or during a lateral swing.
    r = reference(env)
    z = wheel_centers_body(env,env.stair_progress.wheels)[:,:,2]
    diff = z[:,::2]-z[:,1::2]
    active = r.flat & (r.direction.abs()<=1)
    return active * ((diff.abs()-.008).clamp_min(0)/.035).square().mean(1).clamp_max(4)


def trailing_front(env):
    # Charge only for the lagging wheel staying low, not for the leader lifting.
    s = env.stair_progress
    delay = s.split_time[:,0].amax(1)
    moving = requested_command(env)[:,0]>.10
    late = ((delay-.20)/.22).clamp(0,1)
    return s.climbing * moving * (late.square()+1.5*((s.highest[:,0]-s.highest[:,1]).abs()>=2))


def maneuver_accuracy(env):
    r = reference(env)
    cmd = requested_command(env)
    # Drift and commanded motion must both be correct to collect this reward.
    turn = (r.direction.abs()==3) & (cmd[:,2].abs()>.08)
    side = (r.direction.abs()==2) & (cmd[:,1].abs()>.05)
    spin = ((r.filtered[:,2]-cmd[:,2])/.12).square() + (r.radius/.085).square()
    slide = ((r.filtered[:,1]-cmd[:,1])/.11).square() + (r.yaw/.095).square()
    return r.flat*r.ready*(turn*torch.exp(-spin)+side*torch.exp(-slide))


def front_stride(env):
    s = env.stair_progress
    x = wheel_centers_body(env,s.wheels)[:,:2,0]
    previous = getattr(s,'last_front_x',x)
    s.last_front_x = x.clone()
    speed = (x-previous)/env.step_dt
    # Allow forward swing before landing. Limit the extra throw after loading.
    limit = torch.where(s.support[:,:2], .32, .95)
    surge = ((speed-limit).clamp_min(0)/.65).square().clamp_max(4)
    reach = ((x-.295).clamp_min(0)/.05).square().clamp_max(4)
    spread = ((x[:,0]-x[:,1]).abs()-.105).clamp_min(0)/.09
    active = (s.climbing | s.front_ready) & (env.episode_length_buf>1)
    return active*((surge+reach).amax(1) + .5*spread.square().clamp_max(3))


def configure_balance(cfg):
    configure_transfer(cfg)
    # Keep general pair delay and trailing-wheel credit. Remove the duplicate
    # first-riser deadline and reduce continuous symmetry pressure mid-swing.
    del cfg.rewards['first_front_wait']
    cfg.rewards['front_pair_wait'] = RewardTermCfg(func=trailing_front,weight=-1.85)
    cfg.rewards['level_support'] = RewardTermCfg(func=level_support,weight=-.95)
    cfg.rewards['climb_symmetry'].weight = 2.5
    cfg.rewards['straight_balance'] = RewardTermCfg(func=rolling_level,weight=-1.65)
    cfg.rewards['front_stride'] = RewardTermCfg(func=front_stride,weight=-1.3)
    cfg.rewards['maneuver_accuracy'] = RewardTermCfg(func=maneuver_accuracy,weight=2.)
