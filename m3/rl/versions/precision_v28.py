"""V28 training only. Shared sim2real/stride layer used by V30; treat V28-specific scoring as legacy."""
import torch
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.tasks.velocity import mdp as velocity
from mjlab.utils.lab_api.math import quat_apply_inverse
from ...runtime.deploy.sensor_filter import LEG_HZ, WHEEL_HZ, gain
from ...spec.robot import LEG_JOINTS, WHEEL_GEOMS, WHEEL_RADIUS
from ...env.locomotion.hybrid import WHEEL_CONTACT, wheel_centers_body
from ..training.precision import reference
from .precision_v25 import configure_v25
from ..training.proprio import linear_steps
from ..training.transfer import TransferLegs, TransferLegCfg


class EncoderLegs(TransferLegs):
    """Sample before each physics step. At observation time include the final sample once."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.dq = env.scene['robot'].data.joint_vel.clone()
        self.alpha = torch.full_like(self.dq, gain(WHEEL_HZ,env.physics_dt))
        self.alpha[:, self.target_ids] = gain(LEG_HZ,env.physics_dt)
        self.fresh = torch.ones_like(self.dq[:,:1],dtype=torch.bool)
        # Sensor transport jitter: independent of motor command delay.
        self.lag = torch.zeros(env.num_envs,dtype=torch.long,device=env.device)
        if env.cfg.observations['actor'].enable_corruption:
            self.lag.random_(0,5)
        self.samples = self.dq.unsqueeze(0).repeat(5,1,1)
        self.ids = torch.arange(env.num_envs,device=env.device)
        self.cursor = 0

    def reset(self,env_ids=None):
        super().reset(env_ids)
        self.fresh[env_ids] = True
        ids = slice(None) if env_ids is None else env_ids
        self.samples[:,ids] = self.sim_env.scene['robot'].data.joint_vel[ids]

    def apply_actions(self):
        raw = self.sim_env.scene['robot'].data.joint_vel
        # A reset must never read the previous episode's delayed observations.
        self.samples[self.cursor].copy_(raw)
        delayed = self.samples[(self.cursor-self.lag)%5,self.ids]
        self.dq.copy_(torch.where(self.fresh, raw, self.dq.lerp(delayed,self.alpha)))
        self.fresh.fill_(False)
        self.cursor = (self.cursor+1)%5
        super().apply_actions()


class EncoderCfg(TransferLegCfg):
    def build(self,env):
        return EncoderLegs(self,env)


def policy_velocity(env,asset_cfg):
    term = env.action_manager.get_term('legs')
    raw = env.scene['robot'].data.joint_vel
    sample = torch.where((term.lag==0)[:,None],raw,
                         term.samples[(term.cursor-term.lag)%5,term.ids])
    return torch.where(term.fresh,raw,term.dq.lerp(sample,term.alpha))[:,asset_cfg.joint_ids]


class Stride:
    """Credit one loaded touchdown per verified swing. Count wheels independently."""
    def __init__(self,xy):
        self.start = xy.clone()
        self.prev_xy = xy.clone()
        self.missed = torch.zeros_like(xy[...,0])
        self.air = torch.zeros_like(xy[...,0])
        self.peak = torch.zeros_like(self.air)
        self.credit = torch.zeros_like(self.air)
        self.support = torch.zeros_like(self.air,dtype=torch.bool)
        self.mode = self.air[:,0].clone()

    def advance(self,xy,gap,contact,loaded,mode,reset,dt):
        active = (mode!=0) & ~reset
        clear = ~active | (mode!=self.mode)
        self.mode.copy_(mode)
        for v in (self.air,self.peak,self.credit):
            v.masked_fill_(clear[:,None],0)
        stable = (loaded.sum(1)>=2) & active
        lift = self.support & ~contact & ~clear[:,None]
        self.support.copy_(loaded)
        airborne = ~contact & stable[:,None] & (lift | (self.air>0))
        # Reference last loaded position; don't credit wheel spin or body tilt.
        self.start = torch.where(lift[...,None],self.prev_xy,self.start)
        self.prev_xy = xy.clone()
        delta = xy-self.start
        tangent = torch.stack((-self.start[...,1],self.start[...,0]),-1)
        tangent = torch.nn.functional.normalize(tangent,dim=2)
        yaw = mode.abs()==3
        progress = torch.where(yaw[:,None],(delta*tangent).sum(2),delta[...,1])*mode.sign()[:,None]
        reach = torch.where(yaw,.020,.030)[:,None]
        landed = loaded & stable[:,None] & (self.air>=.059) & (self.air<=.341)
        landed &= (self.peak>=.030) & (progress>=reach) & (progress>=.65*delta.norm(dim=2))
        self.credit.sub_(dt).clamp_min_(0)
        self.credit.masked_fill_(landed,.85)
        self.air = torch.where(airborne,self.air+dt,0.)
        previous_peak = self.peak
        self.peak = torch.where(airborne,torch.maximum(self.peak,gap),0.)
        # Dense but short-lived guidance. Full credit needs 45 mm lift and directed travel.
        swing = airborne & (self.air<=.26)
        quality = ((gap-.008)/.037).clamp(0,1) * ((.095-gap)/.03).clamp(0,1)
        quality *= .25+.75*(progress/reach).clamp(0,1)
        # Pay for new peak height only, once per swing. Repeated short hops
        # by the strong leg cannot earn the missing leg's discovery credit.
        overdue = ((self.missed-.50)/.5).clamp(0,1)
        rise = (self.peak.clamp_max(.045)-previous_peak.clamp_max(.045)).clamp_min(0)
        self.discovery = (rise*overdue*swing/.045).sum(1).clamp_max(1.)
        self.swing = (quality*swing).sum(1).clamp_max(1.)
        self.missed = torch.where(clear[:,None] | landed,0.,self.missed+dt)
        self.landed = landed
        return (self.credit>0).float().mean(1)


def tracking(env,asset_cfg,std,command_name,side_steps=False):
    # Preserve legacy scoring on stairs, rough ground and slopes.
    old = linear_steps(env,asset_cfg,std,command_name,side_steps)
    r = reference(env)
    d = env.scene['robot'].data
    cmd = env.command_manager.get_term(command_name).request
    turn = r.flat & (cmd[:,2].abs()>.08) & (cmd[:,:2].abs().amax(1)<.03)
    side = r.flat & (cmd[:,1].abs()>.05) & (cmd[:,::2].abs().amax(1)<.03)
    mode = 3*turn*cmd[:,2].sign()+2*side*cmd[:,1].sign()
    xy = wheel_centers_body(env,env.stair_progress.wheels)[...,:2]
    if not hasattr(env,'v28'):
        env.v28 = Stride(xy)
        ids,_ = env.scene['robot'].find_geoms(WHEEL_GEOMS,preserve_order=True)
        env.v28.geoms = d.indexing.geom_ids[ids]
    s = env.v28
    s.active = turn|side
    sensor = env.scene[WHEEL_CONTACT].data
    order = env.stair_progress.order
    contact = sensor.found[:,order]>0
    loaded = contact & (sensor.force[:,order,2].abs()>5.)
    # Cylinder vertical extent includes tyre width when its axle is tilted.
    axis = d.data.geom_xmat[:,s.geoms,:,2]
    az = axis[...,2].abs().clamp_max(1.)
    gap = d.data.geom_xpos[:,s.geoms,2]-env.scene.env_origins[:,2:3]
    gap -= WHEEL_RADIUS*(1-az.square()).sqrt()+.0175*az
    reset = env.episode_length_buf<=1
    cov = s.advance(xy,gap,contact,loaded,mode,reset,env.step_dt)
    env.m3_coverage = torch.where(s.active,cov,env.m3_coverage)
    sign = cmd[:,2].sign()
    yaw = r.filtered[:,2]*sign
    rate = torch.where(turn,yaw,r.filtered[:,1]*cmd[:,1].sign())
    progress = (rate / cmd[:,1:].abs().amax(1).clamp_min(.10)).clamp(0,1)
    s.verified_stride = s.active*(.30*s.swing+.65*s.discovery*progress+(.35+.65*progress)*(cov+.35*(cov==1)))
    # A single repeatedly lifted leg cannot hide three dragging tyres.
    overdue = ((s.missed-.85)/.55).clamp(0,1)
    s.drag = s.active*r.ready*(contact.all(1)*(1-cov)
                               + .5*(loaded.sum(1)<2) + .8*(loaded*overdue).float().mean(1))
    s.reverse_yaw = turn*r.ready*((-yaw-.02).clamp_min(0)/.18).square().clamp_max(3)
    # In the base frame subtract translation and yaw to recover leg swing velocity.
    world = d.body_link_lin_vel_w[:,env.stair_progress.wheels]-d.root_link_lin_vel_w[:,None]
    rel = quat_apply_inverse(d.root_link_quat_w[:,None].expand(-1,4,-1),world)[...,0]
    leg_vx = rel + d.root_link_ang_vel_b[:,2:3]*xy[...,1]
    roll = d.joint_vel[:,asset_cfg.joint_ids]*WHEEL_RADIUS
    expected = cmd[:,:1]-cmd[:,2:3]*xy[...,1]+leg_vx
    slip = ((roll-expected).abs()-.06).clamp_min(0)/.18
    opposite = ((roll-leg_vx)*xy[...,1].sign()*sign[:,None]-.025).clamp_min(0)/.13
    s.wheel_conflict = s.active*(loaded*(slip.square()+turn[:,None]*opposite.square()).clamp_max(4)).mean(1)
    # Velocity of the lowest point on each wheel relative to the flat floor.
    # Spin and leg motion cancel for pure rolling. Score sustained sliding only.
    down = torch.zeros_like(axis)
    down[...,2] = -1
    radial = torch.nn.functional.normalize(down + axis*axis[...,2:],dim=2)
    edge = radial*WHEEL_RADIUS-.0175*axis*axis[...,2:].sign()
    offset = d.data.geom_xpos[:,s.geoms]+edge-d.body_link_pos_w[:,env.stair_progress.wheels]
    point = d.body_link_lin_vel_w[:,env.stair_progress.wheels] + torch.cross(
        d.body_link_ang_vel_w[:,env.stair_progress.wheels],offset,dim=2)
    skid = point[...,:2].norm(dim=2)
    s.scuff = s.active*(loaded*((skid-.05).clamp_min(0)/.22).square().clamp_max(3)).mean(1)
    tilt = ((d.projected_gravity_b[:,1].abs()-.052).clamp_min(0)/.08).square()
    rocking = (d.root_link_ang_vel_b[:,:2]/.85).square().mean(1)
    s.sway = s.active*(tilt+.60*rocking).clamp_max(4)
    dynamics(env,s,r,d)
    log = env.extras['log']
    def metric(key,v,mask):
        log[key] = (v*mask).sum()/mask.sum().clamp_min(1)
    moving = s.active & (r.age>.6)
    for j,leg in enumerate(('FL','FR','RL','RR')):
        metric('Gait/turn_step_'+leg,(s.credit[:,j]>0).float(),moving & turn)
    metric('Gait/step_effectiveness',cov,moving)
    metric('Gait/wheel_conflict',s.wheel_conflict,moving)
    metric('Gait/wheel_slip',(skid*loaded).sum(1)/loaded.sum(1).clamp_min(1),moving)
    metric('Gait/all_four_stepped',(cov==1).float(),moving)
    metric('Gait/drag_fraction',contact.all(1).float(),moving)
    metric('Tracking/yaw_direction_accuracy',(yaw>.025).float(),turn & moving)
    metric('Tracking/turn_drift',r.radius,turn & moving)
    for k,idx in [('yaw',2),('lateral',1),('forward',0),('reverse',0)]:
        mask = {'yaw':turn,'lateral':side,'forward':r.direction==1,'reverse':r.direction==-1}[k]
        metric('Tracking/'+k+'_velocity_error',(r.filtered[:,idx]-cmd[:,idx]).abs(),mask&r.flat&(r.age>.6))
    for k,i in [('roll',1),('pitch',0)]:
        metric('Stability/'+k+'_rms',d.projected_gravity_b[:,i].clamp(-1,1).asin().square(),moving)
        log['Stability/'+k+'_rms'] = log['Stability/'+k+'_rms'].sqrt()
    metric('Stability/gyro_rms',d.root_link_ang_vel_b[:,:2].square().mean(1),moving)
    log['Stability/gyro_rms'] = log['Stability/gyro_rms'].sqrt()
    stair = env.stair_progress
    end = env.reset_buf & stair.ascend
    if not hasattr(s,'attempts'):
        s.attempts = torch.zeros((),device=cmd.device)
        s.wins = s.attempts.clone()
    s.attempts += end.sum()
    s.wins += (end & stair.success).sum()
    log['Stairs/success_rate'] = s.wins/s.attempts.clamp_min(1)
    if hasattr(env,'v28_losses'):
        log['Distillation/teacher_loss'],log['Robustness/observation_loss'] = env.v28_losses
    base = velocity.track_linear_velocity(env,std=std,command_name=command_name)
    return torch.where(side,base*(.15+.85*cov),old)


def dynamics(env,s,r,d):
    u = env.action_manager.action
    dq = d.joint_vel[:,env.action_manager.get_term('legs').target_ids]
    tau = d.actuator_force
    if not hasattr(s,'prev'):
        s.prev,s.older,s.speed,s.force = [v.clone() for v in (u,u,dq,tau)]
    dd = u-2*s.prev+s.older
    # Only compare consecutive samples belonging to this episode.
    valid = env.episode_length_buf>2
    penalty = .5*(dd[:,:12].square().mean(1)+dd[:,12:].square().mean(1))
    scale = torch.where(r.flat,torch.where(s.active,.65,1.),.15)*valid
    acc = (dq-s.speed)/env.step_dt
    change = (tau-s.force)/env.step_dt
    s.smooth = scale*(penalty/.14+.20*(acc/100).square().mean(1)+.12*(change/500).square().mean(1)).clamp_max(5)
    log = env.extras['log']
    # Online demodulation at Nyquist. A constant target has zero response.
    if not hasattr(s,'alternating'):
        s.alternating = torch.zeros_like(u)
    s.alternating = torch.where(valid[:,None],-.8*s.alternating+.1*(u-s.prev),0.)
    log['Vibration/high_frequency_energy'] = s.alternating.square().mean()
    log['Vibration/action_second_diff'] = (penalty*valid).mean()
    log['Vibration/joint_acceleration'] = (acc.abs().mean(1)*valid).mean()
    log['Vibration/torque_rate'] = (change.abs().mean(1)*valid).mean()
    s.older.copy_(s.prev)
    s.prev.copy_(u)
    s.speed.copy_(dq)
    s.force.copy_(tau)


def component(env,key):
    return getattr(env.v28,key)


class SelectiveTeacher:
    use_mirror_loss = True
    mirror_loss_coeff = 1.

    def __init__(self,symmetry,source,device,env):
        from ..deploy.policy import Actor
        self.symmetry,self.env = symmetry,env
        self.teacher = Actor(source).to(device).requires_grad_(False)
        if self.teacher.task!='M3-Precision' or self.teacher.rolling is not None:
            raise ValueError('Need direct M3-Precision actor')

    def augment_batch(self,batch,original_batch_size):
        self.symmetry.augment_batch(batch,original_batch_size)

    def compute_loss(self,actor,batch,original_batch_size):
        x = batch.observations['actor'][:original_batch_size]
        mean = actor.output_mean[:original_batch_size].clamp(-1,1)
        cmd = x[:,42:45]
        history = x[:,185:265].reshape(-1,5,16)
        oscillation = history.diff(n=2,dim=1).square().mean((1,2))
        # No teacher during a turn, lateral step, gross tilt or alternating commands.
        keep = (cmd[:,1:].abs().amax(1)<.025)&(x[:,29]<-.85)&(oscillation<.10)
        weight = keep*torch.where(cmd[:,0].abs()>.04,1.,.4)
        with torch.no_grad():
            goal = self.teacher(x)
        anchor = ((mean-goal).square().mean(1)*weight).mean()
        # 25 Hz alternation at 50 Hz from recorded V27 telemetry. Perturb sensor
        # and executed-action histories only; no map/contact labels in either branch.
        noisy = x.clone()
        alt = x.new_tensor([1.,-1.,1.,-1.,1.])[None,:,None]
        for lo,hi,sigma in ((105,165,.035),(165,185,.018),(185,265,.035)):
            part = noisy[:,lo:hi].view(-1,5,(hi-lo)//5)
            part.add_(sigma*alt*torch.randn_like(part[:,:1]))
        prediction = actor.mlp(actor.obs_normalizer(noisy)).clamp(-1,1)
        robust = (prediction-mean.detach()).square().mean()
        self.env.v28_losses = (anchor.detach(),robust.detach())
        mirror = self.symmetry.compute_loss(actor,batch,original_batch_size)
        return self.symmetry.mirror_loss_coeff*mirror + 10*anchor + 3*robust


def configure_velocity(cfg,training=False):
    cfg.actions['legs'].__class__ = EncoderCfg
    for group in cfg.observations.values():
        for key,sigma in [('leg_vel',.22),('wheel_vel',.35)]:
            group.terms[key].func = policy_velocity
            if training:
                group.terms[key].noise = UniformNoiseCfg(n_min=-sigma,n_max=sigma)


def configure_v28(cfg):
    configure_v25(cfg)
    configure_velocity(cfg,True)
    cfg.rewards['linear_tracking'].func = tracking
    for key,weight in [('verified_stride',2.5),('drag',-1.25),('reverse_yaw',-2.),
                       ('scuff',-.85),('wheel_conflict',-1.5),('sway',-.85),('smooth',-.45)]:
        cfg.rewards[key] = RewardTermCfg(func=component,params={'key':key},weight=weight)
    cfg.rewards['loaded_wheel_scrub'].weight = -1.6
    cfg.rewards['step_coverage'].weight = 1.1
    cfg.events['wheel_friction'].params['ranges'] = (.5,1.5)
    cfg.events['motor_capacity'].params['effort_limit_range'] = (.85,1.)
    cfg.events['encoder_bias'].params['bias_range'] = (-.02,.02)
    cfg.events['base_com'].params['ranges'] = {0:(-.02,.02),1:(-.015,.015),2:(-.01,.01)}
    cfg.events['leg_response'] = EventTermCfg(func=dr.pd_gains,mode='startup',
        params=dict(asset_cfg=SceneEntityCfg('robot',actuator_ids=[0,1]),kp_range=(.90,1.1),kd_range=(.90,1.1)))
    cfg.events['dry_friction'] = EventTermCfg(func=dr.joint_friction,mode='startup',
        params=dict(asset_cfg=SceneEntityCfg('robot',joint_names=LEG_JOINTS),ranges=(.3,.7)))
    cfg.events['payload'] = EventTermCfg(func=dr.pseudo_inertia,mode='startup',
        params=dict(asset_cfg=SceneEntityCfg('robot',body_names=('base',)),alpha_range=(-.0526,.0476)))
    for motor in cfg.scene.entities['robot'].articulation.actuators:
        motor.delay_max_lag = 4
