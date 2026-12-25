"""V13: blind policy, privileged contact supervision, deployment-like targets."""
from copy import deepcopy
import torch
from mjlab.envs.mdp.actions.actions import (JointPositionAction, JointVelocityAction,
    JointPositionActionCfg, JointVelocityActionCfg)
from mjlab.managers import RewardTermCfg
from common.scene.terrain import _mask
from ...env.locomotion.driving import COMMAND, requested_command, M3VelocityCommand, M3VelocityCommandCfg
from ...env.locomotion.hybrid import (wheel_centers_body, nominal_wheel_xy, contact_observation,
                     _phase, _step_targets, _stepping, turn_threshold)
from ...spec.robot import LEG_ACTION_SCALE, WHEEL_TARGET_LIMIT, WHEEL_RADIUS
from ..pair_training import M3BlindRunner

class ProprioRunner(M3BlindRunner):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Preserve the 315-D ABI. Constant zero inputs keep these columns zero.
        with torch.no_grad():
            state=self.alg.get_policy().state_dict()
            state['obs_normalizer._mean'][...,265:305].zero_()
            for key in ('_std','_var'):
                state['obs_normalizer.'+key][...,265:305].fill_(1.)
            w=state['mlp.0.weight']
            assert w.shape[1]==315
            w[:,265:305].zero_()

def reserved(env):
    return torch.zeros((env.num_envs,4),device=env.device)

class Filter:
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.sent=torch.zeros_like(self._raw_actions)
        self.goal=self.sent.clone()
        self.leg=isinstance(self,JointPositionAction)
        self.delta=(6. if self.leg else 50.)*env.physics_dt
        if self.leg:
            self.hips=[i for i,n in enumerate(self.target_names) if '_hip_' in n]
            assert len(self.hips)==4

    def reset(self,env_ids=None):
        super().reset(env_ids)
        self.sent[env_ids]=0
        self.goal[env_ids]=0

    def process_actions(self,actions):
        super().process_actions(actions)
        goal=self._processed_actions-self._offset
        if self.leg:
            goal[:,self.hips]=goal[:,self.hips].clamp(-.30,.30)
            self.goal.lerp_(goal,.65)
        else:
            self.goal.copy_(goal)

    def apply_actions(self):
        self.sent.add_((self.goal-self.sent).clamp(-self.delta,self.delta))
        self._processed_actions=self.sent+self._offset
        super().apply_actions()

class Legs(Filter,JointPositionAction): pass
class Wheels(Filter,JointVelocityAction): pass
class LegCfg(JointPositionActionCfg):
    def build(self,env): return Legs(self,env)
class WheelCfg(JointVelocityActionCfg):
    def build(self,env): return Wheels(self,env)

def executed(env):
    term=env.action_manager.get_term
    return torch.cat((term('legs').sent/LEG_ACTION_SCALE,
                      term('wheels').sent/WHEEL_TARGET_LIMIT),dim=1)

class Commands(M3VelocityCommand):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.desired=torch.zeros_like(self.request)
        self.current=torch.zeros_like(self.request)

    def _resample_command(self,env_ids):
        # A virtual joystick. No map, progress, pose, contact or heading feedback.
        r=torch.rand((len(env_ids),6),device=self.device)
        mode=r[:,0]
        sustained=mode<.36
        straight=mode<.55
        lateral=(mode>=.55)&(mode<.73)
        turn=(mode>=.73)&(mode<.91)
        sign=torch.where(r[:,1]<.5,-1.,1.)
        mag=torch.where(r[:,2]<.5,.30,.12+.18*r[:,3])
        x=torch.where(sustained,.30,straight*sign*mag)
        self.desired[env_ids]=torch.stack((x,lateral*sign*mag,
                                          turn*sign*mag.clamp_min(.23)),1)
        self.time_left[env_ids]=torch.where(sustained,30.,2.+4.*r[:,4])
        self.pause_at[env_ids]=torch.where(sustained&(r[:,5]<.55),2.+12.*r[:,2],-1.)
        self.pause_length[env_ids]=.5+2.*r[:,3]
        self.reanchor[env_ids]=True
        self.is_standing_env[env_ids]=mode>=.91

    def reset(self,env_ids=None):
        self.current[env_ids]=0
        self.desired[env_ids]=0
        return super().reset(env_ids)

    def _update_command(self,env_ids=None):
        elapsed=30.-self.time_left-self.pause_at
        pause=(self.pause_at>=0)&(elapsed>=0)&(elapsed<self.pause_length)
        self.request.copy_(torch.where(pause[:,None],0.,self.desired))
        self._ramp_request()

    def _ramp_request(self):
        goal=self.request.clamp(-.30,.30)
        goal=torch.where(goal*self.current<0,0.,goal)
        rate=torch.where(goal.abs()<self.current.abs(),1.5,.30)*self._env.step_dt
        self.current.add_((goal-self.current).clamp(-rate,rate))
        self.request.copy_(self.current)
        self.vel_command_b.copy_(self.current)

class CommandCfg(M3VelocityCommandCfg):
    def build(self,env): return Commands(self,env)

def rolling(env):
    cmd=requested_command(env)
    straight=(cmd[:,1:].abs().amax(1)<.03)&_mask(env,'flat')
    wheels=env.action_manager.get_term('wheels').sent
    error=wheels-cmd[:,:1]/WHEEL_RADIUS
    return straight*(error.square().mean(1)+error.square().amax(1)).clamp_max(50)/12

def placement(env,asset_cfg):
    cmd=requested_command(env)
    xy=wheel_centers_body(env,asset_cfg.body_ids)[...,:2]
    err=(xy-nominal_wheel_xy(xy)).abs()
    excess=((err-.045).clamp_min(0)/.08).square().sum(2)
    return _mask(env,'flat')*(cmd[:,1:].abs().amax(1)<.03)*excess.amax(1).clamp_max(4)

def lift(env,asset_cfg):
    cmd=requested_command(env)
    swing,target,_=_step_targets(_phase(env),cmd[:,2],turn_threshold(env))
    contact=contact_observation(env).bool()
    height=env.scene['robot'].data.body_link_pos_w[:,asset_cfg.body_ids,2]
    clearance=height-env.scene.env_origins[:,2:3]-WHEEL_RADIUS
    match=torch.exp(-((clearance-target)/.025).square())
    active=_mask(env,'flat')&_stepping(env)&(contact.sum(1)>=2)
    return active*(swing&~contact).float().mul(match).sum(1)

def configure(cfg,play):
    terms=cfg.observations['actor'].terms
    for key in ('wheel_contact','wheel_air_time'):
        terms[key]=type(terms[key])(func=reserved)
    cfg.observations['critic']=deepcopy(cfg.observations['actor'])
    for group in cfg.observations.values():
        group.terms['last_action'].func=executed
    for key,cls in [('legs',LegCfg),('wheels',WheelCfg)]:
        cfg.actions[key].__class__=cls
    if not play:
        command=cfg.commands[COMMAND]
        command.__class__=CommandCfg
        command.init_velocity_prob=0.
        cfg.events['wheel_friction'].params['shared_random']=False
        params=cfg.rewards['step_clearance'].params
        cfg.rewards["linear_tracking"].func=linear_steps
        cfg.rewards["linear_tracking"].params["asset_cfg"]=params["asset_cfg"]
        cfg.rewards["yaw_tracking"].func=yaw_steps
        cfg.rewards["maneuver_progress"].func=step_progress
        cfg.rewards["step_coverage"]=RewardTermCfg(func=step_coverage,weight=.45)
        cfg.rewards['flat_wheel_sync']=RewardTermCfg(func=rolling,weight=-.65)
        cfg.rewards["flat_height_transition"]=RewardTermCfg(func=flat_height,weight=-.85)
        cfg.rewards['flat_leg_retraction']=RewardTermCfg(func=placement,weight=-.85,params=params)
        cfg.rewards['flat_active_lift']=RewardTermCfg(func=lift,weight=1.2,params=params)
    return cfg

# Reward-only state. No channel from this tracker to the actor or critic.
class StepCredit:
    def __init__(self,xyz):
        self.start=xyz.clone()
        self.peak=torch.zeros_like(xyz[...,0])
        self.air=torch.zeros_like(self.peak)
        self.credit=torch.zeros_like(self.peak)
        self.previous=torch.zeros_like(self.peak,dtype=torch.bool)
        self.direction=torch.zeros_like(xyz[:,0,:2])

    def update(self,xyz,ground,cmd,reset,dt,threshold=.20,side_mask=None):
        lateral,yaw=cmd[:,1],cmd[:,2]
        direction=torch.stack((lateral,yaw),1)
        active=(lateral.abs()>.05)|(yaw.abs()>threshold)
        clear=reset|~active|((direction*self.direction).sum(1)<=0)
        self.direction.copy_(direction)
        self.credit.sub_(dt).clamp_min_(0)
        self.credit[clear]=0
        self.air[clear]=0
        self.peak[clear]=0
        self.previous[clear]=False
        takeoff=self.previous&~ground
        self.start=torch.where(takeoff[...,None],xyz,self.start)
        supported=ground.sum(1)>=2
        in_air=~ground&supported[:,None]&active[:,None]
        valid=in_air&(takeoff|(self.air>0))
        delta=xyz-self.start
        tangent=torch.stack((-self.start[...,1],self.start[...,0]),2)
        vector=tangent*yaw[:,None,None]
        vector[...,1]+=lateral[:,None]
        reach=(delta[...,:2]*vector).sum(2)/vector.norm(dim=2).clamp_min(.01)
        minimum=torch.where(yaw.abs()>threshold,.012,.025)
        landed=ground&supported[:,None]&(self.air>=.04)&(self.air<=.34)
        landed &= (self.peak>=.015)&(reach>=minimum[:,None])
        if threshold < .20:
            # Reject swings that mostly move radially instead of along the yaw tangent.
            turning=(yaw.abs()>threshold)&(lateral.abs()<.03)
            landed &= ~turning[:,None] | (reach>=.60*delta[...,:2].norm(dim=2))
        if side_mask is not None:
            self.score_side(side_mask, delta, lateral, valid, takeoff, ground, landed)
        self.credit.masked_fill_(landed,.84)
        self.air=torch.where(valid,self.air+dt,0.)
        self.peak=torch.where(valid,torch.maximum(self.peak,delta[...,2]),0.)
        self.previous.copy_(ground)
        return (self.credit>0).float().mean(1)

    def score_side(self, mask, delta, lateral, valid, takeoff, ground, landed):
        # Body-frame displacement per leg from the first airborne sample.
        # Don't sum signed X across legs: opposite diagonal swings would cancel.
        if not hasattr(self, "peak_x"):
            self.peak_x = torch.zeros_like(self.air)
        side = mask[:,None]
        dx = delta[...,0].abs()
        dy = delta[...,1] * lateral.sign()[:,None]
        touchdown = ground & (self.air>0) & side
        tracking = side & (valid | touchdown)
        previous = torch.where(takeoff, 0., self.peak_x)
        self.peak_x = torch.where(tracking, torch.maximum(previous, dx), 0.)
        # A 40 mm sideways step may finish 14 mm off line, with at most
        # 24 mm fore-aft excursion along its entire swing.
        on_line = (dx <= .35*dy) & (self.peak_x <= .010+.35*dy)
        self.credit.masked_fill_(touchdown, 0.)
        landed &= ~side | on_line
        error = (dx-.010-.25*dy.clamp_min(0)).clamp_min(0)
        self.side_cost = (tracking*(error/.050).square().clamp_max(4.)).sum(1)*.5
        # Continuous guidance before the first qualified step, without paying for dragging.
        reach = (dy/.055).clamp(0.,1.)
        direct = torch.exp(-(self.peak_x/.045).square())
        lift = (torch.maximum(self.peak,delta[...,2])/.025).clamp(0.,1.)
        self.side_quality = (tracking*reach*direct*lift).sum(1)*.5

def linear_steps(env,asset_cfg,std,command_name,side_steps=False):
    from mjlab.tasks.velocity import mdp as velocity
    xyz=wheel_centers_body(env,asset_cfg.body_ids)
    if not hasattr(env,'m3_steps'):
        env.m3_steps=StepCredit(xyz)
    cmd=requested_command(env)
    side_mask = None
    if side_steps:
        side_mask = (_mask(env,"flat") & (cmd[:,1].abs()>.05)
                     & (cmd[:,0].abs()<.03) & (cmd[:,2].abs()<.03))
    env.m3_coverage=env.m3_steps.update(xyz,contact_observation(env).bool(),
                                     cmd,env.episode_length_buf<=1,env.step_dt,turn_threshold(env),side_mask)
    base=velocity.track_linear_velocity(env,std=std,command_name=command_name)
    return base*torch.where(cmd[:,1].abs()>.05,.25+.75*env.m3_coverage,1.)

def yaw_steps(env,std,command_name):
    from mjlab.tasks.velocity import mdp as velocity
    base=velocity.track_angular_velocity(env,std=std,command_name=command_name)
    return base*torch.where(requested_command(env)[:,2].abs()>turn_threshold(env),.25+.75*env.m3_coverage,1.)

def step_progress(env):
    from ...env.locomotion.stairs import maneuver_progress
    return maneuver_progress(env)*torch.where(_stepping(env),env.m3_coverage,1.)

def step_coverage(env):
    return _stepping(env)*env.m3_coverage

def flat_height(env):
    # Flat floor only. Nominal loaded PD stance measured at 312.6 mm.
    data=env.scene['robot'].data
    z=data.root_link_pos_w[:,2]-env.scene.env_origins[:,2]
    error=((z-.313).abs()-.012).clamp_min(0)
    return _mask(env,'flat')*((error/.04).square()+.35*(data.root_link_lin_vel_w[:,2]/.20).square()).clamp_max(4)
