"""Flat lateral and pivot objectives only. V29 standalone branch; not used by V30."""
import torch
from mjlab.managers import RewardTermCfg
from mjlab.tasks.velocity import mdp as velocity
from .precision_v28 import configure_v28, tracking, component
from ..training.precision import reference
from ...env.locomotion.hybrid import nominal_wheel_xy, wheel_centers_body


def geometry(gravity, xy, side):
    # Soft tolerances; lateral steps are free in y, never lock swing height.
    offset = xy - nominal_wheel_xy(xy)
    x = offset[...,0]
    axle = (x[:,::2]-x[:,1::2]).abs()
    tilt = (gravity[:,:2].abs()-.030).relu()/.065
    pair = (axle-.045).relu()/.065
    reach = (x.abs()-.075).relu()/.08
    lateral = pair.square().mean(1)+.6*reach.square().mean(1)
    # In-place turns permit opposite tangential swings on the two sides.
    radial = torch.nn.functional.normalize(nominal_wheel_xy(xy),dim=1)
    off_radius = ((offset*radial).sum(2).abs()-.040).relu()/.055
    overreach = (offset.norm(dim=2)-.105).relu()/.075
    pivot = (off_radius.square()+overreach.square()).mean(1)
    cost = torch.where(side,lateral,pivot)
    return tilt.square().sum(1), cost, axle.amax(1)


def maneuver(env,asset_cfg,std,command_name,side_steps=False):
    legacy = tracking(env,asset_cfg,std,command_name,side_steps)
    d = env.scene['robot'].data
    cmd = env.command_manager.get_term(command_name).request
    r,s = reference(env),env.v28
    side = r.flat & (cmd[:,1].abs()>.05) & (cmd[:,::2].abs().amax(1)<.03)
    turn = r.flat & (cmd[:,2].abs()>.08) & (cmd[:,:2].abs().amax(1)<.03)
    active = side | turn
    xy = wheel_centers_body(env,env.stair_progress.wheels)[...,:2]
    tilt,layout,axle = geometry(d.projected_gravity_b,xy,side)
    # Smooth penalties retain gradients in large-error postures.
    s.level_motion = active*((1+tilt).sqrt()-1)
    s.axle_motion = active*((1+layout).sqrt()-1)
    error = ((r.filtered[:,:2]-cmd[:,:2])/.11).square().sum(1)
    error += ((r.filtered[:,2]-cmd[:,2])/.15).square()
    s.maneuver_match = active*r.ready/(1+error)
    quality = 1/(1+.45*tilt+.30*layout)
    # Preserve the incentive to step even before posture has converged.
    s.verified_stride = s.verified_stride*(.30+.70*quality)
    base = velocity.track_linear_velocity(env,std=std,command_name=command_name)
    log = env.extras['log']
    for name,mask in [('turn_left',turn&(cmd[:,2]>0)),('turn_right',turn&(cmd[:,2]<0)),
                      ('left',side&(cmd[:,1]>0)),('right',side&(cmd[:,1]<0))]:
        mask = mask & (r.age>.6)
        n = mask.sum().clamp_min(1)
        for k,v in [('pitch_deg',d.projected_gravity_b[:,0].abs().clamp_max(1).asin().rad2deg()),
                    ('roll_deg',d.projected_gravity_b[:,1].abs().clamp_max(1).asin().rad2deg()),
                    ('axle_mm',axle*1000)]:
            log[f'Posture/{name}_{k}'] = (v*mask).sum()/n
    return torch.where(side,base*(.55+.45*env.m3_coverage),legacy)


def configure_v29(cfg):
    configure_v28(cfg)
    cfg.rewards['linear_tracking'].func = maneuver
    for key,weight in [('level_motion',-1.65),('axle_motion',-1.15),('maneuver_match',1.6)]:
        cfg.rewards[key] = RewardTermCfg(func=component,params={'key':key},weight=weight)
