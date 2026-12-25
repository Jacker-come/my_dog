"""V27 retention and movement-gated step learning. Training labels only."""
import torch
from mjlab.managers import RewardTermCfg
from mjlab.tasks.velocity import mdp as velocity
from ..training.precision import reference
from .precision_v28 import SelectiveTeacher, component, configure_v28, tracking


class FullTeacher(SelectiveTeacher):
    def compute_loss(self,actor,batch,original_batch_size):
        x = batch.observations['actor'][:original_batch_size]
        raw = actor.output_mean[:original_batch_size]
        cmd = x[:,42:45]
        # All samples including starts, stops, stairs and both pivot directions.
        # Balance commands so long forward courses cannot erase rare maneuvers.
        axis = cmd.abs().argmax(1)
        value = cmd.gather(1,axis[:,None]).squeeze(1)
        group = torch.where(value.abs()<.025,0,1+2*axis+(value<0).long())
        with torch.no_grad():
            target = self.teacher.mlp((x-self.teacher.mean)/(self.teacher.std+.01))
        mean = raw.clamp(-1,1)
        error = ((mean-target.clamp(-1,1)).square()+.1*(raw-target).square()).mean(1)
        counts = x.new_zeros(7).scatter_add_(0,group,torch.ones_like(error))
        balanced = (error/counts[group].clamp_min(1)).sum()/(counts>0).sum().clamp_min(1)
        anchor = .5*(balanced+error.mean())
        # Reject alternating encoder/action noise without copying the teacher's jitter.
        noisy = x.clone()
        alt = x.new_tensor([1.,-1.,1.,-1.,1.])[None,:,None]
        for lo,hi,sigma in ((105,165,.035),(165,185,.018),(185,265,.035)):
            part = noisy[:,lo:hi].view(-1,5,(hi-lo)//5)
            part.add_(sigma*alt*torch.randn_like(part[:,:1]))
        prediction = actor.mlp(actor.obs_normalizer(noisy)).clamp(-1,1)
        robust = (prediction-mean.detach()).square().mean()
        self.env.v28_losses = (anchor.detach(),robust.detach())
        mirror = self.symmetry.compute_loss(actor,batch,original_batch_size)
        return .25*self.symmetry.mirror_loss_coeff*mirror + 100*anchor + 8*robust


def weakest_lift(s,dt):
    # Collect the best supported clearance on each wheel across one gait cycle.
    # Reset on command change or episode boundary, including sign reversals.
    if not hasattr(s,'recent_lift'):
        s.recent_lift = torch.zeros_like(s.peak)
    fresh = (s.missed==0) & ~s.landed
    s.recent_lift.masked_fill_(fresh,0.)
    peak = torch.where((s.air>0)&(s.air<=.26),s.peak,0.).clamp(0,.040)
    s.recent_lift.copy_(torch.maximum(peak,(s.recent_lift-.040*dt/.9).relu()))
    return s.recent_lift.amin(1)/.040


def retain_motion(env,asset_cfg,std,command_name,side_steps=False):
    legacy = tracking(env,asset_cfg,std,command_name,side_steps)
    s,r = env.v28,reference(env)
    d = env.scene['robot'].data
    cmd = env.command_manager.get_term(command_name).request
    turn = s.active & (cmd[:,2].abs()>.08)
    side = s.active & ~turn
    axis = torch.where(turn,2,1)[:,None]
    goal = cmd.gather(1,axis).squeeze(1)
    speed = r.filtered.gather(1,axis).squeeze(1)*goal.sign()
    progress = (speed/goal.abs().clamp_min(.06)).clamp(0,1)
    error = ((r.filtered[:,:2]-cmd[:,:2])/.14).square().sum(1)
    error += ((r.filtered[:,2]-cmd[:,2])/.18).square()
    s.directed_motion = s.active*r.ready*progress/(1+error)
    # Credit directed landings separately on every limb. Retain dense
    # discovery for a previously grounded tyre even at low initial speed.
    coverage = env.m3_coverage
    s.four_lift = s.active*progress*weakest_lift(s,env.step_dt)
    s.verified_stride = s.active*(.20*s.swing+.55*s.discovery+
        progress*(coverage+.5*(coverage==1)+.4*s.landed.float().sum(1)))
    # Mild penalty only for gross tilt. Do not constrain the limb trajectory.
    s.sway = s.active*((d.projected_gravity_b[:,:2].abs()-.105).relu()/.10).square().sum(1).clamp_max(3)
    # Isolate persistent 25 Hz target oscillation, separate from ordinary gait.
    s.hf_motion = r.flat*(s.alternating[:,:12].square().mean(1)/.0025).clamp_max(4)
    for name,mask in [('side',side),('turn',turn)]:
        mask = mask & (r.age>.6)
        for i,leg in enumerate(('FL','FR','RL','RR')):
            env.extras['log'][f'V30/{name}_landings_per_s_{leg}'] = (
                (s.landed[:,i]&mask).sum()/mask.sum().clamp_min(1)/env.step_dt)
    # Velocity is scored even when the first step has not landed yet.
    base = velocity.track_linear_velocity(env,std=std,command_name=command_name)
    return torch.where(side,base,legacy)


def configure_v30(cfg):
    configure_v28(cfg)
    cfg.rewards['linear_tracking'].func = retain_motion
    for key,weight in [('four_lift',1.35),('directed_motion',3.),('hf_motion',-.32)]:
        cfg.rewards[key] = RewardTermCfg(func=component,params={'key':key},weight=weight)
    for name,w in dict(verified_stride=2.,drag=-.65,scuff=-.40,wheel_conflict=-.40,
                       sway=-.25,smooth=-.12,loaded_wheel_scrub=-.65).items():
        cfg.rewards[name].weight = w


def validate_checkpoint(path):
    """Run separately to avoid a second GPU environment or changing PPO RNG."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    path = Path(path).resolve()
    if path.name in ('model_0.pt','model_interrupted.pt'):
        return
    if os.environ.get("M3_SKIP_AUTO_EVAL", "").lower() in ("1", "true", "yes"):
        print("[V30] Skipped CPU regression", path.name, flush=True)
        return
    folder = path.parent/'validation'
    folder.mkdir(exist_ok=True)
    script = Path(__file__).resolve().parents[2]/'scripts/evaluate.py'
    print('[V30] CPU regression',path.name,flush=True)
    with (folder/(path.stem+'.log')).open('w') as log:
        proc = subprocess.run([sys.executable,'-u',str(script),str(path)],stdout=log,
                              stderr=subprocess.STDOUT)
    if proc.returncode:
        print('[V30] Evaluation failed; see',log.name,flush=True)
    else:
        print(Path(log.name).read_text().splitlines()[-1],flush=True)
