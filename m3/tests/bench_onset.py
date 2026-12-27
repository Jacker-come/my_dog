"""Measure lateral starts, restarts and sign reversals in the sensor simulator."""
from pathlib import Path
import argparse
import json
import multiprocessing as mp
import numpy as np
import torch
from bench_crest import start, flat_bench, Actor, State


def trial(job):
    path, first, mu, *delay = job
    s = flat_bench()
    s.model.geom_friction[s.wheels,0] = mu
    c = start(s, Actor(path))
    for _ in range(delay[0] if delay else 0):
        c.step()
    out = []
    for name, sign, wait in [('initial',first,0),('restart',-first,600),('reverse',first,0)]:
        for _ in range(wait):
            c.step()
        R = s.data.body('base').xmat.copy().reshape(3,3)
        origin = s.data.qpos[:3].copy()
        a, feet, support, world = [], [], [], []
        for i in range(1000):
            c.step((0,sign*.3,0))
            if c.state!=State.RL:
                raise RuntimeError((path,name,i,c.state))
            if i%8!=7:
                continue
            x,y,_ = (s.data.qpos[:3]-origin)@R
            rot=s.data.body('base').xmat.reshape(3,3)
            pos=s.data.geom_xpos[s.wheels]
            feet.append((pos-s.data.body("base").xpos)@rot)
            support.append(s.contacts()[0])
            world.append((pos-origin)@R)
            a.append([x,y*sign,sign*c.command[1],np.degrees(np.arctan2(rot[2,1],rot[2,2])),
                np.degrees(np.arctan2((R.T@rot)[1,0],(R.T@rot)[0,0]))])
        a=np.array(a)
        assert np.isfinite(a).all()
        # Non-overlapping 100 ms intervals suppress within-step speed ripple.
        y=np.r_[0,a[4::5,1]]
        v=np.diff(y)*10
        target=a[:,2].reshape(-1,5).mean(1)
        err=abs(v-target)
        hit=np.flatnonzero((v[:-1]>.12)&(v[1:]>.12))
        gap=np.maximum.accumulate(v[:14])-v[:14]
        # Relative to the body. Compare every 100 ms stride after the command ramp.
        f=np.array(feet)
        stride=f[55:]-f[50:-5]
        dx=np.abs(stride[:,:,0])*1000
        dy=np.abs(stride[:,:,1])*1000
        loaded=np.lib.stride_tricks.sliding_window_view(np.array(support)[50:],6,axis=0).sum(-1)
        def split_peak(values,mask):
            return [float(np.percentile(x[m],95)) if m.any() else None
                    for x,m in zip(values.T,mask.T)]
        ground=np.array(world)
        wx=abs(ground[55:,:,0]-ground[50:-5,:,0])*1000
        row=dict(swing_x=split_peak(dx,loaded<=2),support_x=split_peak(dx,loaded>=4),
                 swing_world_x=split_peak(wx,loaded<=2),swing_fraction=(loaded<=2).mean(0).tolist(),
                 leg_x95=np.percentile(dx,95,axis=0).tolist(),
                 leg_y95=np.percentile(dy,95,axis=0).tolist(),
                 wait_ticks=delay[0] if delay else 0,mode=name,sign=sign,mu=mu,delay=hit[0]*.1 if len(hit) else 2.5,
                 dip=gap.max(),stall=.1*np.count_nonzero(v[6:15]<.08),
                 error=err[:15].mean(),x=abs(a[:,0]).max(),yaw=abs(a[:,4]).max(),
                 roll=abs(a[:75,3]).max(),steady=v[15:].mean(),cm1=y[10]*100,
                 speeds=v[:15].round(3).tolist())
        out.append(row)
    return out


def measure_starts(path,pool,frictions=(1.1,)):
    conditions = [(mu,0) for mu in frictions]
    if len(conditions)>1:
        conditions.append((1.1,104))
    jobs = [(path,k,mu,t) for mu,t in conditions for k in (1,-1)]
    rows = [row for group in pool.map(trial,jobs) for row in group]
    for r in rows:
        print(path.name,r['mode'],r['sign'],r['mu'],np.round([r[k] for k in ['delay','stall','dip','cm1','x','yaw','roll','steady']],3),r['speeds'],flush=True)
    def score_trial(r):
        worst = max(r["leg_x95"])/15
        skew = max(x/max(y,10) for x,y in zip(r["leg_x95"],r["leg_y95"]))
        return (worst + 2*skew + r["error"]/.05 + r["dip"]/.1 + r["stall"]/.2
                + r["delay"]/.6 + r["x"]/.08 + r["yaw"]/6 + r["roll"]/6
                + abs(r["steady"]-.3)/.06)
    score = float(np.mean([score_trial(r) for r in rows]))
    print(path,'onset',round(score,3),flush=True)
    return dict(score=score,trials=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('models',type=Path,nargs='+')
    parser.add_argument('--stress',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    with mp.get_context('fork').Pool(4 if args.stress else 2) as pool:
        for path in args.models:
            result=measure_starts(path,pool,(1.1,.8,1.4) if args.stress else (1.1,))
            out=path.parent/'validation'/(path.stem+('_starts_stress' if args.stress else '_starts')+'.json')
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(result,indent=2,allow_nan=False))
