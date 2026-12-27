"""Long-hold validation only. Never supply the scoring pose to the controller."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from bench_crest import Actor, Scene, State, flat_bench, start, stairs


def run(job):
    path,sign,mu,delay = job
    actor = Actor(path)
    if not sign:
        return stairs(Scene(True),actor)
    s = flat_bench()
    s.model.geom_friction[s.wheels,0] = mu
    try:
        c = start(s,actor)
    except (AssertionError, RuntimeError, FloatingPointError) as exc:
        return dict(failed=repr(exc),at_s=0.)
    for _ in range(delay):
        c.step()
    R = s.data.body('base').xmat.reshape(3,3)
    heading = np.arctan2(R[1,0],R[0,0])
    co,si = np.cos(heading),np.sin(heading)
    basis = np.array([[co,-si],[si,co]])
    origin = s.data.qpos[:2].copy()
    records = []
    for i in range(6800):
        c.step((0,.3*sign,0) if i<6000 else (0,0,0))
        if c.state!=State.RL:
            return dict(failed=c.state.name,at_s=i/400)
        if i%8!=7:
            continue
        R = s.data.body('base').xmat.reshape(3,3)
        yaw = np.arctan2(R[1,0],R[0,0])-heading
        angles = [np.arctan2(np.sin(yaw),np.cos(yaw)),np.arctan2(R[2,1],R[2,2]),-np.arcsin(R[2,0])]
        az = abs(s.data.geom_xmat[s.wheels,8]).clip(0,1)
        radius,width = s.model.geom_size[s.wheels,:2].T
        clearance = s.heights-radius*np.sqrt(1-az**2)-width*az
        records.append([*((s.data.qpos[:2]-origin)@basis),*np.degrees(angles),
                        (R.T@s.speed[:3])[1],abs(c.wheel).mean(),clearance.max()*1000])
    a = np.array(records)
    if not np.isfinite(a).all():
        return dict(failed="nonfinite")
    steady = a[75:750]
    row = dict(x=a[749,0],y=a[749,1],yaw=a[749,2],max_x=abs(a[:750,0]).max(),
               max_yaw=abs(a[:750,2]).max(),roll_rms=np.mean(steady[:,3]**2)**.5,
               pitch_rms=np.mean(steady[:,4]**2)**.5,vy=steady[:,5].mean(),
               wheel=steady[:,6].mean(),lift_mm=a[:750,7].max(),
               stop_shift=np.linalg.norm(a[-1,:2]-a[749,:2]),stop_yaw=a[-1,2]-a[749,2])
    return {k:round(float(v),5) for k,v in row.items()}


def measure(path, pool, trials):
    jobs = [(path,s,mu,t) for mu,t in trials for s in (1,-1)]+[(path,0,0,0)]
    rows = pool.map(run,jobs)
    scores = []
    issues = []
    for job,row in zip(jobs[:-1],rows[:-1]):
        _,sign,mu,t = job
        row.update(sign=sign,mu=mu,delay=t)
        print(path.name,sign,mu,row,flush=True)
        if 'failed' in row:
            issues.append('fell')
            continue
        ratios = dict(path=row['max_x']/.15,heading=row['max_yaw']/5,
            speed=abs(row['vy']-.3*sign)/.03,roll=row['roll_rms']/2,
            pitch=row['pitch_rms']/2,lift=row['lift_mm']/25,wheel=row['wheel']/.45,
            stop=row['stop_shift']/.10)
        issues.extend(k for k,v in ratios.items() if v>1)
        scores.append(sum(ratios.values())+max(ratios.values()))
    stair = rows[-1]
    if not stair['passed'] or stair['peak_side_m']>.05:
        issues.append('stairs')
    score = float(np.mean(scores)) if len(scores)==len(rows)-1 else 10000.
    if not stair['passed']:
        score += 1000.
    score += 5*max(0,stair['peak_side_m']/.05-1)
    print(path,'score',round(score,2),'issues',sorted(set(issues)),flush=True)
    return dict(checkpoint=str(path),stairs=stair,trials=rows[:-1],score=score,issues=sorted(set(issues)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('models',type=Path,nargs='+')
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument('--stress',action='store_true')
    suite.add_argument('--holdout',action='store_true',help='Independent friction and start phase trials')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    torch.set_num_threads(1)
    trials=[(1.1,0)]
    if args.stress:
        trials.extend([(.8,48),(1.4,104),(1.1,168)])
    if args.holdout:
        trials=[(.95,80),(1.25,136)]
    with mp.get_context('fork').Pool(args.workers) as pool:
        for path in args.models:
            result=measure(path,pool,trials)
            suffix = '_holdout' if args.holdout else '_stress' if args.stress else '_line'
            out=path.parent/'validation'/(path.stem+suffix+'.json')
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(result,indent=2,allow_nan=False))
