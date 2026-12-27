"""Read-only consistency check. Never estimates or writes motor calibration."""
import argparse
from pathlib import Path
import sys

import numpy as np
import mujoco as mj

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from m3.runtime.deploy.kinematics import Kinematics
from m3.runtime.deploy.model_config import JOINTS


def bottoms(kin,q,g):
    d,m=kin.data,kin.model
    d.qpos[kin.qi[:12]]=q
    mj.mj_fwdPosition(m,d)
    up=-g/np.linalg.norm(g)
    axis=d.geom_xmat[kin.ids].reshape(4,3,3)[:,:,2]
    z=np.clip(abs(axis@up),0.,1.)
    radius,width=m.geom_size[kin.ids,:2].T
    return (d.geom_xpos[kin.ids]@up-radius*np.sqrt(1-z*z)-width*z)*1000


def analyze(file):
    with np.load(file,allow_pickle=False) as d:
        assert list(d['joint_names'])==list(JOINTS)
        q,g,cmd=d['q'],d['gravity'],d['cmd']
        quiet=(np.linalg.norm(d['gyro'],axis=1)<.12)&(abs(d['dq'][:,:12]).max(1)<.5)
        support=d['support'].all(1)
        before=d['await_motion'].ravel()>0
    kin=Kinematics()
    shift=np.zeros(12)
    shift[::3]=[.13,-.12,-.21,.22]
    axes=cmd[np.arange(len(cmd)),np.argmax(abs(cmd),axis=1)]
    direction=np.where(abs(axes)>.24,np.sign(axes)*(1+np.argmax(abs(cmd),axis=1)),0)
    print(file.name,'frames, nominal and hypothetical offset spreads in mm')
    for name,subset in [('stand',before),('idle',~before&(abs(cmd).max(1)<.01)),
                       *((str(i),direction==i) for i in [1,-1,2,-2,3,-3])]:
        ids=np.flatnonzero(quiet & support & subset)
        if not len(ids):continue
        x=np.array([[bottoms(kin,q[i]-a*shift,g[i]) for i in ids] for a in (0,.5,1.)])
        print(name,len(ids),np.median(np.ptp(x,axis=2),axis=1).round(1),
              'hip rad',np.median(q[ids,::3],axis=0).round(3))



def compare_rear(file):
    """Compare conventions offline. No command output or calibration changes."""
    kin = Kinematics()
    print(file.name)
    if file.suffix == ".csv":
        rows = np.genfromtxt(file, delimiter=",", names=True)
        rows = np.atleast_1d(rows)
        q = np.column_stack([rows[n + "_actual_rad"] for n in JOINTS[:12]])
        print("initial front/rear wheel centre spacing, bottom spread (level body), mm")
        for sign in (1, -1):
            pose = q[0].copy()
            pose[[6, 9]] *= sign
            h = bottoms(kin, pose, np.array([0., 0., -1.]))
            y = kin.data.geom_xpos[kin.ids, 1] * 1000
            print(sign, np.round([y[0]-y[1], y[2]-y[3], np.ptp(h)], 1),
                  "measured gravity_z", round(rows["gravity_z"][0], 5))
        return
    with np.load(file, allow_pickle=False) as d:
        if list(d["joint_names"]) != list(JOINTS):
            raise ValueError("Unexpected joint order")
        mask = ((np.linalg.norm(d["gyro"], axis=1) < .12)
                & (np.max(abs(d["dq"][:, :12]), axis=1) < .5)
                & d["support"].all(axis=1))
        q, g = d["q"][mask], d["gravity"][mask]
    if len(q) < 2:
        raise ValueError("Too few quiet frames")
    print(len(q), "quiet frames, rear signs, median/p90 spread, mean wheel residual SD (mm)")
    for left, right in ((1,1),(-1,1),(1,-1),(-1,-1)):
        poses = q.copy()
        poses[:, [6, 9]] *= [left, right]
        h = np.array([bottoms(kin, pose, gravity) for pose, gravity in zip(poses, g)])
        residual = h - h.mean(axis=1, keepdims=True)
        print(left, right, np.percentile(np.ptp(h, axis=1), [50,90]).round(2),
              round(float(residual.std(axis=0).mean()), 2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files',type=Path,nargs='+')
    parser.add_argument("--compare-rear", action="store_true",
                        help="Compare rear hip signs on gait NPZ or rise CSV")
    args = parser.parse_args()
    for f in args.files:
        (compare_rear if args.compare_rear else analyze)(f)
