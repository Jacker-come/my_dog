"""Offline comparison of trace data. Widths are body-frame FK, not ground truth."""
from pathlib import Path
import argparse
import sys
import numpy as np
import mujoco as mj
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deploy.kinematics import Kinematics
from deploy.model_config import DEFAULT, TO_MOTOR, JOINTS, ACTION_NAMES, LEG_ACTION_SCALE

def positions(kin,q):
    d=kin.data
    d.qpos[:7]=[0,0,0,1,0,0,0]
    xyz=np.empty((len(q),4,3))
    for i,row in enumerate(q):
        d.qpos[kin.qi[:12]]=row
        mj.mj_fwdPosition(kin.model,d)
        xyz[i]=d.geom_xpos[kin.ids]*1000
    return xyz

def load(path):
    if path.suffix=='.csv':
        a=np.loadtxt(path,delimiter=',',skiprows=1,ndmin=2)
        return dict(cmd=a[:,9:12],proposed=a[:,12:24],q=a[:,24:36])
    with np.load(path,allow_pickle=False) as data:
        if tuple(data['joint_names'])!=tuple(JOINTS) or tuple(data['action_names'])!=tuple(ACTION_NAMES):
            raise ValueError('incompatible joint mapping')
        b=dict(data)
    b['raw_goal']=DEFAULT+LEG_ACTION_SCALE*b['actor'][:,TO_MOTOR[:12]]
    return b

def directions(cmd):
    for i,directions in enumerate((('forward','reverse'),('left','right'),('turn_left','turn_right'))):
        for sign,name in zip((1,-1),directions):
            yield name,(cmd[:,i]*sign>.15)&(np.max(abs(np.delete(cmd,i,axis=1)),axis=1)<.04)
    yield 'idle',abs(cmd).max(1)<.001

def summarize(path,kin):
    b=load(path)
    print(path.name)
    xyz={k:positions(kin,b[k]) for k in ('raw_goal','target_before_ema','filtered','proposed','q') if k in b}
    groups={}
    for name,m in directions(b['cmd']):
        if m.sum()<5: continue
        print(name,'samples',m.sum())
        for k,p in xyz.items():
            y=p[m,:,1]
            spread=np.ptp(np.percentile(y,[5,95],axis=0),axis=0)
            dims=np.column_stack((y[:,0]-y[:,1],y[:,2]-y[:,3],y[:,2],y[:,3],p[m,2,0],p[m,3,0]))
            print(k,'median mm front/rear width, rear L/R y, rear L/R x',np.median(dims,0).round(1),
                  'lateral range mm',spread.round(1))
        if name=='forward':
            # Compare consecutive portions of each straight run separately.
            idx=np.flatnonzero(m)
            for run in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1):
                if len(run)<10: continue
                n=len(run)//5
                for key,xyz_mm in xyz.items():
                    rear=xyz_mm[run,2:,:2]
                    change=np.median(rear[-n:],0)-np.median(rear[:n],0)
                    print('forward frames',run[0],run[-1],key,
                          'inward mm L/R (+ toward center)',(change[:,1]*[-1,1]).round(1),
                          'forward mm L/R',change[:,0].round(1))
        if 'obs' in b:
            print('touch fraction',b['touch'][m].mean(0).round(3),'air max ms',
                  (b['air_s'][m].max(0)*1000).round(1),'support fraction',b['support'][m].mean(0).round(3),
                  'phase active',np.mean(np.linalg.norm(b['phase'][m],axis=1)>.5).round(2))
            groups[name]=b['obs'][m]
    return groups

def compare(real,ref):
    # The five samples of each signal are contiguous; compare each channel.
    keys=['gyro','gravity','command','leg_pos','leg_vel','wheel_vel','last_action','contact','air','phase']
    sizes=[3,3,3,12,12,4,16,4,4,2]
    for name in real.keys() & ref.keys():
        x,y=real[name],ref[name]
        delta=abs(x.mean(0)-y.mean(0))
        start=0
        print(name,'observation mean differences by term (largest coordinate)')
        for key,size in zip(keys,sizes):
            end=start+5*size
            i=start+delta[start:end].argmax()
            print(key,int(i),round(float(delta[i]),5))
            start=end
        assert start==315

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--reference',type=Path)
    args=p.parse_args()
    kin=Kinematics()
    ref=summarize(args.reference,kin) if args.reference else {}
    for path in args.files: compare(summarize(path,kin),ref)
