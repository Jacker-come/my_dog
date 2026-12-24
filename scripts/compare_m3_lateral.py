"""Read-only lateral tracking comparison for saved M3 RL traces."""
from pathlib import Path
import sys
import numpy as np
from check_m3_motion import flat_bench, Actor, Controller, State, torch, DT

def wheel_motion(kin, angles):
    # Lateral positions and heights in the body frame, excluding body rotation. Not ground clearance.
    import mujoco as mj
    from deploy.model_config import STEP_PERIOD
    d=kin.data
    d.qpos[:7]=[0,0,0,1,0,0,0]
    z=[]
    for row in angles:
        d.qpos[kin.qi[:12]]=row
        mj.mj_fwdPosition(kin.model,d)
        z.append(d.geom_xpos[kin.ids][:, [1,2]].T.ravel())
    z=np.array(z)*1000.
    t=np.arange(len(z))*DT
    phase=t*2*np.pi/STEP_PERIOD
    basis=np.column_stack((np.ones(len(t)),t,np.sin(phase),np.cos(phase)))
    fit=np.linalg.lstsq(basis,z,rcond=None)[0]
    return np.round(np.ptp(np.percentile(z,[5,95],axis=0),axis=0),1),np.round(2*np.linalg.norm(fit[2:],axis=0),1)

def summary(label, q, target, wheel, cmd):
    from deploy.kinematics import Kinematics
    if len(q)*DT>=1.28:
        kin=Kinematics()
        for key,angles in [('goal',target),('encoders',q)]:
            spread,cycle=wheel_motion(kin,angles)
            print(label,key,'body y then z spread and gait cycle peak-to-peak mm',spread,cycle)
    print(label, 'duration',len(q)*DT,'hip actual p95-p5 rad',np.round(np.ptp(np.percentile(q[:,::3],[5,95],axis=0),axis=0),3),
          'hip goal p95-p5 rad',np.round(np.ptp(np.percentile(target[:,::3],[5,95],axis=0),axis=0),3),
          'wheel mean rad/s',np.round(wheel.mean(0),2),'cmd',np.round(cmd.mean(0),3),flush=True)

def run(folder,ckpt):
    torch.set_num_threads(1)
    for f in sorted(folder.glob('rl*.csv')):
        a=np.loadtxt(f,delimiter=',',skiprows=1,ndmin=2)
        print(f.name,'yaw input and cmd peak',abs(a[:,[8,11]]).max(0))
        for sign in (1,-1):
            b=a[a[:,10]*sign>.295]
            if len(b)>40:
                summary(str(sign),b[:,24:36],b[:,12:24],b[:,48:52],b[:,9:12])
        print('end tilt deg',np.rad2deg(np.arccos(np.clip(-a[-1,86],-1,1))))
    s=flat_bench()
    actor=Actor(ckpt)
    for sign in (1,-1):
        c=Controller(s,actor)
        c.request('z')
        for _ in range(1200): c.step()
        c.request('c')
        for _ in range(300): c.step()
        rows=[]
        for _ in range(1040):
            c.step((0,.3*sign,0))
            assert c.state==State.RL
            if c.command[1]*sign>.295:
                rows.append(np.r_[s.q,c.target,s.dq[12:],c.command])
        b=np.asarray(rows)
        summary('sim '+str(sign),b[:,:12],b[:,12:24],b[:,24:28],b[:,28:31])

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
