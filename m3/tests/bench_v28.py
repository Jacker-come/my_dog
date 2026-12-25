"""Independent MuJoCo: score true tyre clearance, not estimated contact."""
import sys
from pathlib import Path
import numpy as np
import torch
from bench_crest import Actor, State, flat_bench, start


def check(actor, cmd, friction=1.1):
    s = flat_bench()
    s.model.geom_friction[s.wheels,0] = friction
    c = start(s, actor)
    rows, gap, airborne = [], [], []
    for i in range(2000):
        c.step(cmd)
        if c.state != State.RL:
            raise RuntimeError((cmd,friction,i,c.state))
        if i < 600:
            continue
        mat = s.data.geom_xmat[s.wheels].reshape(4,3,3)
        az = abs(mat[:,2,2]).clip(0,1)
        radius,width = s.model.geom_size[s.wheels,:2].T
        clear = s.heights - radius*np.sqrt(1-az**2)-width*az
        loaded = s.contacts()[0]
        gap.append(clear)
        airborne.append((~loaded)&(loaded.sum()>=2))
        R = s.data.body('base').xmat.reshape(3,3)
        rows.append([*(R.T@s.speed[:3])[:2],(R@s.gyro)[2],np.arcsin(R[2,1]),*s.data.qpos[:2],*c.target])
    data = np.array(rows)
    gap,airborne = np.array(gap),np.array(airborne)
    counts = []
    for j in range(4):
        edges = np.diff(airborne[:,j].astype(int))
        counts.append(sum(24<=len(ids)<=136 and gap[ids,j].max()>=.030
                          for ids in np.split(np.arange(len(edges)+1),np.where(edges!=0)[0]+1)
                          if airborne[ids[0],j] and ids[0]>0 and ids[-1]<len(edges)))
    f = np.fft.rfftfreq(len(data),1/400)
    power = abs(np.fft.rfft(data[:,6:]-data[:,6:].mean(0),axis=0)/len(data))**2
    hf = (2*power[(f>=20)&(f<=30)].sum(0).mean())**.5
    print('mu',friction,'cmd',cmd,'mean vx vy yaw',data[:,:3].mean(0).round(3),
          'peak mm',np.round(gap.max(0)*1000).astype(int),'air cycles',list(map(int,counts)),
          'roll rms deg',round(float(np.degrees(np.mean(data[:,3]**2)**.5)),2),
          '20-30Hz rad',round(float(hf),5),flush=True)


    return dict(velocity=data[:,:3].mean(0).tolist(),clearance_mm=(gap.max(0)*1000).tolist(),
                cycles=list(map(int,counts)),hf_rad=float(hf))

if __name__=='__main__':
    torch.set_num_threads(1)
    for path in sys.argv[1:]:
        actor = Actor(Path(path))
        print(path, actor.profile,flush=True)
        for cmd in [(0,0,.6),(0,0,-.6),(0,.3,0),(0,-.3,0),(.3,0,0),(-.3,0,0)]:
            check(actor,cmd)
        for mu in (.55,1.45):
            for yaw in (.6,-.6):
                check(actor,(0,0,yaw),mu)
