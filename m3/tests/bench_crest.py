"""Repeatable race-course landing and straight-line checks, simulation only."""
import sys
from pathlib import Path
import numpy as np
import torch
from check_motion import flat_bench, Actor, Controller, State, Scene

def start(s,a):
    c=Controller(s,a)
    c.request('z')
    for _ in range(1200): c.step()
    assert c.state==State.STAND
    c.request('c')
    for _ in range(300): c.step()
    assert c.state==State.RL
    return c

def stairs(s,a):
    c=start(s,a)
    stop=None
    peak=0.
    for i in range(6000):
        c.step((.3,0,0) if stop is None else (0,0,0))
        if i%8: continue
        wx=-s.data.geom_xpos[s.wheels,0]
        y=-1.9-s.data.qpos[1]
        rot=s.data.body('base').xmat.reshape(3,3)
        yaw=np.degrees(np.arctan2(-rot[1,0],-rot[0,0]))
        peak=max(peak,abs(y))
        if stop is None and wx[2:].min()>4.41 and s.heights[2:].min()>.41:
            stop=i
            print('release',round(i/400,2),'left cm',round(100*y,1),'yaw deg',round(yaw,1),'front margin cm',round((5.19-max(wx[:2]))*100,1),flush=True)
        if c.state!=State.RL or (stop is not None and i-stop>=800): break
    print('end',c.state.name,'reached',stop is not None,'max side cm',round(peak*100,1),'left cm',round(100*y,1),'yaw deg',round(yaw,1),'wheel x',wx.round(2),'bottom z',(s.heights-.07).round(2),flush=True)

    return dict(passed=bool(stop is not None and i-stop>=800 and c.state==State.RL),
                peak_side_m=float(peak))

def straight(s,a):
    c=start(s,a)
    for vx in [.3,-.3]:
        rows=[]
        for i in range(1600):
            c.step((vx,0,0))
            if i>=800 and i%8==0:
                p=(s.data.geom_xpos[s.wheels]-s.data.qpos[:3])@s.data.body('base').xmat.reshape(3,3)
                rows.append([p[0,0]-p[1,0],p[2,0]-p[3,0],p[0,1]-p[2,1],p[1,1]-p[3,1]])
        print(vx,c.state.name,'mean abs mm axle dx F/R, track dy L/R',np.round(np.abs(rows).mean(0)*1000,1),flush=True)
        for _ in range(800): c.step()

if __name__=='__main__':
    torch.set_num_threads(1)
    s=Scene(True)
    flat=flat_bench()
    for path in sys.argv[1:]:
        a=Actor(Path(path))
        print(path,flush=True)
        stairs(s,a)
        straight(flat,a)
