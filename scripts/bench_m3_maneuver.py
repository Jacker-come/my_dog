"""Sensor-mode MuJoCo benchmark. Measure drift and stopping relative to body yaw."""
import sys
from pathlib import Path
import numpy as np
import torch
from check_m3_motion import flat_bench, Actor, Controller, State

def test(actor, scene, command):
    c = Controller(scene,actor)
    c.request("z")
    for _ in range(1200): c.step()
    assert c.state == State.STAND
    c.request("c")
    for _ in range(300): c.step()
    assert c.state == State.RL
    rows=[]
    for i in range(2400):
        c.step(command if i<1600 else (0,0,0))
        w,x,y,z=scene.data.qpos[3:7]
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        rows.append([*scene.data.qpos[:2],yaw])
        if c.state != State.RL:
            return f"{c.state.name} t={i/400:.3f}s"
    r=np.asarray(rows)
    heading=np.unwrap(r[:,2])
    turn=(heading[1599]-heading[400])/3
    drift=np.linalg.norm(r[1599,:2]-r[0,:2])
    stop=r[1599:,:2]-r[1599,:2]
    h=heading[1599]
    forward=stop@np.array([np.cos(h),np.sin(h)])
    distance=np.linalg.norm(stop,axis=1)
    path=np.linalg.norm(np.diff(stop,axis=0),axis=1).sum()
    return (f"yaw={turn:+.3f} rad/s travel={drift*100:.1f} cm "
            f"stop_peak={distance.max()*100:.1f} cm stop_forward={forward[-1]*100:+.1f} cm "
            f"extra_path={(path-distance[-1])*100:.1f} cm")

if __name__=="__main__":
    torch.set_num_threads(1)
    scene=flat_bench()
    for path in sys.argv[1:]:
        actor=Actor(Path(path))
        print(path,flush=True)
        for name,cmd in [('left',(0,0,.6)),('right',(0,0,-.6)),('forward',(.3,0,0)),
                         ('reverse',(-.3,0,0)),('strafeL',(0,.3,0)),('strafeR',(0,-.3,0))]:
            print(name,test(actor,scene,cmd),flush=True)
