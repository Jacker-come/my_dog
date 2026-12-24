"""Measure rear knee axis height and speed during sustained reverse in MuJoCo."""
import sys
from pathlib import Path
import torch
import numpy as np
from bench_m3_crest import Actor, flat_bench, start, State

def trial(actor, speed, lead):
    s = flat_bench()
    c = start(s, actor)
    for _ in range(1200 if lead else 400):
        c.step((lead,0,0))
    rows=[]
    for i in range(2400):
        c.step((speed,0,0))
        if c.state != State.RL:
            raise RuntimeError((i,c.state))
        rot = s.data.body('base').xmat.reshape(3,3)
        rows.append([*(s.speed[:3] @ rot)[:2],s.data.qpos[2],
                     *(s.data.joint(side+'_calf_joint').xanchor[2] for side in ('RL','RR')),
                     min(s.q[8]-s.bounds[8,0],s.bounds[8,1]-s.q[8],
                         s.q[11]-s.bounds[11,0],s.bounds[11,1]-s.q[11])])
    a=np.array(rows)
    for _ in range(800):
        c.step()
    assert c.state == State.RL
    print('lead,reverse',lead,speed,'last second vx vy z kneeL kneeR margin_rad',
          a[-400:].mean(0).round(4),'min z kneeL kneeR margin_rad',a[:,2:].min(0).round(4),
          'stop speed',round(np.linalg.norm(s.speed[:2]),4),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    for p in sys.argv[1:]:
        print(p,flush=True)
        actor=Actor(Path(p))
        for speed,lead in [(-.3,0),(-.3,.3),(-.2,0),(-.1,0)]:
            trial(actor,speed,lead)
