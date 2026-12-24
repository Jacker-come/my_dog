"""Independent flat-ground regression for M3 body attitude and wheel alignment."""
import sys
from pathlib import Path
import numpy as np
import torch
from bench_m3_crest import start, flat_bench, Actor, State

def evaluate(actor, cmd, previous=None):
    s = flat_bench() if previous is None else previous[0]
    c = start(s, actor) if previous is None else previous[1]
    rows = []
    for i in range(1600):
        c.step(cmd)
        if c.state != State.RL:
            raise RuntimeError((cmd,i,c.state))
        if i%8:
            continue
        R = s.data.body('base').xmat.reshape(3,3)
        p = (s.data.geom_xpos[s.wheels]-s.data.qpos[:3])@R
        r,pitch = np.degrees([np.arctan2(R[2,1],R[2,2]),-np.arcsin(R[2,0])])
        rows.append([r,pitch,*(R.T@s.speed[:3])[:2],(R@s.gyro)[2],
                     *(1000*np.array([p[0,0]-p[1,0],p[2,0]-p[3,0],p[0,1]-p[2,1],p[1,1]-p[3,1]]))])
    a = np.array(rows)
    b = a[50:]
    print(cmd,'mean rp',b[:,:2].mean(0).round(2),'peak',abs(a[:,:2]).max(0).round(2),
          'velocity',b[:,2:5].mean(0).round(3),'alignment mm',abs(b[:,5:]).mean(0).round(1),flush=True)
    return s,c

if __name__ == '__main__':
    torch.set_num_threads(1)
    sequence = "--sequence" in sys.argv
    if sequence:
        sys.argv.remove("--sequence")
    for path in sys.argv[1:]:
        actor = Actor(Path(path))
        print(path,flush=True)
        previous = None
        cmds = [(0,0,.6),(0,0,-.6),(0,.3,0),(0,-.3,0)]
        if sequence:
            cmds = [cmds[2],cmds[0],cmds[3],cmds[1]]
        for cmd in cmds:
            previous = evaluate(actor,cmd,previous if sequence else None)
