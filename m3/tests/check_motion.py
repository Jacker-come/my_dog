"""Exercise M3 startup, held sticks, and release in closed-loop MuJoCo."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from m3.runtime.deploy.scene import Scene, DT
from m3.runtime.deploy.controller import Controller, State
from m3.runtime.deploy.motion import LEG_RATE, LEG_NM, WHEEL_NM, MAX_CMD
from m3.runtime.deploy.viewer import measured
from m3.runtime.deploy.policy import Actor
import numpy as np
import torch

class Bench(Scene):
    trace=None
    def step(self,q,w,k,d,wk):
        if self.trace is not None:
            tau=k*(q-self.q)-d*self.dq[:12]
            self.trace.append(np.r_[q,tau,wk*(w-self.dq[12:]),measured(self)])
        super().step(q,w,k,d,wk)

def flat_bench():
    import tempfile
    import xml.etree.ElementTree as ET
    import m3.runtime.deploy.scene as scene
    original=scene.RACE_MAP
    tree=ET.parse(original)
    world=tree.find('worldbody')
    # A sustained lateral trial from the race spawn reaches the edge at
    # y=-3 m. Extend only this temporary flat test fixture, keeping its top.
    floor = world.find("geom[@name='arena_floor']")
    floor.set("size", "20 20 " + floor.get("size").split()[2])
    for obj in list(world):
        if obj.tag in ('body','geom') and obj.get('name')!='arena_floor':
            world.remove(obj)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            scene.RACE_MAP=Path(tmp)/'flat.xml'
            tree.write(scene.RACE_MAP)
            return Bench(True)
        finally:
            scene.RACE_MAP=original

def run(path):
    torch.set_num_threads(1)
    a=Actor(path)
    s=flat_bench()
    for axis in range(3):
        for sign in [1,-1]:
            cmd=np.zeros(3)
            cmd[axis]=sign*(.6 if axis==2 else .3)
            s.trace=None
            c=Controller(s,a)
            c.request('z')
            for _ in range(1200): c.step()
            assert c.state==State.STAND
            c.request('c')
            for _ in range(300): c.step()
            assert c.state==State.RL
            s.trace=[]
            for _ in range(1200): c.step(cmd)
            assert np.isclose(c.command[axis],MAX_CMD[axis]*sign)
            speed=np.mean(np.asarray(s.trace)[-400:,28+axis])
            for _ in range(400): c.step()
            r=np.asarray(s.trace)
            rate=abs(np.diff(r[:,:12],axis=0)).max()/DT
            peak=abs(r[:,12:24]).max()
            wheel=abs(r[:,24:28]).max()
            print('xyz'[axis],sign,'last_second_mean',round(speed,4),'leg_Nm',round(peak,3),
                  'wheel_Nm',round(wheel,3),'target_rate',round(rate,3),c.state.name,flush=True)
            assert c.state==State.RL and speed*sign>0 and not c.command.any()
            assert rate<=LEG_RATE+1e-6 and peak<55 and wheel<10
            assert np.max(abs(s.data.qfrc_applied[s.vi])-s.limit)<=0

if __name__=='__main__':
    run(Path(sys.argv[1]))
