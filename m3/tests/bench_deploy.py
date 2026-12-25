"""Closed-loop sensor simulation with the deployment controller. No device I/O."""
import sys
from pathlib import Path
from check_motion import flat_bench, Controller, State, Actor, np, torch

def bench(path):
    actor = Actor(path)
    scene = flat_bench()
    print(path, actor.task, actor.turn_threshold, flush=True)
    for axis in (0,2,1):
        for sign in (1,-1):
            c = Controller(scene,actor)
            c.request('z')
            for _ in range(1200):
                c.step()
            assert c.state == State.STAND
            c.request('c')
            for _ in range(300):
                c.step()
            cmd = np.zeros(3)
            cmd[axis] = sign*(.6 if axis==2 else .3)
            samples = []
            for i in range(2400):
                d = scene.data
                samples.append(np.r_[d.qpos[:3],d.xmat[scene.model.body('base').id,8],d.qvel[5]])
                c.step(cmd if i<1600 else (0.,0.,0.))
                if c.state != State.RL:
                    raise RuntimeError((axis, sign, i, c.state))
            a = np.array(samples)
            z = a[:,2]*1000
            print('xyz'[axis],sign,'stand/rise/drop_mm',np.round([z[0],z[:800].max()-z[0],
                z[1200:1600].mean()-z[1600:].min()],1),'tilt_deg',
                round(np.degrees(np.arccos(a[800:1600,3].clip(-1,1))).mean(),2),
                'xy_cm',((a[1600,:2]-a[0,:2])*100).round(1),'yaw_rad_s',
                round(a[800:1600,4].mean(),3),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    for arg in sys.argv[1:]:
        bench(Path(arg))
