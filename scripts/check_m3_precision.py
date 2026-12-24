"""V16 reference-frame, episode reset and replay parking tests."""
import sys
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco
import numpy as np
import torch
from deploy.kinematics import Kinematics
from m3.park import ProprioPark
from m3.precision import Reference


def check():
    env = SimpleNamespace(device='cpu', step_dt=.02, num_envs=2,
                          episode_length_buf=torch.zeros(2))
    gate = ProprioPark(env)
    kin = Kinematics()
    rng = np.random.default_rng(3)
    for _ in range(20):
        q = gate.nominal.numpy()+rng.normal(0,.25,(4,3))
        g = rng.normal(size=3)
        g /= np.linalg.norm(g)
        kin.data.qpos[kin.qi[:12]] = q.ravel()
        mujoco.mj_fwdPosition(kin.model,kin.data)
        actual = np.ptp(kin.data.xpos[[kin.model.body(n+'_foot').id for n in ('FL','FR','RL','RR')]]@g)
        fk = gate.height_spread(torch.tensor(q[None]), torch.tensor(g[None]))
        np.testing.assert_allclose(fk.item(),actual,atol=1e-6)
    obs = torch.zeros(2,315)
    obs[:,29] = -1.
    obs[1,95] = .85
    action = torch.ones(2,16)
    for _ in range(60):
        out = gate.apply(obs,action)
        env.episode_length_buf += 1
    assert out[0].sum()==0 and out[1].sum()==16
    obs[:,43] = .3
    for _ in range(15): out = gate.apply(obs,action)
    torch.testing.assert_close(out,action)
    xy = torch.zeros(2,2)
    ref = Reference(xy)
    cmd = torch.tensor([[0.,.3,0.],[0.,-.3,0.]])
    yaw = torch.tensor([0.,torch.pi/2])
    reset = torch.zeros(2,dtype=torch.bool)
    def step():
        ref.update(cmd,xy,yaw,torch.zeros_like(cmd),reset,.02)
    step()
    xy[:] = torch.tensor([[.1, .8],[.8, .1]])
    step()
    torch.testing.assert_close(ref.forward,torch.full((2,),.1))
    cmd.zero_()
    step()
    assert (ref.released==2).all()
    reset[1]=True
    step()
    assert ref.released.tolist()==[2,0]
    print('PASS height FK, unlevel rejection, hold/release, cross-track, reset')


if __name__=='__main__':
    check()
