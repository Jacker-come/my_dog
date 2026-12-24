"""Regression checks for the V18 training-only losses (CPU, no simulator)."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from m3 import balance


def test_anchor():
    ext = object.__new__(balance.RetainManeuvers)
    ext.teacher = lambda x: x.new_zeros((len(x),16))
    ext.symmetry = NS(mirror_loss_coeff=.1,compute_loss=lambda *args: 0.)
    x = torch.zeros(4,315)
    x[:3,42:45] = torch.eye(3)*.3
    mean = torch.full((4,16),.1,requires_grad=True)
    loss = ext.compute_loss(NS(output_mean=mean),NS(observations={'actor':x}),4)
    loss.backward()
    assert (mean.grad.abs().sum(1)>0).tolist()==[False,True,True,False]


def test_front():
    state = NS(climbing=torch.ones(4,dtype=torch.bool), front_ready=torch.zeros(4,dtype=torch.bool),
               wheels=None, support=torch.ones(4,4,dtype=torch.bool))
    env = NS(stair_progress=state,step_dt=.02,episode_length_buf=torch.full((4,),10))
    pos = torch.zeros(4,4,3)
    pos[:,:2,0] = .23
    with patch.object(balance,'wheel_centers_body',return_value=pos):
        assert balance.front_stride(env).sum()==0
        pos[0,0,0] += .016
        pos[1:,1,0] += .016
        state.support[2,1]=False
        env.episode_length_buf[3]=1
        cost = balance.front_stride(env)
        assert cost[0]==cost[1]>0 and cost[2]==cost[3]==0
    state.split_time=torch.zeros(4,2,3)
    state.split_time[:,0,0]=torch.tensor([.15,.2,.3,.5])
    state.highest=torch.zeros(4,4)
    with patch.object(balance,'requested_command',return_value=torch.full((4,3),.3)):
        delay=balance.trailing_front(env)
        assert delay[0]==delay[1]==0 and 0<delay[2]<delay[3]


if __name__ == '__main__':
    test_anchor()
    test_front()
    print('PASS maneuver gradient mask, left/right symmetry, touchdown, reset and pair timing')
