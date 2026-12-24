"""Regression tests for V14 isolated motion rewards and replay phase."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from types import SimpleNamespace
import numpy as np
from m3.maneuver import ManeuverScore, TURN, TASK
from m3.proprio import StepCredit
from deploy.policy import Actor
from deploy.history import History

def check(path):
    xy = torch.zeros(4,2)
    stick = torch.zeros(4,3)
    stick[:2,2] = torch.tensor([.12,-.12])
    reset = torch.zeros(4,dtype=torch.bool)
    score = ManeuverScore(xy)
    score.update(xy,stick,~reset,.02)
    xy[:,0] = torch.tensor([.11,-.11,.055,0])
    for _ in range(20):
        score.update(xy,stick,reset,.02)
    assert score.pivot[0] == score.pivot[1] > 0 and score.brake[2] > 0
    xy[2,0] = 0
    score.update(xy,stick,reset,.02)
    assert score.brake[2] > score.brake[3] == 0
    stick[0,2] *= -1
    score.update(xy,stick,reset,.02)
    assert score.pivot[0] == 0 and score.pivot[1] > 0
    score.update(xy,stick,~reset,.02)
    assert not (score.pivot + score.brake).any()

    # A radial lift, a wrong-way step and a drag must not earn pivot credit.
    pos = torch.tensor([[[.25,0.,-.24]]*4]*4)
    credit = StepCredit(pos)
    contact = torch.ones(4,4,dtype=torch.bool)
    stick[:,2] = .12
    def step():
        return credit.update(pos,contact,stick,reset,.02,TURN)
    step()
    contact[:3,0] = False
    step()
    pos[:3,0,2] += .03
    for _ in range(5): step()
    pos[:,0,:2] += torch.tensor([[0.,.03],[.03,.013],[0.,-.03],[0.,.03]])
    pos[:3,0,2] -= .03
    contact[:] = True
    torch.testing.assert_close(step(),torch.tensor([.25,0.,0.,0.]))

    actor=Actor(path)
    assert actor.task == TASK and actor.turn_threshold == TURN
    state=SimpleNamespace(contacts=lambda:(np.ones(4),False),air=np.zeros(4),
        q=np.zeros(12),dq=np.zeros(16),gyro=np.zeros(3),gravity=np.array([0.,0.,-1.]))
    for history,yaw,on in [(History(),.12,False),(History(TURN),.12,True),
                           (History(TURN),-.12,True),(History(TURN),.03,False)]:
        x=history.observe(state,np.array([0.,0.,yaw]),np.zeros(16))
        assert bool(np.linalg.norm(x[0,-2:])>.5)==on
    print("PASS stop, rebound, pivot, reset, step direction, V13/V14 phase")
if __name__=="__main__": check(sys.argv[1])
