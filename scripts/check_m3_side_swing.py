"""Deterministic left/right tests for the flat-ground side-step reward."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from m3.proprio import StepCredit

def check(sign, leg):
    # pure, forward, backward, detour returning to line, reverse direction,
    # old rules outside flat terrain, and a small allowable fore-aft error.
    xyz=torch.zeros(7,4,3)
    cmd=torch.zeros(7,3)
    cmd[:,1]=sign*.3
    ground=torch.ones(7,4,dtype=torch.bool)
    mask=torch.ones(7,dtype=torch.bool)
    mask[5]=False
    state=StepCredit(xyz)
    def update():
        return state.update(xyz,ground,cmd,torch.zeros_like(mask),.02,.08,mask)
    update()
    ground[:,leg]=False
    update()
    xyz[:,leg,2]=.04
    xyz[:,leg,0]=torch.tensor([0.,.1,-.1,.09,0.,.1,.01])
    xyz[:,leg,1]=.04*sign
    xyz[4,leg,1]*=-1
    for _ in range(5): update()
    assert state.side_cost[1] == state.side_cost[2] > state.side_cost[0]
    assert state.side_quality[0] > state.side_quality[1]
    xyz[3,leg,0]=0.
    xyz[:,leg,2]=0.
    ground[:]=True
    torch.testing.assert_close(update(),torch.tensor([.25,0.,0.,0.,0.,.25,.25]))
    cmd.neg_()
    assert not update().any()
    assert not state.peak_x.any()

if __name__=='__main__':
    for side in (-1,1):
        for leg in range(4):
            check(side,leg)
    print("PASS both directions, all legs, diagonal and detour rejection, mask and reset")
