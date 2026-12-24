"""CPU checks: no contact dependence and no credit for passive sliding."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from deploy.policy import Actor
from m3.proprio import StepCredit

def check(path):
    policy=Actor(path)
    assert policy.mlp[0].weight[:,265:305].count_nonzero()==0
    x=torch.randn(64,315)
    y=x.clone()
    y[:,265:305]=torch.rand(64,40)*2
    with torch.no_grad():
        torch.testing.assert_close(policy(x),policy(y),rtol=0,atol=0)
    for axis in [1,2]:
        for sign in [-1,1]:
            pos=torch.tensor([[[.25,.21,-.24]]*4]*4)
            state=StepCredit(pos)
            ground=torch.ones(4,4,dtype=torch.bool)
            cmd=torch.zeros(4,3)
            cmd[:,axis]=sign*.30
            def step(reset=False):
                return state.update(pos,ground,cmd,torch.full((4,),reset),.02)
            step(True)
            ground[1:,0]=False
            step()  # contact breaks before the swing reaches its peak
            pos[1:,0,2]+=.035
            for _ in range(5): step()
            pos[2,0,1]+=sign*.05
            pos[3,0,1]-=sign*.05
            pos[1:,0,2]-=.035
            ground[:]=True
            torch.testing.assert_close(step(),torch.tensor([0.,0.,.25,0.]))
            assert not step(True).any()
    print('PASS contact invariance, lateral and yaw step direction, reset')
if __name__=='__main__': check(sys.argv[1])
