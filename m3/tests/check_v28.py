"""Synthetic acceptance tests for the V28 training signal and observation filter."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from m3.rl.versions.precision_v28 import Stride
from m3.runtime.deploy.sensor_filter import PROFILE, PolicyVelocity


def test_steps():
    # valid left, right, side; then scrape, shallow, too short, wrong way,
    # flight, unload only, change of direction and environment reset.
    n=11
    xy=torch.tensor([[[.25,.20],[.25,-.20],[-.25,.2],[-.25,-.2]]]).repeat(n,1,1)
    mode=torch.full((n,),3.)
    mode[1],mode[2]=-3.,2.
    reset=torch.zeros(n,dtype=torch.bool)
    st=Stride(xy)
    contact=torch.ones((n,4),dtype=torch.bool)
    gap=torch.zeros(n,4)
    st.advance(xy,gap,contact,contact,mode,reset,.02)
    for i in range(4):
        hit=contact.clone()
        hit[:,0]=False
        hit[3,0]=hit[8,0]=True
        hit[7]=False
        hit[5,0]=i<2
        loaded=hit.clone()
        loaded[8,0]=False
        gap[:,0]=.043
        gap[4,0]=.01
        if i==2:
            mode[9]=-3.
            reset[10]=True
        st.advance(xy,gap,hit,loaded,mode,reset,.02)
    reset.zero_()
    xy[:,0]+=torch.tensor([-.03,.04])
    xy[[1,6],0]+=torch.tensor([.06,-.08])
    xy[2,0,0]=.25
    scores=st.advance(xy,gap*0,contact,contact,mode,reset,.02)
    assert scores.tolist()==[.25]*3+[0.]*8,scores
    for _ in range(44):
        scores=st.advance(xy,gap*0,contact,contact,mode,reset,.02)
    assert not scores.any()
    print('PASS directed left/right/side, scrape, low/short/wrong step, flight, unload, change, reset, expiry')


def test_filter():
    f=PolicyVelocity(PROFILE,.0025)
    raw=PolicyVelocity('raw',.0025)
    samples=[]
    for t in range(400):
        dq=np.full(16,np.cos(2*np.pi*25*t/400))
        original=dq.copy()
        f.update(dq)
        raw.update(dq)
        assert raw.value is None and np.array_equal(dq,original)
        samples.append(f.value.copy())
    ratio=np.std(samples[80:],axis=0)*np.sqrt(2)
    assert .50<ratio[0]<.53 and .61<ratio[-1]<.64
    print('PASS 25Hz input gain leg/wheel',ratio[[0,-1]].round(3))


if __name__=='__main__':
    test_steps()
    test_filter()
