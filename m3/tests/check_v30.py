"""Unit checks for the weakest-wheel reward, including stale gait history."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from m3.rl.versions.precision_v28 import Stride
from m3.rl.versions.precision_v30 import weakest_lift


def test_weakest():
    s = Stride(torch.zeros(2,4,2))
    s.landed = torch.zeros_like(s.support)
    s.missed.fill_(.2)
    for i in range(4):
        s.air.zero_()
        s.peak.zero_()
        s.air[0,i] = s.air[1,0] = .08
        s.peak[0,i] = s.peak[1,0] = .04
        result = weakest_lift(s,.02)
        assert result[1]==0
    assert result[0]>.9
    s.air.zero_()
    s.missed.zero_()
    s.landed[0,0] = True
    assert weakest_lift(s,.02).max()==0
    assert s.recent_lift[0,0]>0 and s.recent_lift[0,1:].max()==0
    s.missed.fill_(.2)
    for _ in range(50):
        weakest_lift(s,.02)
    assert s.recent_lift.max()==0


if __name__=='__main__':
    test_weakest()
    print('PASS single-limb repetition, four lifts, reset, landing, expiry')
