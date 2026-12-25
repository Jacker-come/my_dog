"""The posture cost should preserve lateral and tangential swing freedom."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from m3.rl.versions.precision_v29 import geometry, nominal_wheel_xy


def test_geometry():
    gravity = torch.tensor([[0.,0.,-1.]]).repeat(7,1)
    gravity[1,0] = .17
    gravity[2,1] = -.17
    xy = nominal_wheel_xy(gravity).repeat(7,1,1)
    xy[3,0,1] += .075
    xy[4,0,0] += .17
    radial = torch.nn.functional.normalize(xy[5,0],dim=0)
    xy[5,0] += .08*torch.stack((-radial[1],radial[0]))
    xy[6,0] += .08*radial
    tilt,cost,_ = geometry(gravity,xy,torch.arange(7)<5)
    assert tilt[0]==0 and tilt[1]>0 and tilt[2]>0
    assert cost[0]==cost[3]==cost[5]==0
    assert cost[4]>0 and cost[6]>0


if __name__ == '__main__':
    test_geometry()
    print('PASS pitch, roll, lateral and tangential swing, excessive reach')
