"""Check V33 first handover, geometry and observation contract without hardware."""
from pathlib import Path
import sys
import numpy as np
import torch
from bench_crest import Actor, flat_bench, start
from m3.rl.versions.precision_v33 import StartTeacher, SIDE, recipe
from m3.runtime.deploy.model_config import TO_POLICY, DEFAULT, LEG_ACTION_SCALE


def check(path):
    net = Actor(path)
    spec = recipe()
    assert spec.lateral_handover == net.lateral_handover == .55
    teacher = StartTeacher(None, path, "cpu", None)
    for cmd, expected in [((0,.3,0), .55), ((0,-.3,0), .55), ((.3,0,0), 1.), ((0,0,.6), 1.)]:
        scene = flat_bench()
        ctrl = start(scene, net)
        for _ in range(100):
            ctrl.step(cmd)
        assert not ctrl.await_motion and ctrl.duration == expected
        for _ in range(200):
            ctrl.step((0,.3,0))
        assert ctrl.duration == expected
        data = scene.data
        base = data.body("base")
        wheel = (data.geom_xpos[scene.wheels]-base.xpos) @ base.xmat.reshape(3,3)
        from m3.spec.constants import LEG_JOINTS
        q = np.array([data.joint(n).qpos[0] for n in LEG_JOINTS])
        act = ((q-DEFAULT)/LEG_ACTION_SCALE)[TO_POLICY[:12]]
        predicted = teacher.fore_aft(torch.tensor(act[None])).numpy()[0]
        np.testing.assert_allclose(predicted, wheel[[0,1,3,2],0]-.25327*np.array([1,1,-1,-1]), atol=.002)
    assert list(range(315))[SIDE] == [31,34,37,40,43]
    print("PASS V33 lateral transfer, duration latch and per-leg geometry")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
