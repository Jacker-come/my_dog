"""Generate deterministic reference streams for full offline V12 pipeline testing."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from m3.runtime.deploy.scene import Scene, DT
from m3.runtime.deploy.controller import Controller, State
from m3.runtime.deploy.policy import Actor


def capture(net, sim, cfg, spawn, plan, dest):
    motors = cfg['motors']
    indices = [m['observation'] for m in motors]
    signs = np.array([m['sign'] for m in motors])
    frames, outputs, inferences = [], [], []

    def record():
        f = sim.state.previous
        frames.append(np.r_[len(frames)*DT, f.position[indices]*signs, f.dq[indices]*signs,
                            f.torque[indices]*signs, f.quat, f.gyro, f.accel])

    def predict(obs):
        y = net(obs)
        inferences.append(np.r_[len(frames)-1, obs.numpy()[0], y.numpy()[0]])
        return y

    reset, step = sim.reset, sim.step

    def start(*args):
        reset(*args)
        record()

    def advance(*args):
        step(*args)
        record()

    sim.reset, sim.step = start, advance
    predict.profile = net.profile
    predict.task = net.task
    predict.turn_threshold = net.turn_threshold
    predict.lateral_handover = net.lateral_handover
    ctrl = Controller(sim, predict, spawn)
    for key, duration, cmd in plan:
        if key:
            ctrl.request(key)
        for i in range(round(duration/DT)):
            ctrl.step(cmd)
            outputs.append(np.r_[ord(key) if key and not i else 0, cmd, ctrl.state.value,
                                 ctrl.target, ctrl.wheel, sim.state.contacts()[0], sim.state.speed])
    sim.reset, sim.step = reset, step
    np.savez_compressed(dest, raw=frames, trace=outputs, predictions=inferences)
    print(dest.name, len(frames), len(inferences), ctrl.state.name, flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("offline", type=Path)
    parser.add_argument("dest", type=Path)
    args=parser.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((args.offline/'mapping.json').read_text())
    torch.set_num_threads(1)
    net=Actor(args.checkpoint)
    sim=Scene(True)
    zero=(0.,0.,0.)
    start=[('z',3.,zero),('c',.75,zero)]
    plans={
        'flat': (1,[('',.8,(.3,0,0)),('',2,zero),('x',3.5,zero)]),
        'stairs': (1,[('',5.8,(.3,0,0)),('',2,zero)]),
        'ramp': (2,[('',3,(.3,0,0)),('',1,zero)]),
        'turn': (3,[('',.7,v) for v in [(0,.3,0),(0,-.3,0),(0,0,.6),(0,0,-.6),(-.3,0,0),zero]]+[('v',.25,zero)])}
    for name,(spawn,plan) in plans.items():
        capture(net,sim,cfg,spawn,start+plan,args.dest/(name+'.npz'))
