"""Prepare signed simulated encoder fixtures for Jetson. Never opens devices."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from m3.runtime.deploy.controller import Controller, State
from m3.runtime.deploy.policy import Actor
from m3.runtime.deploy.scene import Scene, JOINTS, ACTION_NAMES, DEFAULT, DT, SUBSTEPS
from m3.spec.constants import STEP_PERIOD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())["m3"]
    names = [cfg["joint_names"][i] for i in cfg["joint_mapping"]]
    signs = np.asarray(cfg["joint_direction_sign"])
    assert len(names)==16 and set(names)==set(JOINTS) and np.all(abs(signs)==1)
    assert cfg["wheel_indices"]==[i for i,n in enumerate(names) if "foot" in n]
    rows = [dict(slot=i, name=n, sign=int(signs[i]), observation=JOINTS.index(n),
                 action=ACTION_NAMES.index(n), **cfg[n]) for i,n in enumerate(names)]
    assert len({(r["serial_port"],r["can_id"]) for r in rows})==16
    actor = Actor(args.checkpoint)
    contract = dict(velocity_profile=actor.profile, checkpoint=args.checkpoint.name, motors=rows, default=DEFAULT.tolist(),
                    period=STEP_PERIOD, turn_threshold=actor.turn_threshold, dt=DT*SUBSTEPS)
    if "profile" in cfg:
        contract["profile"] = cfg["profile"]
    dest = args.dest
    dest.mkdir(exist_ok=True,parents=True)
    (dest/"mapping.json").write_text(json.dumps(contract,indent=2) + "\n")
    shutil.copyfile(ROOT/"m3/runtime/deploy/jetson/verify_offline.py",dest/"verify_offline.py")
    torch.set_num_threads(1)
    sim = Scene(True)
    records = []
    indices = [JOINTS.index(n) for n in names]

    def capture(obs):
        state = sim.state
        action = actor(obs)
        # Emulate raw drive sign before the existing driver normalizes it.
        records.append(np.r_[state.previous.position[indices]*signs, (state.dq if ctrl.history.velocity.value is None else ctrl.history.velocity.value)[indices]*signs,
            state.gyro, state.gravity, ctrl.command, ctrl.last, state.contacts()[0], state.air,
            ctrl.history.tick-1, obs.numpy()[0], action.numpy()[0]])
        return action

    capture.turn_threshold = actor.turn_threshold
    capture.lateral_handover = actor.lateral_handover
    capture.profile = actor.profile
    capture.task = actor.task
    ctrl = Controller(sim, capture)
    for spawn, commands in [(1,[(5.8,(.3,0,0)),(2,(0,0,0))]),
                            (2,[(3,(.3,0,0)),(1,(0,0,0))]),
                            (3,[(.7,v) for v in [(0,.3,0),(0,-.3,0),(0,0,.6),(0,0,-.6),(-.3,0,0),(0,0,0)]])]:
        ctrl.reset(spawn)
        ctrl.request("z")
        for _ in range(round(3/DT)):
            ctrl.step()
        assert ctrl.state == State.STAND
        ctrl.request("c")
        for duration, cmd in [(.75,(0,0,0)),*commands]:
            for _ in range(round(duration/DT)):
                ctrl.step(cmd)
        print(spawn,ctrl.state,len(records),flush=True)
    assert np.isfinite(records).all()
    np.save(dest/"simulation.npy",np.array(records),allow_pickle=False)


if __name__ == "__main__":
    main()
