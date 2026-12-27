"""Score physical twist commands on a flat closed-loop M3 model."""

import argparse
import multiprocessing as mp
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_crest import Actor, Scene, State, flat_bench, start

from m3.runtime.deploy.model_config import SUBSTEPS
from m3.runtime.deploy.motion import INPUT, MAX_CMD


def simulate(job):
    path, axis, speed, friction, lag, phase, collect = job
    net = Actor(path)
    s = Scene(True) if axis == 4 else flat_bench()
    c = start(s, net)
    for _ in range(phase):
        c.step()
    if axis != 4:
        s.model.dof_frictionloss[s.vi[:12]] = friction
    delay = deque([(c.target.copy(), c.wheel.copy()) for _ in range(lag)])
    sense = deque([s.state.previous] * lag)
    update, step = s.state.update, s.step

    def receive(frame, dt):
        sense.append(frame)
        update(sense.popleft(), dt)

    def send(q, w, *args):
        delay.append((q.copy(), w.copy()))
        step(*delay.popleft(), *args)

    s.state.update, s.step = receive, send
    target = np.zeros(3)
    target[(abs(axis) - 1) % 3] = np.sign(axis) * speed
    stick = target * INPUT / MAX_CMD
    if np.any(abs(target) > MAX_CMD):
        raise ValueError("Command exceeds physical range")
    features, actions, commands, rows = [], [], [], []

    def capture(layer, inputs, output):
        features.append(inputs[0][0].numpy().copy())
        actions.append(output[0].numpy().copy())
        commands.append(c.command.copy())

    observations = []
    if collect:
        net.register_forward_pre_hook(
            lambda _, x: observations.append(x[0][0].numpy().copy())
        )
        net.mlp[-1].register_forward_hook(capture)
    base = s.data.body("base")
    origin = base.xpos.copy()
    for i in range(4200 if axis == 4 else 2000):
        c.step(stick if i < 1680 or axis == 4 else np.zeros(3))
        if c.state != State.RL:
            raise RuntimeError((path, axis, i, c.state))
        if i == 599:
            np.testing.assert_allclose(c.command, target, atol=1e-6)
        if i % SUBSTEPS != SUBSTEPS - 1:
            continue
        R = base.xmat.reshape(3, 3)
        z = abs(s.data.geom_xmat[s.wheels, 8]).clip(0, 1)
        radius, width = s.model.geom_size[s.wheels, :2].T
        gap = s.heights - radius * np.sqrt(1 - z * z) - width * z
        rows.append(
            [
                *(R.T @ s.speed[:3])[:2],
                (R @ s.gyro)[2],
                np.degrees(np.arcsin(R[2, 1])),
                np.linalg.norm(base.xpos[:2] - origin[:2]),
                *gap,
                *c.goal,
            ]
        )
    if collect:
        return (
            axis,
            np.array(features),
            np.array(actions),
            np.array(commands),
            np.array(observations),
        )
    a = np.array(rows)
    moving = a[75:210]
    gap = moving[:, 5:9] * 1000
    return np.r_[
        moving[:, :3].mean(0),
        np.mean(moving[:, 3] ** 2) ** 0.5,
        moving[:, 4].max() * 100,
        np.percentile(gap, 98, axis=0),
        np.linalg.norm(a[-10:, :3].mean(0)),
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument(
        "--axes",
        type=int,
        choices=[-3, -2, -1, 1, 2, 3],
        nargs="+",
        default=[3, -3, 2, -2, 1, -1],
    )
    ap.add_argument(
        "--held-out",
        action="store_true",
        help="Use separate speed, delay and starting phases",
    )
    args = ap.parse_args()
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(3, maxtasksperchild=5) as pool:
        print(
            "model axis cmd friction lag phase vx vy yaw roll_rms_deg travel_cm gap98_mm[4] stop_norm"
        )
        cases = [
            (0.30, 0.0, 0, 0),
            (0.30, 0.5, 2, 64),
            (0.15, 0.5, 2, 0),
            (0.30, 0.7, 3, 136),
        ]
        if args.held_out:
            cases = [(0.225, 0.4, 1, 88), (0.3, 0.6, 3, 24)]
        jobs = [
            (p, k, v, f, d, t, False)
            for p in args.models
            for v, f, d, t in cases
            for k in args.axes
        ]
        for j, row in zip(jobs, pool.imap(simulate, jobs)):
            print(j[0].name, *j[1:-1], *row.round(4), flush=True)
