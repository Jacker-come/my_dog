"""Independent MuJoCo tests for V35. Record simulator truth after stepping only."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from bench_crest import Actor, State, flat_bench, start
from bench_line import run


def motion(job):
    path, axis, sign = job
    s = flat_bench()
    c = start(s, Actor(path))
    cmd = (0, 0.30 * sign, 0) if axis == 1 else (0, 0, 0.60 * sign)
    origin = s.data.qpos[:2].copy()
    gaps = []
    feet = []
    load = []
    radius = 0.0
    for i in range(4000 if axis == 2 else 2000):
        c.step(cmd)
        if c.state != State.RL:
            return {"failed": str(c.state)}
        radius = max(radius, float(np.linalg.norm(s.data.qpos[:2] - origin)))
        if i < 600:
            continue
        mat = s.data.geom_xmat[s.wheels, 8]
        az = np.clip(abs(mat), 0, 1)
        r, w = s.model.geom_size[s.wheels, :2].T
        gaps.append(s.heights - r * np.sqrt(1 - az**2) - w * az)
        base = s.data.body("base")
        feet.append(
            ((s.data.geom_xpos[s.wheels] - base.xpos) @ base.xmat.reshape(3, 3))[:, :2]
        )
        load.append(s.contacts()[0].copy())
    return score_swings(
        np.array(gaps), np.array(feet), np.array(load), axis, sign, radius
    )


def score_swings(gaps, feet, load, axis, sign, radius):
    counts = []
    quality = []
    for j in range(4):
        edges = np.diff((~load[:, j]).astype(int))
        n = 0
        best = 0.0
        for a, b in zip(
            np.flatnonzero(edges == 1) + 1,
            np.flatnonzero(edges == -1)[int(not load[0, j]) :] + 1,
        ):
            if not 24 <= b - a <= 136 or load[a:b].sum(1).min() < 2:
                continue
            p = feet[a - 1, j]
            d = feet[b, j] - p
            unit = (
                np.array([0.0, 1.0])
                if axis == 1
                else np.array([-p[1], p[0]]) / max(np.linalg.norm(p), 0.01)
            )
            reach = float(d @ unit) * sign
            off = abs(d[0] * unit[1] - d[1] * unit[0])
            h = float(gaps[a:b, j].max())
            goal, lift = (0.040, 0.025) if axis == 1 else (0.030, 0.020)
            best = max(
                best,
                float(
                    np.clip(h / lift, 0, 1)
                    * np.clip(reach / goal, 0, 1)
                    * np.exp(-((max(0, off - 0.005) / 0.018) ** 2))
                ),
            )
            n += int(
                lift <= h <= lift + 0.015
                and goal <= reach <= goal * 2
                and off <= 0.005 + 0.35 * reach
            )
        counts.append(n)
        quality.append(best)
    return {
        "radius": radius,
        "cycles": counts,
        "quality": quality,
        "peak_mm": (1000 * gaps.max(0)).tolist(),
    }


def evaluate(path):
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(3) as pool:
        held = pool.map(
            run,
            [
                (path, sign, mu, t)
                for mu, t in [(0.95, 80), (1.25, 136)]
                for sign in (1, -1)
            ],
        )
        rows = pool.map(
            motion, [(path, axis, sign) for axis in (1, 2) for sign in (1, -1)]
        )
    result = {"checkpoint": str(path.resolve()), "holdout": held, "motion": rows}
    print(json.dumps(rows), flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.write_text(json.dumps(evaluate(args.model), indent=2, allow_nan=False))
