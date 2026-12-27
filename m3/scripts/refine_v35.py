"""Fit V35 with short closed-loop rollouts. Only network weights leave training."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from bench_crest import Actor, State, flat_bench, start
from bench_v35 import score_swings

AXES = (2, -2, 3, -3)


@torch.no_grad()
def directions(p, samples):
    """Local hidden-layer regression on command derivatives and gait oscillations."""
    net = Actor(p)
    if (
        net.version != 35
        or net.profile != "raw"
        or net.rolling is not None
        or net.stride is not None
        or net.mlp[0].weight[:, 265:305].count_nonzero()
    ):
        raise ValueError("Expected a blind V35 actor with reserved input weights zero")
    gram = 12 * np.eye(128)
    rhs = np.zeros((4, 5, 128, 64))
    seen = set()
    for f in sorted(samples.glob("trial_*.npz")):
        with np.load(f) as d:
            x = torch.tensor(d["obs"])
            axis = int(d["axis"])
        seen.add(axis)
        x[:, 265:305] = 0
        mask = x[:, 42:45].abs().amax(1) > 0.12
        if axis not in AXES:
            mask[:] = False
        h = net.mlp[:4]((x - net.mean) / (net.std + 0.01))
        H = h.double().numpy()
        gram += H.T @ (H * np.where(mask.numpy(), 1.0, 12.0)[:, None])
        if not mask.any():
            continue
        idx = AXES.index(axis)
        u = net.mlp[4](h)
        for j in range(3):
            shift = x.clone()
            shift[mask, 30 + j : 45 : 3] += 0.005
            z = net.mlp[:4]((shift - net.mean) / (net.std + 0.01))
            rhs[idx, j] += H.T @ ((net.mlp[4](z) - u) / 0.005).double().numpy()
        # Lift the two diagonal pairs independently, preserving demonstrated timing.
        a = net.mlp[5:](u[mask])[:, :12].reshape(-1, 4, 3)
        wave = a - a.mean(0)
        jac = net.mlp[6].weight[None] * u[mask].clamp(max=0).exp()[:, None, :]
        for j, pair in enumerate(([0, 2], [1, 3])):
            y = torch.zeros_like(a)
            y[:, pair, 2] = wave[:, pair, 2]
            y[:, pair, 1] = -0.5 * y[:, pair, 2]
            goal = torch.nn.functional.pad(y.flatten(1), (0, 4))
            delta = jac.transpose(1, 2) @ torch.linalg.solve(
                jac @ jac.transpose(1, 2) + 0.01 * torch.eye(16), goal[:, :, None]
            )
            rhs[idx, 3 + j] += H[mask.numpy()].T @ delta.squeeze(-1).double().numpy()
    if not set(AXES + (1, -1, 4)) <= seen:
        raise ValueError("missing trials")
    basis = np.linalg.solve(gram, rhs)
    if not np.isfinite(basis).all():
        raise ValueError("Non-finite response basis")
    return basis


def trial(job):
    path, k, mu, line = job
    s = flat_bench()
    s.model.geom_friction[s.wheels, 0] = mu
    try:
        c = start(s, Actor(path))
    except (AssertionError, RuntimeError, FloatingPointError):
        return None
    cmd = np.zeros(3)
    cmd[abs(k) - 1] = np.sign(k) * (0.3 if abs(k) == 2 else 0.6)
    origin = s.data.qpos[:2].copy()
    gaps = []
    feet = []
    load = []
    vs = []
    radius = 0.0
    r, w = s.model.geom_size[s.wheels, :2].T
    heading = s.data.body("base").xmat.reshape(3, 3)[:2, 0].copy()
    heading /= np.linalg.norm(heading)
    lateral = abs(k) == 2
    drift = yaw = 0.0
    for i in range(3200 if line and lateral else 2000):
        c.step(cmd)
        if c.state != State.RL:
            return None
        radius = max(radius, float(np.linalg.norm(s.data.qpos[:2] - origin)))
        if lateral:
            drift = max(drift, abs(float((s.data.qpos[:2] - origin) @ heading)))
            v = s.data.body("base").xmat.reshape(3, 3)[:2, 0]
            yaw = max(
                yaw,
                abs(
                    float(
                        np.arctan2(heading[0] * v[1] - heading[1] * v[0], heading @ v)
                    )
                ),
            )
        if i < 600:
            continue
        az = np.clip(abs(s.data.geom_xmat[s.wheels, 8]), 0, 1)
        gaps.append(s.heights - r * np.sqrt(1 - az**2) - w * az)
        base = s.data.body("base")
        R = base.xmat.reshape(3, 3)
        feet.append(((s.data.geom_xpos[s.wheels] - base.xpos) @ R)[:, :2])
        load.append(s.contacts()[0].copy())
        vs.append([*(R.T @ s.speed[:3])[:2], (R @ s.gyro)[2]])
    m = score_swings(
        np.array(gaps), np.array(feet), np.array(load), abs(k) - 1, np.sign(k), radius
    )
    e = np.mean(vs, axis=0)
    e[abs(k) - 1] -= np.sign(k) * 0.30
    m.update(drift=drift, yaw=yaw)
    m["error"] = e.tolist()
    return m


def loss(rows, line):
    if any(r is None for r in rows):
        return 1e6
    costs = []
    for i, r in enumerate(rows):
        n = np.array(r["cycles"])
        err = np.abs(r["error"])
        scale = [0.015, 0.07, 0.011] if i < 2 else [0.025, 0.025, 0.20]
        tracking = np.sum(err / scale)
        if i >= 2:
            tracking += max(0, r["radius"] - 0.09) * 25
        if line and i < 2:
            tracking += r["drift"] / 0.055 + r["yaw"] / 0.045
        costs.append(
            tracking
            + 5 * (n.max() < 2)
            - 1.4 * np.minimum(n, 2).sum()
            - 0.5 * sum(r["quality"])
        )
    return float(sum(costs) + max(costs))


def main(a):
    basis = directions(a.source, a.samples)
    ck = torch.load(a.source, map_location="cpu", weights_only=True)
    state = ck["actor_state_dict"]
    original = state["mlp.4.weight"].clone()
    rng = np.random.default_rng(a.seed)
    center = np.zeros((4, 5))
    center[:2, 2] = [0.007, -0.041]
    sigma = np.array(
        [[0.007, 0.002, 0.005, 0.07, 0.07]] * 2
        + [[0.002, 0.002, 0.003, 0.06, 0.06]] * 2
    )
    if a.line:
        # Preserve the teacher gait. Fit only lateral command sensitivities.
        center[:] = 0
        sigma[:] = 0
        sigma[:2, :3] = [0.006, 0.0008, 0.005]
    if a.paired:
        sigma[:2, :3] = [0.004, 0.0006, 0.003]
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "run.json").write_text(json.dumps(vars(a), default=str, indent=2))
    with mp.get_context("fork").Pool(a.workers) as pool:
        for g in range(a.generations):
            vectors = center + sigma * rng.normal(size=(a.population, *center.shape))
            vectors[0] = center
            if g == 0 and a.line:
                vectors[:] = 0
            paths = []
            for j, v in enumerate(vectors[:1] if g == 0 and a.line else vectors):
                path = a.output / f"model_{g * a.population + j}.pt"
                state["mlp.4.weight"] = original + torch.tensor(
                    np.einsum("ij,ijkl->lk", v, basis), dtype=original.dtype
                )
                torch.save(
                    {
                        "actor_state_dict": state,
                        "infos": dict(ck["infos"], m3_version=35, refine=v.tolist()),
                    },
                    path,
                )
                paths.append(path)
            scenarios = [(k, [1.0, 1.12, 0.9][g % 3]) for k in AXES]
            if a.paired:
                scenarios = [(k, mu) for mu in (0.88, 1.34) for k in AXES[:2]] + [
                    (k, 1.0) for k in AXES[2:]
                ]
            width = len(scenarios)
            jobs = [(p, k, mu, a.line) for p in paths for k, mu in scenarios]
            results = pool.map(trial, jobs, chunksize=1)
            scores = []
            for i, path in enumerate(paths):
                rows = results[width * i : width * (i + 1)]
                if a.paired:
                    costs = [loss(rows[j : j + 2] + rows[-2:], True) for j in (0, 2)]
                    scores.append(
                        0.75 * max(costs) + 0.25 * min(costs)
                        if max(costs) < 1e6
                        else 1e6
                    )
                else:
                    scores.append(loss(rows, a.line))
                print(
                    json.dumps(
                        {"path": str(path), "loss": scores[-1], "rows": rows},
                        allow_nan=False,
                    ),
                    flush=True,
                )
            if min(scores) >= 1e6:
                raise RuntimeError("no viable policy")
            best = np.argsort(scores)[:2]
            center = vectors[best[0]].copy()
            if len(best) > 1 and scores[best[1]] < 1e6:
                center += 0.2 * (vectors[best[1]] - center)
            if a.line:
                idx = width * best[0]
                errors = np.array([r["error"] for r in results[idx : idx + 2]])
                if a.paired:
                    errors = (
                        errors
                        + np.array([r["error"] for r in results[idx + 2 : idx + 4]])
                    ) / 2
                center[:2, :3] -= errors * [0.21, 0.0, 0.52 if g == 0 else 0.23]
            sigma *= 0.83


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "samples", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, default=35)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--generations", type=int, default=4)
    p.add_argument("--population", type=int, default=6)
    p.add_argument("--line", action="store_true")
    p.add_argument(
        "--paired",
        action="store_true",
        help="score each lateral policy on both surfaces",
    )
    args = p.parse_args()
    if min(args.population, args.workers, args.generations) < 1 or (
        (args.paired or args.line) and args.generations < 2
    ):
        p.error(
            "Positive work sizes required. Use at least two generations for lateral fitting."
        )
    args.line = args.line or args.paired
    main(args)
