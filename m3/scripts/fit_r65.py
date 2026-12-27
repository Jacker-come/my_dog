"""Offline supervised fine-tuning of R65's last two layers from simulated rollouts."""

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "m3/tests"))
from bench_r65 import simulate


def collect(model, folder):
    jobs = [
        (model, k, v, f, d, t, True)
        for v, f, d, t in [(0.3, 0.0, 0, 0), (0.3, 0.5, 2, 64), (0.15, 0.5, 2, 0)]
        for k in [3, -3, 2, -2, 1, -1]
    ]
    jobs.append((model, 4, 0.3, 0.0, 0, 0, True))
    with mp.get_context("fork").Pool(3, maxtasksperchild=5) as pool:
        for i, (k, h, a, cmd, obs) in enumerate(pool.imap(simulate, jobs)):
            np.savez(folder / f"trial_{i:02d}.npz", axis=k, h=h, a=a, cmd=cmd, obs=obs)
            print(i, k, len(h), flush=True)


def fit(folder, params):
    # Keep the pre-existing phase and learn more knee flexion on swing.
    # Counter-rotate thigh to avoid extending the foot forward.
    lift, side, yaw, trim = params
    gram = 60 * np.eye(64)
    rhs = np.zeros((64, 16))
    for i in range(19):
        with np.load(folder / f"trial_{i:02d}.npz") as d:
            h, a, k = d["h"].astype(float), d["a"].astype(float), int(d["axis"])
        y = np.zeros_like(a)
        weights = np.full(len(h), 5.0)
        if abs(k) in (2, 3):
            seg = slice(64, 210)
            weights[seg] = 1.0
            x = a[seg, :12].reshape(-1, 4, 3)
            wave = x - x.mean(0)
            change = y[seg, :12].reshape(-1, 4, 3)
            knee = wave[:, :, 2]
            extra = lift * knee
            change[:, :, 1] -= extra * 0.5
            change[:, :, 2] += extra
            if abs(k) == 2:
                change[:, :, 0] += side * wave[:, :, 0] * (-1 if k > 0 else 1)
            else:
                change[:, :, 0] += yaw * wave[:, :, 0] * (-1 if k > 0 else 1)
                y[seg, 12:] += (
                    trim * np.array([1, -1, -1, 1]) * (1 if i >= 12 or k > 0 else -1)
                )
        gram += h.T @ (h * weights[:, None])
        rhs += h.T @ y
    return np.linalg.solve(gram, rhs).T


def distill(model, folder, params, right_yaw):
    """Use the teacher's command sensitivity as supervised labels only."""
    from bench_crest import Actor

    actor = Actor(model)
    along, lateral, yaw, _ = params
    gram = 5 * np.eye(128)
    rhs = np.zeros((128, 64))
    with torch.no_grad():
        for i in range(19):
            with np.load(folder / f"trial_{i:02d}.npz") as d:
                x = torch.tensor(d["obs"])
                if x.shape[1] != 315 or not torch.isfinite(x).all():
                    raise ValueError("Invalid samples")
                k = int(d["axis"])
            # Train on histories with a complete, steady command only.
            mask = torch.zeros(len(x), dtype=torch.bool)
            teacher = x.clone()
            if abs(k) in (2, 3):
                mask[60:210] = True
                # Signed velocity errors from the calibration bank, not a
                # runtime controller. The student always sees original x.
                bias = torch.tensor(
                    [
                        [0.014, 0.003, -0.035],
                        [-0.009, 0.004, 0.039],
                        [-0.005, -0.035, -0.021],
                        [0.003, -0.027, 0.002],
                        [0.014, 0.003, -0.035],
                        [-0.009, 0.004, 0.039],
                        [-0.005, -0.035, -0.021],
                        [0.003, -0.027, 0.002],
                        [-0.007, 0.006, -0.057],
                        [0.002, 0.002, -0.040],
                        [0.035, -0.056, 0.028],
                        [0.006, -0.022, -0.022],
                    ][4 * (i // 6) + i % 6]
                )
                bias *= torch.tensor([along, lateral, yaw])
                if k == -2 and i < 12:
                    bias[2] += right_yaw
                teacher[mask, 30:45] += bias.repeat(5)
            z = (x - actor.mean) / (actor.std + 0.01)
            h = actor.mlp[:4](z)
            delta = actor.mlp[4](
                actor.mlp[:4]((teacher - actor.mean) / (actor.std + 0.01))
            ) - actor.mlp[4](h)
            H = h.numpy().astype(float)
            gram += H.T @ (H * np.where(mask.numpy(), 1.0, 8.0)[:, None])
            rhs += H.T @ delta.numpy()
    return np.linalg.solve(gram, rhs).T


def train(model, folder, index, params, teacher, right_yaw):
    delta = fit(folder, [params[-1], 0.0, 0.0, 0.0] if teacher else params)
    state = torch.load(model, map_location="cpu", weights_only=True)
    state["actor_state_dict"]["mlp.6.weight"] += torch.tensor(
        delta, dtype=torch.float32
    )
    if teacher:
        update = distill(model, folder, params, right_yaw)
        state["actor_state_dict"]["mlp.4.weight"] += torch.tensor(
            update, dtype=torch.float32
        )
    state["infos"]["r65_fit"] = {
        "params": list(params),
        "teacher": teacher,
        "right_yaw": right_yaw,
    }
    path = folder.parent / f"model_{index}.pt"
    if path.exists():
        raise FileExistsError(path)
    if not all(torch.isfinite(v).all() for v in state["actor_state_dict"].values()):
        raise ValueError("Non-finite fitted weights")
    torch.save(state, path)
    print(path, params, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fit", type=float, nargs=4, action="append")
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument("--right-yaw", type=float, default=0.0)
    parser.add_argument("--start", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = ROOT / "m3/models/r65/model_65.pt"
    if args.right_yaw and not args.teacher:
        parser.error("--right-yaw applies only to teacher labels")
    if args.fit:
        for i, params in enumerate(args.fit, args.start):
            train(model, args.folder, i, params, args.teacher, args.right_yaw)
    else:
        args.folder.mkdir(exist_ok=False, parents=True)
        collect(model, args.folder)
