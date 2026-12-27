"""Offline gait initialization from frozen teacher rollouts. No inference-time modifications."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from m3.runtime.deploy.policy import Actor


@torch.no_grad()
def fit(source, samples, output, label):
    """Fit only 12 rows of the final layer with regularized least squares.

    The targets retain the demonstrated temporal pattern. Scale only its
    oscillatory part, compensating thigh rotation for knee flexion. Negative
    examples constrain changes at rest, in straight travel and on stairs.
    """
    base = Actor(source)
    hidden = []
    weights = []
    labels = []
    types = []
    for f in sorted(samples.glob("trial_*.npz")):
        with np.load(f) as data:
            x = torch.tensor(data["obs"])
            k = int(data["axis"])
        types.append(k)
        x[:, 265:305] = 0
        h = base.mlp[:-1]((x - base.mean) / (base.std + 0.01))
        teacher = base.mlp[-1](h).numpy()
        w = np.full(len(x), 8.0)
        y = np.zeros_like(teacher[:, :12])
        if abs(k) in (2, 3):
            # 50 Hz. Exclude takeover, ramp-down and stop.
            steady = slice(62, 210)
            w[steady] = 1.0
            z = teacher[steady, :12].reshape(-1, 4, 3)
            wave = z - z.mean(0)
            # Policy order FL FR RR RL. Offline labels only, no phase table.
            if label == "symmetric":
                knee_scale = 1.3 if abs(k) == 3 else 0.4
                hip_scale = 0.2 if abs(k) == 3 else (-0.055 if k > 0 else 0.03)
                travel = 0.6 if abs(k) == 3 else 0.32
            elif abs(k) == 3:
                knee_scale = np.array(
                    [1.8, 0.3, 0.6, 4.8] if k > 0 else [0.2, 0.2, 1.6, 0.35]
                )
                hip_scale, travel = 0.17, 0.8
            else:
                knee_scale = np.array([0.30, 0.29, 0.36, 0.40])
                hip_scale, travel = (-0.12 if k > 0 else -0.01), 0.15
            knee = wave[:, :, 2] * knee_scale
            wave[:, :, 0] *= hip_scale
            wave[:, :, 1] = -0.5 * knee + travel * (wave[:, :, 1] + 0.5 * wave[:, :, 2])
            wave[:, :, 2] = knee
            y[steady] = wave.reshape(-1, 12)
        hidden.append(h.numpy())
        weights.append(w)
        labels.append(y)
    if not {1, -1, 2, -2, 3, -3, 4}.issubset(types):
        raise ValueError("Need both directions for all axes and stairs from fit_r65.py")
    h = np.concatenate(hidden).astype(float)
    penalty = 4 if label == "symmetric" else 3
    gram = h.T @ (h * np.concatenate(weights)[:, None]) + penalty * np.eye(64)
    delta = np.linalg.solve(gram, h.T @ np.concatenate(labels))
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite gait initialization")
    ck = torch.load(source, map_location="cpu", weights_only=True)
    ck["actor_state_dict"]["mlp.6.weight"][:12] += torch.tensor(
        delta.T, dtype=torch.float
    )
    ck["infos"].update(m3_version=35, offline_gait=label)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as file:
        torch.save({key: ck[key] for key in ("actor_state_dict", "infos")}, file)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", choices=("symmetric", "asymmetric"), required=True)
    args = parser.parse_args()
    fit(
        Path(__file__).resolve().parents[1] / "models/v34/lateral_teacher.pt",
        args.samples,
        args.output,
        args.label,
    )
