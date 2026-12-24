"""Supervised recovery of the V18 M3 actor. No additional runtime components."""
import argparse
from datetime import datetime
import hashlib
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench_m3_crest import Actor, Scene, State, flat_bench, start
from common.snapshot import write_snapshot
from m3.robot import WHEEL_RADIUS, WHEEL_TARGET_LIMIT

SOURCE = ROOT / "logs/m3/precision/2026-12-21_21-32-13_check_m3_v18_support/model_50.pt"


def collect(job):
    axis, sign, delay = job
    scene = Scene(True) if axis == 3 else flat_bench()
    actor = Actor(SOURCE)
    assert actor.rolling is None and actor.stride is None
    samples = []

    def capture(module, inputs, output):
        samples.append(torch.cat([inputs[0], output], 1))

    actor.register_forward_hook(capture)
    controller = start(scene, actor)
    samples.clear()
    cmd = np.zeros(3)
    cmd[axis % 3] = sign * (.6 if axis == 2 else .3)
    for _ in range(delay):
        controller.step()
    for tick in range(3200 if axis == 3 else 2100):
        controller.step(cmd if tick < 1600 or axis == 3 else (0, 0, 0))
        if controller.state != State.RL:
            raise RuntimeError(f"Unstable source trajectory {job}")
        # End the recording at the crest. Coordinates never enter the dataset.
        if axis == 3 and (-scene.data.geom_xpos[scene.wheels, 0])[2:].min() > 4.42:
            break
    rows = torch.cat(samples).numpy()
    rows[:, 265:305] = 0  # unused contact and air-time ABI slots
    return rows[94:] if axis == 3 else rows


def record(dest):
    jobs = [(axis, sign, delay) for delay in (0, 88, 168) for axis in range(4)
            for sign in ([1] if axis == 3 else [1, -1])]
    with mp.get_context("spawn").Pool(4) as pool:
        rows = pool.map(collect, jobs, chunksize=1)
    np.savez(dest, **{str(i): np.vstack([v for j, v in zip(jobs, rows) if j[0] == i])
                      for i in range(4)})


def batch(rows, size=256):
    return rows[torch.randint(len(rows), (size,), device=rows.device)]


def jitter(width, sigma):
    # Keep perturbations correlated across the five samples of a history.
    return (torch.randn(384, 1, width, device="cuda") * sigma).expand(-1, 5, -1).reshape(384, -1)


def straight_examples(rows):
    x = batch(rows, 512)[:, :315].clone()
    # Keep 128 measured histories. Augment 384 around loaded standing posture.
    sub = x[:384]
    v = (torch.rand(384, 1, device="cuda") * 2 - 1) * .3
    sub[:, :15] *= .05
    sub[:, 15:30:3] *= .1
    sub[:, 16:30:3] *= .1
    sub[:, 17:30:3] = -1.
    sub[:, 30:45:3] = v
    sub[:, 45:105] = rows[0, 45:105]
    sub[:, 45:105] += jitter(12, .038)
    sub[:, 15:30] += jitter(3, .022)
    sub[:, :15] += jitter(3, .015)
    sub[:, 105:165] *= .08
    # Wheel observation scale 1/20, action scale 1/10. Training labels only.
    sub[:, 165:185] = v / (20 * WHEEL_RADIUS)
    history = sub[:, 185:265].view(-1, 5, 16)
    history[:, :, :12] = 0.
    history[:, :, 12:] = v[:, :, None] / (WHEEL_TARGET_LIMIT * WHEEL_RADIUS)
    sub[:, 185:265] += jitter(16, .07)
    sub[:, 165:185] += jitter(4, .035)
    target = x.new_zeros((512, 16))
    target[:, 12:] = x[:, 42:43] / (WHEEL_TARGET_LIMIT * WHEEL_RADIUS)
    return x, target


def train(data, dest):
    torch.manual_seed(42)
    with np.load(data) as archive:
        groups = [torch.tensor(archive[str(i)], device="cuda") for i in range(4)]
    actor = Actor(SOURCE).cuda()
    assert actor.rolling is None and actor.stride is None
    for rows in groups:
        assert rows.shape[1] == 331 and torch.isfinite(rows).all()
        rows[:, 265:305] = 0.
    for rows in groups[1:3]:
        idle = rows[:, 42:45].abs().amax(1) < .003
        rows[idle, 315:] = 0.
    optimizer = torch.optim.Adam(actor.parameters(), lr=.00025)
    from torch.utils.tensorboard import SummaryWriter
    with SummaryWriter(str(dest)) as logger:
        for step in range(1, 2401):
            keep = torch.cat([batch(rows) for rows in groups[1:]])
            x, target = straight_examples(groups[0])
            out = actor(torch.cat([x, keep[:, :315]]))
            motion = (out[:512] - target).square().mean()
            retain = (out[512:] - keep[:, 315:]).square().mean()
            loss = motion + 5 * retain
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 25 == 0:
                logger.add_scalar("Loss/rolling", motion.item(), step)
                logger.add_scalar("Loss/rehearsal", retain.item(), step)
            if step % 500 == 0 or step == 2400:
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite loss")
                state = torch.load(SOURCE, map_location="cpu", weights_only=True)["actor_state_dict"]
                state.update({"mlp."+k: v.cpu() for k, v in actor.mlp.state_dict().items()})
                info = dict(m3_task="M3-Precision", turn_threshold=.08, method="V22 supervised", step=step)
                torch.save(dict(actor_state_dict=state, infos=info), dest / f"model_{step}.pt")
                print(step, motion.item(), retain.item(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Reuse previously collected V18 trajectories")
    args = parser.parse_args()
    folder = SOURCE.parent.parent / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_m3_v22_recovery")
    folder.mkdir()
    print(folder, flush=True)
    data = folder / "samples.npz"
    if args.data:
        with np.load(args.data) as archive:
            rows = {k: archive[k] for k in archive.files}
        for r in rows.values():
            r[:, 265:305] = 0
        np.savez(data, **rows)
    else:
        record(data)
    write_snapshot(folder, extra=dict(experiment="m3_v22_recovery", initial_actor=str(SOURCE),
                                      samples_sha256=hashlib.sha256(data.read_bytes()).hexdigest()))
    train(data, folder)
