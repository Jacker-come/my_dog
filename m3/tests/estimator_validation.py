"""Closed-loop comparisons. Truth used only for scoring the sensor runs."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from m3.runtime.deploy.scene import Scene, DT
from m3.runtime.deploy.controller import Controller, State
from m3.runtime.deploy.policy import Actor


def evaluate(scene, actor, spawn, seconds):
    c = Controller(scene, actor, spawn)
    c.request("z")
    for _ in range(round(3/DT)):
        c.step()
    c.request("c")
    for _ in range(round(.75/DT)):
        c.step()
    assert c.state == State.RL, c.state
    start = scene.data.qpos[:3].copy()
    rows = []
    for i in range(round((seconds+2)/DT)):
        c.step((.3,0,0) if i*DT < seconds else (0,0,0))
        e = scene.state
        if e is not scene:
            dh = e.heights - scene.heights
            rows.append(np.r_[e.speed-scene.speed, e.contacts()[0]!=scene.contacts()[0],
                              e.air-scene.air, dh-dh.mean()])
        if c.state == State.DAMPING:
            break
    print('sensors' if rows else 'truth', 'spawn', spawn, 'drive_s', seconds,
          'delta_xyz_m', (scene.data.qpos[:3]-start).round(3), 'state',c.state.name,
          'park',round(c.park,2), 'pitch_deg',round(np.degrees(np.arcsin(scene.gravity[0])),2))
    if rows:
        a = np.asarray(rows)
        assert np.isfinite(a).all()
        print('  velocity_RMSE_m/s', np.sqrt((a[:,:3]**2).mean(0)).round(3),
              'contact_match_%', (100-100*a[:,3:7].mean(0)).round(1),
              'air_MAE_ms', round(abs(a[:,7:11]).mean()*1000,2),
              'relative_height_MAE_mm', round(abs(a[:,11:]).mean()*1000,2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor = Actor(args.checkpoint)
    for mode in (False, True):
        scene = Scene(mode)
        for spawn, duration in [(1, .8), (1, 4.), (1, 5.8), (2, 3.)]:
            evaluate(scene, actor, spawn, duration)
