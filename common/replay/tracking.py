"""Compare operator commands with measured velocities in TensorBoard."""

from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter


class VelocityTrace:
    def __init__(self, checkpoint: Path, mode: str):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.folder = checkpoint.parent / "tracking" / f"{mode}_{checkpoint.stem}_{stamp}"
        self.target = SummaryWriter(str(self.folder / "target"), flush_secs=2)
        self.actual = SummaryWriter(str(self.folder / "actual"), flush_secs=2)
        self.step = 0
        print(f"[tracking] {self.folder}", flush=True)

    def record(self, robot, request, rows=None):
        self.step += 1
        if self.step % 2:
            return
        # The yaw frame excludes body pitch and roll during climbs.
        heading = robot.heading_w
        vx, vy = robot.root_link_lin_vel_w[:, :2].unbind(1)
        measured = torch.stack((
            vx * heading.cos() + vy * heading.sin(),
            vy * heading.cos() - vx * heading.sin(),
            robot.root_link_ang_vel_w[:, 2],
        ), dim=1)
        labels = ("vx_m_s", "vy_m_s", "yaw_rad_s")
        samples = torch.stack((request, measured), dim=1).detach().cpu().tolist()
        for prefix, (goal, actual) in zip(rows or ("Tracking",), samples):
            for name, ref, value in zip(labels, goal, actual):
                self.target.add_scalar(f"{prefix}/{name}", ref, self.step)
                self.actual.add_scalar(f"{prefix}/{name}", value, self.step)

    def close(self):
        self.target.close()
        self.actual.close()
