"""M3 blind training course with the race ramp's 20 degree grade."""
from dataclasses import dataclass
import math

import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import TerrainGeometry
from mjlab.utils.lab_api.math import wrap_to_pi

from common.scene.terrain import StairCourseCfg, _mask
from .driving import COMMAND, is_straight_command
from .hybrid import wheel_centers_body, contact_observation


@dataclass(kw_only=True)
class RaceGrade(StairCourseCfg):
    start: str = "race_grade"

    @property
    def spawn_x(self):
        return 2.0

    def function(self, difficulty, spec, rng):
        floor = StairCourseCfg(start="flat", size=self.size).function(difficulty, spec, rng)
        floor.origin[:] = np.array([self.spawn_x, self.size[1] / 2, 0.])
        body = spec.body("terrain")
        angle = math.radians(20)
        rise = 0.36
        run = rise / math.tan(angle)
        start = self.spawn_x + 0.65
        color = (0.35, 0.62, 0.20, 1.)

        def surface(x, z, length, slope, depth):
            # Position the top face, not the box centre, at the specified height.
            geom = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, group=0,
                size=(length / 2, 0.4, depth),
                pos=(x + depth * math.sin(slope), self.size[1] / 2, z - depth * math.cos(slope)),
                quat=(math.cos(slope / 2), 0., -math.sin(slope / 2), 0.),
                rgba=color, friction=(0.9, 0.005, 0.0001),
            )
            floor.geometries.append(TerrainGeometry(geom=geom, color=color))

        surface(start + run/2, rise/2, run/math.cos(angle), angle, 0.04)
        surface(start + run + 0.4, rise, 0.8, 0., rise/2)
        surface(start + 1.5*run + 0.8, rise/2, run/math.cos(angle), -angle, 0.04)
        return floor


def ramp_tracking(env):
    """Track horizontal progress along the initial heading, including speed changes."""
    data = env.scene["robot"].data
    term = env.command_manager.get_term(COMMAND)
    active = _mask(env, "race_grade") & is_straight_command(env)
    c, s = term.anchor_yaw.cos(), term.anchor_yaw.sin()
    vx, vy = data.root_link_lin_vel_w[:, :2].unbind(1)
    dx, dy = (data.root_link_pos_w[:, :2] - term.anchor_xy).unbind(1)
    speed = vx*c + vy*s
    offset = dy*c - dx*s
    yaw = wrap_to_pi(data.heading_w - term.anchor_yaw)
    velocity_error = (speed - term.request[:, 0]) / 0.10
    drift = (offset.abs() - 0.02).clamp_min(0.) / 0.07
    return active * (2.0 * torch.exp(-velocity_error.square())
                     - 0.6 * (yaw / 0.075).square().clamp_max(4)
                     - 0.6 * drift.square().clamp_max(4))


def ramp_alignment(env):
    data = wheel_centers_body(env, env.stair_progress.wheels)
    stagger = (data[:, ::2, 0] - data[:, 1::2, 0]).abs()
    track = (data[:, :2, 1] - data[:, 2:, 1]).abs()
    cost = ((stagger - 0.025).clamp_min(0) / 0.055).square()
    cost += ((track - 0.015).clamp_min(0) / 0.035).square()
    airborne = 1 - contact_observation(env).mean(1)
    return _mask(env, "race_grade") * is_straight_command(env) * (cost.mean(1).clamp_max(4) + airborne)
