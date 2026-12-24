"""Shared stair and obstacle-course terrain definitions for parallel robots."""

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, mdp
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from .terms import COMMAND

RISER = 0.12
TREAD = 0.32
LANDING = 0.80
WIDTH = 1.60
N_RISERS = 3
FIRST_EDGE = 4.50
LAST_EDGE = FIRST_EDGE + 4 * TREAD + LANDING
FINISH_X = LAST_EDGE + 0.70
COURSE_START = FIRST_EDGE - 1.05
TOP_START = FIRST_EDGE + 2 * TREAD + LANDING / 2

RACE_ORIGIN = (-3.0, -1.9, 0.)
RACE_MAP = Path(__file__).parent / "maps" / "obstacle_course_2027.xml"


@dataclass(kw_only=True)
class StairCourseCfg(SubTerrainCfg):
    start: str = "course"
    preview: bool = False
    distance: float = 3.0
    target_height: bool = False
    tread_width: float = WIDTH
    up_landing: float = 2.0

    @property
    def spawn_x(self) -> float:
        if self.start in ("flat", "blocks", "ramp"):
            return self.size[0] / 2
        if self.start == "top":
            return TOP_START
        return FIRST_EDGE - self.distance if self.preview else COURSE_START

    def function(self, difficulty, spec, rng) -> TerrainOutput:
        del rng
        rise = RISER if self.target_height else 0.04 + 0.08 * difficulty
        body = spec.body("terrain")
        y = self.size[1] / 2
        geometries = []

        def box(x: float, length: float, width: float, top: float, color) -> None:
            depth = top + 0.12
            geom = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(x, y, top - depth/2),
                size=(length/2, width/2, depth/2), group=0,
                rgba=color, friction=(0.9, 0.005, 0.0001),
            )
            geometries.append(TerrainGeometry(geom=geom, color=color))

        box(self.size[0]/2, self.size[0], self.size[1], 0.0, (0.34, 0.36, 0.39, 1))
        x = FIRST_EDGE
        levels = (1, 2, 3, 2, 1)
        if self.start == "single":
            levels = (1,)
        elif self.start == "up":
            levels = (1, 2, 3)
        elif self.start in ("flat", "blocks", "ramp"):
            levels = ()
            for sign in (-1, 1):
                center = self.spawn_x + sign * 1.6
                if self.start == "blocks":
                    for i in range(4):
                        box(center + sign * i * 0.55, 0.36, 2.7, 0.035 + 0.01 * (i % 2), (0.4, 0.5, 0.4, 1))
                elif self.start == "ramp":
                    angle = -sign * 0.10
                    geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, group=0,
                        pos=(center, y, -0.03), size=(0.9, 1.4, 0.12),
                        quat=(math.cos(angle/2), 0, math.sin(angle/2), 0))
                    geometries.append(TerrainGeometry(geom=geom, color=(0.4, 0.5, 0.4, 1)))
        for i, level in enumerate(levels):
            length = LANDING if level == N_RISERS else TREAD
            if self.start in ("single", "up") and i == len(levels) - 1:
                length = self.up_landing
            color = (0.29 + 0.05*i, 0.48 + 0.04*i, 0.25 + 0.03*i, 1.0)
            box(x + length/2, length, self.tread_width, level * rise, color)
            x += length
        origin = (self.spawn_x, y, N_RISERS * rise if self.start == "top" else 0.0)
        return TerrainOutput(origin=np.array(origin), geometries=geometries)


def stair_terrain(play: bool, start: str = "course", distance: float = 3.0, foundation: bool = False) -> TerrainEntityCfg:
    # Start with 40% stairs. Move selected non-stair environments only at episode boundaries.
    proportions = {
        "single": 0.10, "target": 0.05, "up": 0.08, "course": 0.04,
        "up_target": 0.04, "course_target": 0.04,
        "top": 0.05, "flat": 0.40, "blocks": 0.10, "ramp": 0.10,
    }
    if foundation:
        proportions = {"single": 0.20, "up": 0.10, "top": 0.10, "flat": 0.40, "blocks": 0.10, "ramp": 0.10}
    fixed = {"target": "single", "up_target": "up", "course_target": "course"}
    courses = {
        name: StairCourseCfg(start=fixed.get(name, name), target_height=name in fixed, proportion=weight)
        for name, weight in proportions.items()
    }
    if play:
        courses = {start: StairCourseCfg(start=start, preview=True, distance=distance)}
    return TerrainEntityCfg(
        terrain_type="generator",
        max_init_terrain_level=0,
        terrain_generator=TerrainGeneratorCfg(
            size=(10.5, 3.2), border_width=2.0, num_rows=1 if play else 5,
            curriculum=True, sub_terrains=courses, difficulty_range=(1.0, 1.0) if play else (0.0, 1.0),
        ),
    )


def reset_stair_pose(env, env_ids, pose_range, velocity_range):
    # Extend the run-up only for bottom starts. Top starts have an 80 cm platform.
    bottom = _mask(env, "single", "up", "course")[env_ids]
    for group, x_range in ((env_ids[~bottom], pose_range["x"]), (env_ids[bottom], (-1.95, 0.40))):
        if group.numel():
            mdp.reset_root_state_uniform(env, group, {**pose_range, "x": x_range}, velocity_range)


def _columns(env):
    return tuple(env.scene.terrain.cfg.terrain_generator.sub_terrains.values())


def _mask(env, *names):
    flags = [item.start in names for item in _columns(env)]
    types = env.scene.terrain.terrain_types
    return types.new_tensor(flags, dtype=torch.bool)[types]


def _course_coordinates(env, positions_w):
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    starts = positions_w.new_tensor([item.spawn_x for item in _columns(env)])
    start_x = starts[terrain.terrain_types]
    lower, upper = generator.difficulty_range
    levels = terrain.terrain_levels / max(generator.num_rows - 1, 1)
    fixed = starts.new_tensor([item.target_height for item in _columns(env)], dtype=torch.bool)
    rise = 0.04 + 0.08 * (lower + (upper-lower)*levels)
    rise = torch.where(fixed[terrain.terrain_types], RISER, rise)
    local = positions_w - env.scene.env_origins[:, None, :]
    return local[..., 0] + start_x[:, None], local[..., 1], rise[:, None]


def _robot_course_pos(env: ManagerBasedRlEnv):
    root = env.scene["robot"].data.root_link_pos_w
    x, y, _ = _course_coordinates(env, root[:, None, :])
    return x[:, 0], y[:, 0]


def _has_stairs(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _mask(env, "single", "up", "course", "top")


def finished_stairs(env: ManagerBasedRlEnv) -> torch.Tensor:
    x, y = _robot_course_pos(env)
    finish = FINISH_X + (0.9 if env.command_manager.get_term(COMMAND).cfg.blind else 0.)
    return _mask(env, "course", "top") & (x >= finish) & (y.abs() < WIDTH/2) & (env.scene["robot"].data.root_link_pos_w[:, 2] < 0.47)


def on_top_platform(env: ManagerBasedRlEnv) -> torch.Tensor:
    root = env.scene["robot"].data.root_link_pos_w
    x, y, rise = _course_coordinates(env, root[:, None, :])
    count = torch.where(_mask(env, "single"), 1, 3)
    start = FIRST_EDGE + (count - 1) * TREAD
    return (_has_stairs(env) & (x[:, 0] >= start) & (x[:, 0] <= start + LANDING) & (y[:, 0].abs() < WIDTH/2)
            & (root[:, 2] > count * rise[:, 0] + 0.18))


def missed_stair_corridor(env: ManagerBasedRlEnv) -> torch.Tensor:
    x, y = _robot_course_pos(env)
    course = _has_stairs(env)
    flat_outside = (y.abs() > 1.40) | (x < 0.4) | (x > 10.1)
    return torch.where(course, y.abs() > WIDTH/2 - 0.09, flat_outside)


def vector(text):
    return np.fromstring(text, sep=" ")


@dataclass(kw_only=True)
class RaceCourse(SubTerrainCfg):
    start: str = "race"
    spawn_x: float = 4.0
    target_height: bool = False

    def function(self, difficulty, spec, rng):
        root = ET.parse(RACE_MAP).getroot()
        for mesh in root.findall("asset/mesh"):
            spec.add_mesh(name=mesh.get("name"), uservert=vector(mesh.get("vertex")))
        body = spec.body("terrain")
        center = np.array([7., 3., 0.])
        geometries = []
        # Flatten static translated bodies so MJLab terrain contact sensors see all obstacles.
        def visit(node, offset):
            for child in node.findall("body"):
                if set(child.attrib) - {"name", "pos"}:
                    raise ValueError("Expected translation-only course bodies")
                visit(child, offset + vector(child.get("pos", "0 0 0")))
            for g in node.findall("geom"):
                attrs = dict(root.find("default/geom").attrib)
                attrs.update(g.attrib)
                attrs.pop("material")
                kind = attrs.pop("type")
                attrs["type"] = getattr(mujoco.mjtGeom, "mjGEOM_" + kind.upper())
                for key in ("contype", "conaffinity", "condim", "group"):
                    if key in attrs:
                        attrs[key] = int(attrs[key])
                for key in ("rgba", "friction", "solref", "solimp", "size", "pos", "fromto"):
                    if key in attrs:
                        attrs[key] = vector(attrs[key])
                attrs["solimp"] = np.r_[attrs["solimp"], 0.5, 2.]
                if "size" in attrs:
                    attrs["size"] = np.pad(attrs["size"], (0, 3-len(attrs["size"])))
                if "mesh" in attrs:
                    attrs["meshname"] = attrs.pop("mesh")
                if "euler" in attrs:
                    quat = np.empty(4)
                    mujoco.mju_euler2Quat(quat, np.deg2rad(vector(attrs.pop("euler"))), "xyz")
                    attrs["quat"] = quat
                if "fromto" in attrs:
                    attrs["fromto"] += np.tile(offset - center, 2)
                else:
                    attrs["pos"] += offset
                geom = body.add_geom(**attrs)
                # fromto is already in world coordinates, so skip generator translation.
                if "fromto" not in attrs:
                    geometries.append(TerrainGeometry(geom=geom, color=tuple(attrs["rgba"])))
        visit(root.find("worldbody"), center)
        # First riser at x=-3.75, tires start at x=-2.45. Face west in play.py.
        origin = center + np.array(RACE_ORIGIN)
        return TerrainOutput(origin=origin, geometries=geometries)


def race_terrain():
    return TerrainEntityCfg(terrain_type="generator", max_init_terrain_level=0,
        terrain_generator=TerrainGeneratorCfg(size=(14., 6.), border_width=0.,
            num_rows=1, num_cols=1, curriculum=True, sub_terrains={"race": RaceCourse()}))
