"""M3 geometry, reference stance and actuator configuration."""

import functools
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .constants import (
    BASE_GEOM, FRONT_WHEEL_X, LEGS, LEG_ACTION_SCALE, LEG_JOINTS, LEG_SPEED_LIMIT,
    REAR_WHEEL_X, STAND_CALF_OFFSET, STAND_HEIGHT, WHEEL_BODIES, WHEEL_GEOMS,
    WHEEL_HALF_TRACK, WHEEL_JOINTS, WHEEL_RADIUS, WHEEL_TARGET_LIMIT,
)

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@functools.cache
def _import_robot() -> mujoco.MjSpec:
    urdf = ET.parse(ASSETS / "urdf/M3.urdf").getroot()
    for element in urdf.findall("mujoco"):
        urdf.remove(element)
    ET.SubElement(
        ET.SubElement(urdf, "mujoco"), "compiler",
        discardvisual="false", balanceinertia="true",
    )
    mesh_assets = {}
    for mesh in urdf.findall(".//mesh"):
        name = Path(mesh.attrib["filename"]).name
        mesh.set("filename", name)
        if name not in mesh_assets:
            mesh_assets[name] = (ASSETS / "meshes" / name).read_bytes()

    spec = mujoco.MjSpec.from_string(ET.tostring(urdf, encoding="unicode"), assets=mesh_assets)
    base = spec.body("base")
    base.add_freejoint(name="floating_base")
    base.add_site(name="stair_probe", pos=(0.18, 0.0, 0.36), size=(0.001, 0.001, 0.001))
    for body in spec.bodies:
        collision_index = 0
        for geom in body.geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
                geom.name = f"{body.name}_visual"
                geom.group = 2
                geom.contype = geom.conaffinity = 0
                continue
            geom.name = f"{body.name}_collision_{collision_index}"
            geom.group = 3
            geom.contype, geom.conaffinity = 1, 0
            if geom.name in WHEEL_GEOMS:
                geom.condim = 3
                geom.priority = 1
                geom.friction = (0.75, 0.005, 0.0001)
            collision_index += 1
    return spec


def robot_spec() -> mujoco.MjSpec:
    return _import_robot().copy()


def robot_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=robot_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, STAND_HEIGHT),
            joint_pos={".*_hip_joint": 0.0, ".*_thigh_joint": 0.8,
                       ".*_calf_joint": -1.5, ".*_foot_joint": 0.0},
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                BuiltinPositionActuatorCfg(
                    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
                    stiffness=100.0, damping=2.5, effort_limit=40.0, armature=0.01,
                ),
                BuiltinPositionActuatorCfg(
                    target_names_expr=(".*_calf_joint",),
                    stiffness=100.0, damping=2.5, effort_limit=40.0, armature=0.01,
                ),
                BuiltinVelocityActuatorCfg(
                    target_names_expr=WHEEL_JOINTS,
                    damping=0.5, effort_limit=6.47, armature=0.01,
                ),
            ),
            soft_joint_pos_limit_factor=0.9,
        ),
    )
