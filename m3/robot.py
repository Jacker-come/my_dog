"""M3 geometry, reference stance and actuator configuration."""

import functools
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

ASSETS = Path(__file__).resolve().parent / "assets"
LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINTS = tuple(
    f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")
)
WHEEL_BODIES = tuple(f"{leg}_foot" for leg in LEGS)
WHEEL_JOINTS = tuple(f"{leg}_foot_joint" for leg in LEGS)
WHEEL_GEOMS = tuple(f"{leg}_foot_collision_0" for leg in LEGS)
BASE_GEOM = "base_collision_0"
WHEEL_RADIUS = 0.07
WHEEL_HALF_TRACK = 0.21054
FRONT_WHEEL_X = 0.25049  # Wheel center in base coordinates at the URDF reference stance.
REAR_WHEEL_X = -0.25686
WHEEL_TARGET_LIMIT = 10.0  # rad/s, matching the M3 deployment velocity action scale.
LEG_SPEED_LIMIT = 16.76
STAND_HEIGHT = 0.36  # Reference wheel bottom is 0.3257 m below the base.
LEG_ACTION_SCALE = 0.5  # matches VD-scale leg authority under PPO clip_actions=1.0
STAND_CALF_OFFSET = 0.28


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
