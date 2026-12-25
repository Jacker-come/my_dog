"""VD geometry, reference stance and actuator configuration."""

import functools
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

ASSETS = Path(__file__).resolve().parents[1] / "assets"
LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINTS = tuple(
    f"{leg}-{joint}-joint" for leg in LEGS for joint in ("hip", "thigh", "calf")
)
WHEEL_BODIES = tuple(f"{leg}-foot" for leg in LEGS)
WHEEL_JOINTS = tuple(f"{leg}-foot-joint" for leg in LEGS)
WHEEL_GEOMS = tuple(f"{leg}-foot_collision_0" for leg in LEGS)
BASE_GEOM = "base_collision_0"
WHEEL_RADIUS = 0.07688
WHEEL_HALF_TRACK = 0.19045
FRONT_WHEEL_X = 0.244  # Wheel center in base coordinates at the URDF reference stance.
REAR_WHEEL_X = -0.256  # Wheel center in base coordinates at the URDF reference stance.
WHEEL_TARGET_LIMIT = 24.0  # rad/s, below the URDF limit of 27.873.
LEG_SPEED_LIMIT = 16.76
STAND_HEIGHT = 0.344  # Reference wheel bottom is 0.333 m below the base.
STAND_CALF_OFFSET = 0.1375


@functools.cache
def _import_robot() -> mujoco.MjSpec:
    urdf = ET.parse(ASSETS / "urdf/VD.urdf").getroot()
    ET.SubElement(ET.SubElement(urdf, "mujoco"), "compiler", discardvisual="false")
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
            joint_pos={".*-hip-joint": 0.0, ".*-thigh-joint": 0.8,
                       ".*-calf-joint": -1.5, ".*-foot-joint": 0.0},
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                BuiltinPositionActuatorCfg(
                    target_names_expr=(".*-hip-joint", ".*-thigh-joint"),
                    stiffness=65.0, damping=3.0, effort_limit=40.0, armature=0.015,
                ),
                BuiltinPositionActuatorCfg(
                    target_names_expr=(".*-calf-joint",),
                    stiffness=75.0, damping=3.0, effort_limit=40.0, armature=0.015,
                ),
                BuiltinVelocityActuatorCfg(
                    target_names_expr=WHEEL_JOINTS,
                    damping=2.5, effort_limit=6.47, armature=0.005,
                ),
            ),
            soft_joint_pos_limit_factor=0.9,
        ),
    )
