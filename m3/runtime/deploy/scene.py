"""Standalone MuJoCo backend. No training terminations and no physical device I/O."""
import math
import mujoco as mj
import numpy as np

from common.replay.race import RACE_SPAWNS
from common.scene.terrain import RACE_MAP
from m3.spec.constants import BASE_GEOM, LEG_JOINTS, WHEEL_GEOMS, WHEEL_JOINTS
from m3.spec.robot import robot_spec

from .motion import LEG_NM, WHEEL_NM
from .model_config import DT, SUBSTEPS, DEFAULT, ACTION_NAMES, JOINTS, TO_MOTOR, TO_POLICY


class Scene:
    def __init__(self, sensors=False):
        spec = mj.MjSpec.from_file(str(RACE_MAP))
        spec.attach(robot_spec(), prefix="", frame=spec.worldbody.add_frame())
        # Allocate dry-friction constraints for unpowered folded joints.
        for name in LEG_JOINTS:
            spec.joint(name).frictionloss = .5
        if sensors:
            spec.body("base").add_site(name="imu", size=(.001,)*3)
            for kind, name in (("ACCELEROMETER", "acc"), ("FRAMEQUAT", "quat")):
                spec.add_sensor(name=name, type=getattr(mj.mjtSensor, "mjSENS_"+kind),
                                objtype=mj.mjtObj.mjOBJ_SITE, objname="imu")
            from .robot_state import RobotState
            self.state = RobotState()
        else:
            self.state = self
        m = self.model = spec.compile()
        m.opt.timestep = DT
        m.opt.iterations = 10
        m.opt.ls_iterations = 16
        self.qi = np.array([m.joint(name).qposadr[0] for name in JOINTS])
        self.vi = np.array([m.joint(name).dofadr[0] for name in JOINTS])
        self.bounds = m.jnt_range[[m.joint(name).id for name in LEG_JOINTS]]
        m.dof_armature[self.vi] = .01
        self.wheels = [m.geom(name).id for name in WHEEL_GEOMS]
        self.belly = m.geom(BASE_GEOM).id
        m.geom_friction[self.wheels, 0] = 1.1
        self.data = mj.MjData(m)
        self.limit = np.repeat([LEG_NM, WHEEL_NM], [12, 4])

    def reset(self, spawn, pose, height):
        m, d = self.model, self.data
        self.air = np.zeros(4)
        mj.mj_resetData(m, d)
        point = RACE_SPAWNS[spawn]
        d.qpos[:7] = [point.x, point.y, height, math.cos(point.yaw/2), 0, 0, math.sin(point.yaw/2)]
        # Allow room for folded hind wheels at the obstacle boundaries.
        d.qpos[0] -= .17 if spawn == 1 else 0.
        d.qpos[1] -= .14 if spawn == 2 else 0.
        d.qpos[self.qi[:12]] = pose
        mj.mj_forward(m, d)
        if self.state is not self:
            self.state.reset(self.frame(), pose, DT)

    def frame(self):
        # mj_step leaves orientation and accelerometer samples at the start
        # of the interval. Encoders and body-local gyro are the end samples.
        # qfrc_applied is a proxy for ideal output torque, not a real sensor.
        from .robot_state import SensorFrame
        d = self.data
        return SensorFrame(d.qpos[self.qi], self.dq, d.qfrc_applied[self.vi],
                           d.sensor("quat").data.copy(), self.gyro.copy(),
                           d.sensor("acc").data.copy())

    @property
    def gyro(self):
        return self.data.qvel[3:6]

    @property
    def speed(self):
        return self.data.qvel[:3]

    @property
    def support(self):
        return self.contacts()[0]

    @property
    def heights(self):
        return self.data.geom_xpos[self.wheels, 2]

    @property
    def wheel_x(self):
        axis = self.data.body("base").xmat.reshape(3, 3)[:, 0]
        return (self.data.geom_xpos[self.wheels] - self.data.qpos[:3]) @ axis

    def set_passive(self, passive):
        self.model.dof_frictionloss[self.vi[:12]] = .5 if passive else 0.

    @property
    def q(self):
        return self.data.qpos[self.qi[:12]]

    @property
    def dq(self):
        return self.data.qvel[self.vi]

    @property
    def gravity(self):
        return -self.data.body("base").xmat.reshape(3,3)[2]

    def contacts(self):
        ids = self.data.contact.geom.ravel()
        return np.array([i in ids for i in self.wheels], dtype=bool), self.belly in ids

    def step(self, q, velocity, kp, kd, wheel_kd):
        dq = self.dq
        tau = np.empty(16)
        tau[:12] = kp * (np.clip(q, *self.bounds.T) - self.q) - kd * dq[:12]
        tau[12:] = wheel_kd * (velocity - dq[12:])
        if not np.isfinite(tau).all():
            raise FloatingPointError("Invalid joint torque")
        self.data.qfrc_applied[self.vi] = np.clip(tau, -self.limit, self.limit)
        mj.mj_step(self.model, self.data)
        self.air = np.where(self.contacts()[0], 0., self.air + DT)

        if self.state is not self:
            self.state.update(self.frame(), DT)
