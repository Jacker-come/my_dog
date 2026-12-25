"""Isolated URDF dynamics. No course, absolute position or simulated contacts."""
import mujoco as mj
import numpy as np
from .model_config import ROOT, JOINTS, WHEEL_GEOMS


class Kinematics:
    def __init__(self):
        if (ROOT/"frozen.json").exists():
            m = mj.MjModel.from_binary_path(str(ROOT/"m3.mjb"))
        else:
            from m3.spec.robot import robot_spec
            m = robot_spec().compile()
        self.model = m
        self.data = mj.MjData(m)
        self.qi = [m.joint(n).qposadr[0] for n in JOINTS]
        self.vi = [m.joint(n).dofadr[0] for n in JOINTS]
        m.dof_armature[self.vi] = .01
        self.ids = [m.geom(n).id for n in WHEEL_GEOMS]
        self.jac = np.zeros((4, 3, m.nv))
        self.tau = np.zeros(m.nv)

    def solve(self, frame, old, dt):
        m, d = self.model, self.data
        # Pair the beginning-of-interval IMU sample with the previous encoders.
        d.qpos[3:7] = frame.quat
        d.qpos[self.qi] = old.position
        d.qvel[3:6] = old.gyro
        d.qvel[self.vi] = old.dq
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        self.rot = d.body("base").xmat.reshape(3, 3)
        self.xyz = d.geom_xpos[self.ids]
        self.axles = d.xaxis[m.dof_jntid[self.vi[12:]]]
        d.qacc[:3] = self.rot @ frame.accel + m.opt.gravity
        d.qacc[3:6] = (frame.gyro - old.gyro) / dt
        d.qacc[self.vi] = (frame.dq - old.dq) / dt
        mj.mj_rne(m, d, 1, self.tau)
        # mj_rne excludes reflected rotor inertia.
        self.tau += m.dof_armature * d.qacc
        for j, geom in enumerate(self.ids):
            mj.mj_jacGeom(m, d, self.jac[j], None, geom)
        self.relative_velocity = self.jac @ d.qvel
        self.leg_jac = self.jac[np.arange(4)[:,None], :, np.array(self.vi[:12]).reshape(4,3)]
        return self.tau[self.vi] - frame.torque
