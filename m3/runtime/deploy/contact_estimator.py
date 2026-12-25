"""Infer external loads from inverse dynamics and measured motor torque."""
import numpy as np


class ContactEstimator:
    def __init__(self):
        self.touch = np.zeros(4, bool)
        self.air = np.zeros(4)

    def update(self, kin, residual, dt):
        # Remove the axle moment shared by the wheel and its upstream joints.
        m, d = kin.model, kin.data
        axes = d.xaxis[m.dof_jntid[kin.vi[:12]]].reshape(4, 3, 3)
        tau = residual[:12].reshape(4, 3) - (axes @ kin.axles[..., None])[..., 0] * residual[12:, None]
        jt = kin.leg_jac
        j = jt.transpose(0, 2, 1)
        self.force = np.linalg.solve(j @ jt + .012**2 * np.eye(3), j @ tau[..., None])[..., 0]
        load = np.linalg.norm(self.force, axis=1)
        self.confidence = np.clip((load - 1.) / 5., 0., 1.)
        self.touch = load > np.where(self.touch, 1.5, 3.)
        self.support = self.touch & (self.force[:, 2] > 4.)
        self.air = np.where(self.touch, 0., self.air + dt)
