"""Inertial prediction with robust wheel-leg odometry updates."""
import numpy as np
from .model_config import WHEEL_RADIUS


class VelocityEstimator:
    def __init__(self):
        self.v = np.zeros(3)
        self.variance = np.full(3, .01)

    def update(self, kin, contacts, dt):
        self.v += kin.data.qacc[:3] * dt
        self.variance += (.7 * dt)**2
        # Velocity of the bottom of a rolling wheel includes upstream leg rotation.
        down = np.array([0., 0., -1.])
        offset = down + kin.axles * kin.axles[:, 2:3]
        offset *= WHEEL_RADIUS / np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), .1)
        omega = kin.data.cvel[kin.model.geom_bodyid[kin.ids], :3]
        odom = -kin.relative_velocity - np.cross(omega, offset)
        innovation = odom - self.v
        weights = contacts.support / (1. + np.sum(innovation**2, axis=1)/.16)
        if weights.sum() > .01:
            noise = np.array([.045, .045, .018])**2 / weights.sum()
            gain = self.variance / (self.variance + noise)
            self.v += gain * (weights @ innovation) / weights.sum()
            self.variance *= 1. - gain
        return self.v
