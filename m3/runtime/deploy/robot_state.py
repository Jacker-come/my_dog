"""The sensor path accepts only encoder, motor torque and IMU samples."""
from dataclasses import dataclass
import numpy as np
from .kinematics import Kinematics
from .contact_estimator import ContactEstimator
from .velocity_estimator import VelocityEstimator
from .posture_estimator import PostureEstimator


@dataclass
class SensorFrame:
    position: np.ndarray
    dq: np.ndarray
    torque: np.ndarray
    quat: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray


class RobotState:
    def __init__(self):
        self.kin = Kinematics()

    def reset(self, frame, folded, dt):
        self.contact = ContactEstimator()
        self.velocity = VelocityEstimator()
        self.posture = PostureEstimator()
        self.folded = folded.copy()
        self.previous = frame
        self.update(frame, dt)

    def update(self, frame, dt):
        old = self.previous
        self.previous = frame
        self.q = frame.position[:12]
        self.dq = frame.dq
        self.gyro = frame.gyro
        k = self.kin
        residual = k.solve(frame, old, dt)
        self.gravity = -k.rot[2]
        self.heights = k.xyz[:, 2]
        self.wheel_x = k.xyz @ k.rot[:, 0]
        self.contact.update(k, residual, dt)
        self.air = self.contact.air
        self.support = self.contact.support
        self.speed = self.velocity.update(k, self.contact, dt)
        self.folded_pose = self.posture.update(self, self.folded, dt)

    def contacts(self):
        return self.contact.touch, self.folded_pose
