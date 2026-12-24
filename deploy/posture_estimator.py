"""A folded-pose proxy, not a physical belly switch."""
import numpy as np
from .model_config import WHEEL_RADIUS


class PostureEstimator:
    def __init__(self):
        self.time = 0.

    def update(self, state, folded, dt):
        close = np.max(abs(state.q - folded)) < .38
        low = WHEEL_RADIUS - state.heights.min() < .13
        quiet = np.linalg.norm(state.gyro) < .35 and np.max(abs(state.dq[:12])) < .65
        self.time = self.time + dt if close and low and quiet and state.gravity[2] < -.95 else 0.
        return self.time >= .075
