"""Five-frame, term-major numpy observation builder shared with Jetson."""
from collections import deque
from .sensor_filter import PolicyVelocity
import numpy as np
from .model_config import STEP_PERIOD, TURN_THRESHOLD, DEFAULT, DT, SUBSTEPS


class History:
    def __init__(self, turn_threshold=TURN_THRESHOLD, profile='raw'):
        self.velocity = PolicyVelocity(profile, DT)
        self.turn_threshold = turn_threshold
        self.samples = deque(maxlen=5)
        self.tick = 0

    def observe(self, scene, cmd, last):
        contact, _ = scene.contacts()
        angle = self.tick * DT * SUBSTEPS * 2*np.pi / STEP_PERIOD
        self.tick += 1
        phase = np.array([np.sin(angle), np.cos(angle)])
        if abs(cmd[1]) <= .05 and abs(cmd[2]) <= self.turn_threshold:
            phase[:] = 0
        dq = scene.dq if self.velocity.value is None else self.velocity.value
        sample = (scene.gyro.copy()*.25, scene.gravity, cmd.copy(),
                  scene.q - DEFAULT, dq[:12]*.1, dq[12:]*.05, last.copy(),
                  contact, np.clip(scene.air/.25, 0., 2.), phase)
        self.samples.append(sample)
        while len(self.samples) < 5:
            self.samples.append(sample)
        return np.concatenate([np.concatenate(term) for term in zip(*self.samples)]).astype(np.float32).reshape(1,315)
