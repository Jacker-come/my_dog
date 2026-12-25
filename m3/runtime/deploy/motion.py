"""M3 commissioning limits in physical joint order. No device I/O."""
import numpy as np
from .model_config import DT

# Full-scale inputs from Xbox and the replay keyboard.
INPUT = np.array([.30,.30,.60])
MAX_CMD = np.array([.30,.30,.30])
ACTION_ALPHA = .65  # 50 Hz leg-target EMA, current sample weight
HIP_TRAVEL = .30  # rad, maximum policy displacement from nominal hip targets
RISE_SECONDS = 1.
RELEASE_SECONDS = .20
LEG_RATE = 6.0       # rad/s per target, evaluated at the 400 Hz servo rate
WHEEL_RATE = 50.0    # rad/s²
LEG_NM = 40.
WHEEL_NM = 6.47

def ramp(current, requested):
    v = np.asarray(requested, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError('invalid motion command')
    goal = np.clip(v / INPUT, -1., 1.) * MAX_CMD
    # Brake to zero before changing sign. Never coast through zero.
    braking = (goal*current < 0) | (abs(goal) < abs(current))
    goal[goal*current < 0] = 0.
    delta = MAX_CMD * DT / np.where(braking, RELEASE_SECONDS, RISE_SECONDS)
    return current + np.clip(goal-current, -delta, delta)

def slew(previous, requested, rate):
    return previous + np.clip(requested-previous, -rate*DT, rate*DT)
