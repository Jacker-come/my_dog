"""Policy-only encoder filtering. Never filter drive feedback or safety checks."""
from math import exp, pi

PROFILE = 'v28_dq_15_20'
LEG_HZ = 15.
WHEEL_HZ = 20.


def gain(hz, dt):
    return 1. - exp(-2.*pi*hz*dt)


class PolicyVelocity:
    def __init__(self, profile, dt):
        if profile not in ('raw', PROFILE):
            raise ValueError(f'Unknown observation profile {profile}')
        self.enabled = profile == PROFILE
        self.leg = gain(LEG_HZ, dt)
        self.wheel = gain(WHEEL_HZ, dt)
        self.value = None

    def update(self, dq):
        if not self.enabled:
            return
        if self.value is None:
            self.value = dq.copy()
        else:
            self.value[:12] += self.leg * (dq[:12] - self.value[:12])
            self.value[12:] += self.wheel * (dq[12:] - self.value[12:])
