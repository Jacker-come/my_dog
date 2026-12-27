"""Keyboard-independent posture and locomotion state machine for M3 simulation."""
from enum import Enum, auto

import numpy as np

from .model_config import WHEEL_RADIUS, LEG_ACTION_SCALE, WHEEL_TARGET_LIMIT, STAND_CALF_OFFSET
from .model_config import DEFAULT, DT, SUBSTEPS, TO_MOTOR, TO_POLICY, TURN_THRESHOLD
from .history import History
from .motion import ramp, slew, LEG_RATE, WHEEL_RATE, RISE_SECONDS, ACTION_ALPHA, HIP_TRAVEL


class State(Enum):
    PASSIVE = auto()
    GET_UP = auto()
    STAND = auto()
    RL = auto()
    GET_DOWN = auto()
    DAMPING = auto()


FOLDED = np.tile([0., 3.04, -2.42], 4)
PARK = DEFAULT + np.tile([0., 0., STAND_CALF_OFFSET], 4)
DURATION = 2.


def curve(fraction):
    t = min(1., max(0., fraction))
    return t**3 * (10. + t * (-15. + 6.*t))


class Controller:
    gait_trace = None
    def __init__(self, scene, actor, spawn=1):
        self.scene, self.actor = scene, actor
        self.reset(spawn)

    def enter(self, state):
        self.state = state
        self.elapsed = self.stable = 0.
        self.start = self.scene.state.q
        self.pending = False
        self.note = ""
        self.command = np.zeros(3)
        self.wheel = np.zeros(4)
        self.target = self.start.copy()
        self.scene.set_passive(state == State.PASSIVE)
        if state == State.STAND:
            self.history = History(getattr(self.actor, "turn_threshold", TURN_THRESHOLD), getattr(self.actor, "profile", "raw"))
            self.last = np.zeros(16)
        if state == State.RL:
            self.await_motion = True
            self.duration = RISE_SECONDS
            self.target = DEFAULT.copy()
            self.filtered = self.target.copy()
            self.goal = self.target.copy()
            self.rest_profile = self.scene.state.heights.copy()
            self.wheel_goal = self.wheel.copy()
            self.park = 0.
            self.quiet = 0.
        if state == State.DAMPING:
            self.note = "Protection latched - SPACE to reset"

    def reset(self, spawn):
        self.spawn = spawn
        self.scene.reset(spawn, FOLDED, .003)
        self.enter(State.PASSIVE)
        self.history = History(getattr(self.actor, "turn_threshold", TURN_THRESHOLD), getattr(self.actor, "profile", "raw"))
        self.last = np.zeros(16)
        self.tick = 0
        self.lie = FOLDED.copy()
        self.previous_x = None
        self.recover = False
        self.park = self.quiet = 0.


        for _ in range(140):
            self.scene.step(DEFAULT, 0, 0, 0, 0)

    def request(self, key):
        if key == "v":
            self.enter(State.DAMPING)
        elif key == "z" and self.state == State.PASSIVE:
            if getattr(self, "relaxed_getup", False) or (
                    self.scene.state.contacts()[1] and self.scene.state.gravity[2] < -.97
                    and np.max(abs(self.scene.state.q-FOLDED)) < .4):
                self.lie = self.scene.state.q
                self.enter(State.GET_UP)
            else:
                self.note = "Check folded pose - SPACE to reset"
        elif key == "c" and self.state == State.STAND and self.elapsed >= .12:
            self.enter(State.RL)
        elif key == "x" and self.state in (State.GET_UP, State.STAND, State.RL):
            # Finish a rise before reversing. Do not fold on a slope or step.
            self.pending = not self.pending
            if self.state != State.GET_UP:
                self.stable = 0.
            self.note = "Waiting for level support - X cancels" if self.pending else ""

    def fold_complete(self):
        s = self.scene.state
        return s.contacts()[1] and np.linalg.norm(s.speed) < .1

    def stand_ready(self):
        return self.level() and np.max(abs(self.scene.state.q - DEFAULT)) < .15

    def level(self):
        s = self.scene.state
        return (s.gravity[2] < -.9945 and np.ptp(s.heights) < .03
                and s.support.sum() >= 3 and np.linalg.norm(s.speed[:2]) < .09
                and np.linalg.norm(s.gyro) < .35)

    def at_standing_support(self):
        # Relative wheel heights reject steps while tolerating a fixed FK bias.
        s = self.scene.state
        return (s.gravity[2] < -.9945 and s.support.all()
                and np.linalg.norm(s.speed[:2]) < .09
                and np.linalg.norm(s.gyro) < .35
                and np.ptp(s.heights - self.rest_profile) < .03)

    def can_park(self):
        # After climbing, the actor can keep the nose up on level ground.
        # Require all wheels supported for this extra entry path only.
        if self.level() or self.at_standing_support():
            return True
        s = self.scene.state
        # Use hysteresis after stable support is established. Never extend
        # the relaxed exit criteria to new stand or transfer requests.
        if self.park > 1e-6 and not self.recover:
            return (s.gravity[2] < -.99 and s.support.sum() >= 3
                    and min(np.ptp(s.heights), np.ptp(s.heights-self.rest_profile)) < .045
                    and np.linalg.norm(s.speed[:2]) < .15 and np.linalg.norm(s.gyro) < .55)
        if self.park > 1e-6 and self.recover:
            return (s.gravity[2] < -.96 and np.ptp(s.heights) < .025
                    and s.support.sum() >= 3 and np.linalg.norm(s.speed[:2]) < .18)
        return (s.gravity[2] < -.96 and np.ptp(s.heights) < .015
                and s.support.all() and np.linalg.norm(s.speed[:2]) < .09
                and np.linalg.norm(s.gyro) < .35)

    def policy_step(self):
        obs = self.history.observe(self.scene.state, self.command, self.last)
        if hasattr(self.actor, "infer_numpy"):
            act = self.actor.infer_numpy(obs)[0]
        else:
            import torch
            with torch.inference_mode():
                act = self.actor(torch.from_numpy(obs)).numpy()[0]
        if self.gait_trace is not None:
            self.trace_input = obs, act
        if not np.isfinite(act).all():
            self.enter(State.DAMPING)
            return
        if self.state == State.STAND:
            self.target = DEFAULT
            return
        if self.await_motion:
            if np.max(abs(self.command)) <= .03:
                self.target = DEFAULT
                return
            self.await_motion = False
            self.motion_start = self.elapsed
            side = abs(self.command[0]) <= .001 and abs(self.command[2]) <= .001
            self.duration = getattr(self.actor,"lateral_handover",RISE_SECONDS) if side else RISE_SECONDS
        u = curve((self.elapsed-self.motion_start) / self.duration)
        # Preserve the loaded PD target: starting from measured angles drops support torque.
        previous_target = self.target
        motor = act[TO_MOTOR]
        self.target = DEFAULT + u * LEG_ACTION_SCALE * motor[:12]
        self.target[::3] = np.clip(self.target[::3], -HIP_TRAVEL, HIP_TRAVEL)
        self.wheel = u * WHEEL_TARGET_LIMIT * motor[12:]
        # Precision policies learn zero-command balance. The one-time
        # handover above stays complete even when the operator releases.
        if getattr(self.actor, "task", None) == "M3-Precision":
            return
        idle = np.max(abs(self.command)) <= .03
        self.quiet = self.quiet + DT*SUBSTEPS if idle and self.can_park() else 0.
        if self.quiet >= .12:
            if self.park <= 1e-6:
                self.recover = not (self.level() or self.at_standing_support())
                self.park_start = previous_target.copy()
            duration = 1.15 if self.recover else .75
            self.park = min(1., self.park + DT*SUBSTEPS/duration)
        elif not self.quiet:
            self.park = max(0., self.park - DT*SUBSTEPS/.5)
        # Return to the loaded standing target on level support, not a
        # permanently oscillating zero-command policy. Keep terrain recovery.
        rest = PARK if self.recover else DEFAULT
        self.target += curve(self.park) * (rest - self.target)
        self.wheel *= 1 - self.park
        # A fixed start avoids following oscillating policy targets during settling.
        if not self.recover and self.quiet >= .12 and self.park > 0:
            self.target = self.park_start + curve(self.park)*(DEFAULT-self.park_start)
        if self.recover and self.quiet >= .12 and self.park > 0:
            self.target = self.park_start + curve(self.park)*(PARK-self.park_start)
            self.wheel[:] = 0.


    def step(self, velocity=(0., 0., 0.)):
        s = self.scene.state
        if not all(np.isfinite(v).all() for v in (s.q, s.dq, s.gyro, s.gravity, s.speed)):
            raise FloatingPointError("Nonfinite simulation state")
        if self.state in (State.STAND, State.RL):
            if s.gravity[2] > -.574 or s.contacts()[1]:
                self.enter(State.DAMPING)
            elif self.pending:
                self.stable = self.stable + DT if self.level() else 0.
                if self.stable >= .30:
                    self.enter(State.GET_DOWN)

        if self.state == State.RL and self.elapsed >= .5 and not self.pending:
            self.command = ramp(self.command, velocity)
        else:
            self.command[:] = 0.
        if self.state in (State.STAND, State.RL):
            self.history.velocity.update(s.dq)
        if self.tick % SUBSTEPS == 0 and self.state in (State.STAND, State.RL):
            old_target, old_wheel = self.target, self.wheel
            self.policy_step()
            pre_filter = self.target
            if self.state == State.RL:
                self.filtered += ACTION_ALPHA * (self.target - self.filtered)
                self.goal, self.wheel_goal = self.filtered.copy(), self.wheel
                self.target, self.wheel = old_target, old_wheel

        state = self.state
        kp, kd, wk = 100., 5., .5
        if state == State.PASSIVE:
            kp = kd = wk = 0.
        elif state == State.DAMPING:
            kp, kd = 0., 2.5
        elif state in (State.GET_UP, State.GET_DOWN):
            end = DEFAULT if state == State.GET_UP else self.lie
            self.target = self.start + curve(self.elapsed / DURATION) * (end - self.start)
        elif state == State.RL:
            kd -= 2.5 * curve(self.elapsed/.5)
            self.target = slew(self.target, self.goal, LEG_RATE)
            self.wheel = slew(self.wheel, self.wheel_goal, WHEEL_RATE)
            # History follows the last commanded targets, not the unclamped actor.
            self.last[:12] = ((self.target-DEFAULT)/LEG_ACTION_SCALE)[TO_POLICY[:12]]
            self.last[12:] = self.wheel[[i-12 for i in TO_POLICY[12:]]] / WHEEL_TARGET_LIMIT
        elif state == State.STAND:
            self.target = DEFAULT
        # Compensate tire rolling induced by the folding leg, only during
        # posture changes. The RL controller always owns motion commands.
        wheel = self.wheel
        if state in (State.GET_UP, State.GET_DOWN):
            x = s.wheel_x
            if self.previous_x is not None:
                pitch_rate = s.dq[:12].reshape(4, 3)[:, 1:].sum(1)
                wheel = np.clip((x-self.previous_x)/(DT*WHEEL_RADIUS) - pitch_rate,
                                -WHEEL_TARGET_LIMIT, WHEEL_TARGET_LIMIT)
            self.previous_x = x
        else:
            self.previous_x = None
        if self.gait_trace is not None and self.tick % SUBSTEPS == 0 and state in (State.STAND, State.RL):
            self.gait_trace.add(self, velocity, *self.trace_input, pre_filter)
        self.scene.step(self.target, wheel, kp, kd, wk)
        self.tick += 1
        self.elapsed += DT
        if state in (State.GET_UP, State.GET_DOWN):
            if s.gravity[2] > -.80 or self.elapsed > DURATION + 2.:
                self.enter(State.DAMPING)
            elif self.elapsed >= DURATION:
                if state == State.GET_UP:
                    ok = self.stand_ready()
                    self.stable = self.stable + DT if ok else 0.
                    if self.stable >= .20:
                        pending = self.pending
                        self.enter(State.STAND)
                        self.pending = pending
                elif self.fold_complete():
                    self.enter(State.PASSIVE)

