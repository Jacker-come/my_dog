"""Headless deployment simulator checks using a real M3-Blind checkpoint."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from m3.runtime.deploy.scene import Scene, DT
from m3.runtime.deploy.controller import Controller, State
from m3.runtime.deploy.policy import Actor
from m3.runtime.deploy.viewer import Viewer, measured
import glfw


def check(path, cycles, sensors=False):
    torch.set_num_threads(1)
    s = Scene(sensors)
    c = Controller(s, Actor(path))
    v = Viewer(c, path)

    def run(seconds, velocity=(0.,0.,0.)):
        for _ in range(round(seconds / DT)):
            c.step(velocity)
        assert np.isfinite(s.data.qpos).all()
        assert np.all(abs(s.data.qfrc_applied[s.vi]) <= s.limit)

    def press(key, event=glfw.PRESS):
        v.on_key(None, ord(key.upper()), 0, event, 0)

    def rise():
        press("z")
        run(3.)
        assert c.state == State.STAND and c.level(), (c.state, s.q, s.gravity)

    def enable():
        press("c")
        run(.75)
        assert c.state == State.RL and c.level()

    for i in range(cycles):
        if i % 5 == 0:
            press(str(1+(i//5)%3))
        assert c.state == State.PASSIVE and s.contacts()[1]
        press("c")
        assert c.state == State.PASSIVE
        rise()
        enable()
        press("x")
        run(3.5)
        assert c.state == State.PASSIVE and s.contacts()[1], (i,c.state,s.q)
    print(f"Passed {cycles} rise / enable / lie cycles")

    press("1")
    rise()
    enable()
    press("x")
    run(.20)
    assert c.pending and c.stable > .10
    press("x")
    assert not c.pending and c.stable == 0
    press("x")
    run(.20)
    assert c.state == State.RL and c.pending
    run(3.)
    assert c.state == State.PASSIVE
    print("Passed cancellation and fresh support timer")

    for stage in ("up", "stand", "rl", "down"):
        press("1")
        press("z")
        run(1 if stage=="up" else 3)
        if stage == "rl":
            enable()
        if stage == "down":
            press("x")
            run(1)
        press("v")
        press("c")
        run(.1)
        assert c.state == State.DAMPING and not c.command.any()
        press(" ")
        assert c.state == State.PASSIVE and not c.last.any()

    for key in "wsadqe":
        press("3")
        rise()
        enable()
        press(key)
        request = np.array(v.poll_command())
        run(1.7, request)
        actual = np.array(measured(s))
        assert request @ actual > 0, (key, request, actual)
        press(key, glfw.RELEASE)
        run(.22, v.poll_command())
        assert not c.command.any()
        print(key, "target", request, "instantaneous", actual.round(3))
        assert c.state == State.RL
        press(key)
        v.focus(None, False)
        assert not np.any(v.poll_command())
        v.focus(None, True)
    print("Passed damping latch, reset, keyboard and focus checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--sensors", action="store_true", help="Use estimated feedback instead of simulator truth")
    args = parser.parse_args()
    check(args.checkpoint, args.cycles, args.sensors)
