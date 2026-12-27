"""Pass velocity targets and episode reset requests to a playback process."""

import json
import os
import time
from pathlib import Path

COMMAND_FILE = "ROBOT_REPLAY_COMMAND_FILE"
FOLLOW_CAMERA = "ROBOT_REPLAY_FOLLOW_CAMERA"
DEFAULT_VELOCITY = (0.2, 0.0, 0.0)


def parse_velocity(values):
    try:
        x, y, yaw = map(float, values)
    except (TypeError, ValueError) as error:
        raise ValueError("请输入前后、左右和转向三项数值。") from error
    if not all(-2.0 <= value <= 2.0 for value in (x, y, yaw)):
        raise ValueError("每一项速度都需要是 −2 到 2 之间的数字。")
    return x, y, yaw


def write_velocity(path, velocity):
    pending = path.with_suffix(".tmp")
    try:
        pending.write_text(json.dumps(velocity), encoding="utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def reset_request_path(command_file):
    return command_file.with_suffix(".reset")


def write_reset_request(command_file, spawn=None):
    path = reset_request_path(command_file)
    pending = path.with_suffix(".reset.tmp")
    try:
        pending.write_text(json.dumps({"spawn":spawn}),encoding="utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class ReplayControl:
    def __init__(self, path, lateral=True):
        self.path = path
        self.lateral = lateral
        self.follow_camera = os.environ.get(FOLLOW_CAMERA) == "1"
        self.velocity = DEFAULT_VELOCITY
        self._next_read = 0.0
        self._announced = None
        self._tensor = None
        self.reset_spawn = None

    @classmethod
    def from_environment(cls, lateral=True):
        path = os.environ.get(COMMAND_FILE)
        return cls(Path(path), lateral=lateral) if path else None

    def consume_reset_request(self):
        path = reset_request_path(self.path)
        try:
            text = path.read_text(encoding="utf-8")
            path.unlink()
        except FileNotFoundError:
            return False
        self.reset_spawn = None
        try:
            payload = json.loads(text) if text.strip() else {}
            spawn = payload.get("spawn")
            if spawn in (1,2,3):
                self.reset_spawn = spawn
        except (ValueError,AttributeError):
            pass
        self._next_read = 0.0
        print("[replay] 已收到回合重置请求。",flush=True)
        return True

    def apply(self, commands, rows=slice(None)):
        now = time.monotonic()
        if now >= self._next_read:
            self._next_read = now + 0.05
            try:
                x, y, yaw = parse_velocity(json.loads(self.path.read_text(encoding="utf-8")))
                self.velocity = (x, y if self.lateral else 0.0, yaw)
            except (OSError, ValueError):
                pass  # Hold the last valid target across transient read failures.
        if self._announced != self.velocity:
            x, y, yaw = self.velocity
            self._tensor = commands.new_tensor(self.velocity)
            self._announced = self.velocity
            lateral = f" · 左右 {y:+.2f} m/s" if self.lateral else ""
            print(f"[replay] 已接收 · 前后 {x:+.2f} m/s{lateral} · 转向 {yaw:+.2f} rad/s",
                  flush=True)
        commands[rows, :3] = self._tensor

    def attach_isaac(self, env):
        callback = env._post_physics_step_callback
        check_termination = env.check_termination

        def resample(env_ids):
            self.apply(env.commands, env_ids)

        def update():
            callback()
            self.apply(env.commands)

        def check_controlled():
            check_termination()
            if self.consume_reset_request():
                env.reset_buf.fill_(True)

        env._resample_commands = resample
        env._post_physics_step_callback = update
        env.check_termination = check_controlled
        self.apply(env.commands)

    def attach_command_manager(self, manager, name, command_filter=None):
        commands = manager.get_command(name)
        compute, reset = manager.compute, manager.reset

        def compute_controlled(*args, **kwargs):
            compute(*args, **kwargs)
            self.apply(commands)
            if command_filter is not None:
                command_filter(commands)

        def reset_controlled(*args, **kwargs):
            result = reset(*args, **kwargs)
            self.apply(commands)
            return result

        manager.compute = compute_controlled
        manager.reset = reset_controlled
        self.apply(commands)

    def attach_mjlab(self, env, command_filter=None, reset_handler=None):
        self.attach_command_manager(env.command_manager, "twist", command_filter)
        manager = env.termination_manager
        compute = manager.compute

        def compute_controlled():
            dones = compute()
            if self.consume_reset_request():
                if reset_handler is not None:
                    reset_handler(self.reset_spawn)
                manager.terminated.fill_(True)
                dones.fill_(True)
            return dones

        manager.compute = compute_controlled
        if not self.follow_camera:
            viewer = env.cfg.viewer
            viewer.origin_type = viewer.OriginType.WORLD
            x, y, z = env.scene.env_origins[viewer.env_idx].tolist()
            viewer.lookat = (x, y, z + 0.3)
