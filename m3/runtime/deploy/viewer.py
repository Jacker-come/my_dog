"""A GLFW window owns its keyboard; no global shortcuts or X11 grabs."""
import json
import math
import os
from pathlib import Path
import time

import glfw
import mujoco as mj
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from .controller import State, DURATION
from common.replay.path_trace import PathTrace
from .scene import DT, SUBSTEPS


def measured(scene):
    rot = scene.data.body("base").xmat.reshape(3, 3)
    yaw = math.atan2(rot[1, 0], rot[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = scene.data.qvel[:2]
    return (c*x+s*y, c*y-s*x, rot[2] @ scene.data.qvel[3:6])


def log_estimates(scene, writers, tick):
    """Diagnostic channel only. Match frame and units for both curves."""
    for writer, state in zip(writers, (scene, scene.state)):
        for axis, speed in zip("xyz", state.speed):
            writer.add_scalar("Estimator/velocity_"+axis, speed, tick)
        for i, leg in enumerate(("FL", "FR", "RL", "RR")):
            writer.add_scalar("Estimator/contact_"+leg, float(state.contacts()[0][i]), tick)
            writer.add_scalar("Estimator/air_time_"+leg, state.air[i], tick)
    e = scene.state
    dh = e.heights - scene.heights
    writers[1].add_scalar("Estimator/wheel_height_error_mm", np.mean(abs(dh-dh.mean()))*1000, tick)
    writers[1].add_scalar("Estimator/air_time_error_ms", np.mean(abs(e.air-scene.air))*1000, tick)


class Viewer:
    def __init__(self, controller, checkpoint, follow=False):
        self.robot = controller
        self.path_trace = PathTrace()
        self.scene = controller.scene
        self.mode = "SENSORS" if self.scene.state is not self.scene else "TRUTH"
        self.follow = follow
        self.keys = set()
        self.velocity = np.zeros(3)
        self.external = os.getenv("ROBOT_REPLAY_COMMAND_FILE")
        self.modified = None
        self.camera = mj.MjvCamera()
        self.recenter()
        self.checkpoint = checkpoint
        self.focused = True
        self.ignore_input()

    def recenter(self):
        self.camera.lookat[:] = self.scene.data.qpos[:3]
        self.camera.lookat[2] = .22
        self.camera.distance = 2.25
        self.camera.elevation = -25
        self.camera.azimuth = (135, -130, 50)[self.robot.spawn-1]

    def ignore_input(self):
        self.keys.clear()
        self.velocity[:] = 0
        if self.external:
            try:
                self.modified = Path(self.external).stat().st_mtime_ns
            except OSError:
                pass

    def focus(self, window, focused):
        self.focused = bool(focused)
        self.ignore_input()

    def reset(self, spawn):
        self.ignore_input()
        self.path_trace.reset()
        self.robot.reset(spawn)
        self.recenter()

    def on_key(self, window, key, scancode, action, mods):
        if action == glfw.REPEAT:
            return
        if action == glfw.RELEASE:
            self.keys.discard(key)
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key in (49, 50, 51, glfw.KEY_SPACE):
            self.reset(self.robot.spawn if key == glfw.KEY_SPACE else key-48)
        elif key in map(ord, "ZCXV"):
            self.ignore_input()
            self.robot.request(chr(key).lower())
        elif key in map(ord, "WASDQE") and self.robot.state == State.RL:
            self.velocity[:] = 0
            self.keys.add(key)

    def poll_command(self):
        if self.external:
            path = Path(self.external)
            try:
                request = path.with_suffix(".reset")
                if request.exists():
                    spawn = json.loads(request.read_text()).get("spawn")
                    request.unlink(missing_ok=True)
                    self.reset(spawn if spawn in (1,2,3) else self.robot.spawn)
                stamp = path.stat().st_mtime_ns
                if stamp != self.modified:
                    value = np.array(json.loads(path.read_text()), dtype=float)
                    if value.shape == (3,) and np.isfinite(value).all():
                        self.velocity[:] = value if self.robot.state == State.RL and self.focused else 0.
                    self.modified = stamp
            except (OSError, ValueError, TypeError):
                self.velocity[:] = 0.
        if not self.keys:
            return self.velocity
        w,a,s,d,q,e = [int(ord(k) in self.keys) for k in "WASDQE"]
        v = .3 / max(1., math.hypot(w-s, a-d))
        return (v*(w-s), v*(a-d), .6*(q-e))

    def mouse(self, window, x, y):
        dx, dy = x-self.x, y-self.y
        self.x, self.y = x, y
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            mode = mj.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT):
            mode = mj.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        height = max(1, glfw.get_window_size(window)[1])
        mj.mjv_moveCamera(self.scene.model, mode, dx/height, dy/height, self.camera)

    def draw(self, window, context, opt):
        c, s = self.robot, self.scene
        if self.follow:
            self.camera.lookat[:] = s.data.qpos[:3]
        view = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
        mj.mjv_updateScene(s.model, s.data, opt, None, self.camera, mj.mjtCatBit.mjCAT_ALL, self.scn)
        mj.mjr_render(view, self.scn, context)
        status = c.state.name
        if c.state in (State.GET_UP, State.GET_DOWN):
            status += f"  {min(100,c.elapsed/DURATION*100):.0f}%"
        if c.state == State.RL and c.park >= .99:
            status += " / HOLD"
        if c.state == State.RL and c.pending:
            status += " / STOPPING"
        color = {State.DAMPING:(.72,.12,.12),State.STAND:(.1,.32,.7),
                 State.RL:(.04,.45,.29),State.PASSIVE:(.22,.26,.31)}.get(c.state,(.7,.38,.02))
        mj.mjr_label(mj.MjrRect(10,view.height-44,320,34), 0, f"M3   /   {status}", *color, 1., 1., 1., 1., context)
        g = s.gravity
        r = s.data.body("base").xmat.reshape(3,3)
        angles = np.degrees([math.atan2(-g[1], -g[2]), math.asin(np.clip(g[0],-1,1)), math.atan2(r[1,0],r[0,0])])
        def triple(values):
            return "  ".join(f"{x:+.2f}" for x in values)
        info = (f"\n\n{self.checkpoint.name}   /   spawn {c.spawn}\n"
                f"Target   {triple(c.command)}\nActual   {triple(measured(s))}\n"
                f"R/P/Y    {triple(angles)}\nFL FR RL RR   " +
                "   ".join(str(int(v)) for v in s.contacts()[0]) +
                "\nPD 400 Hz    Policy 50 Hz\n" + c.note)
        if s.state is not s:
            info += "\nEst. contact   " + "   ".join(str(int(v)) for v in s.state.contacts()[0])
        mj.mjr_overlay(0, mj.mjtGridPos.mjGRID_TOPLEFT, view, info, "", context)
        mj.mjr_overlay(0, mj.mjtGridPos.mjGRID_BOTTOMLEFT, view,
                       "Z Rise   C Enable RL   X Lie down   V Damping\nWASD Move   QE Turn   1/2/3 Spawn   Space Reset   Esc Exit", "", context)
        glfw.swap_buffers(window)

    def run(self, frames=None):
        if not glfw.init():
            raise RuntimeError("GLFW 初始化失败，请在图形桌面中启动")
        window = glfw.create_window(1200, 780, f"M3 | Control simulation | {self.mode}", None, None)
        if not window:
            glfw.terminate()
            raise RuntimeError("无法创建 OpenGL 窗口")
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        model = self.scene.model
        self.scn = mj.MjvScene(model, maxgeom=4000)
        opt = mj.MjvOption()
        opt.geomgroup[3] = 0
        context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        self.x,self.y = glfw.get_cursor_pos(window)
        glfw.set_key_callback(window, self.on_key)
        glfw.set_window_focus_callback(window,self.focus)
        glfw.set_cursor_pos_callback(window,self.mouse)
        def zoom(window, dx, dy):
            self.camera.distance = np.clip(self.camera.distance * math.exp(-.12*dy), .15, 40.)
        glfw.set_scroll_callback(window, zoom)
        folder = self.checkpoint.parent / "tracking" / f"sim_{self.mode.lower()}_{self.checkpoint.stem}_{time.time_ns()}"
        writers = [SummaryWriter(str(folder/name), flush_secs=2) for name in ("target","actual")]
        if self.scene.state is not self.scene:
            writers.append(SummaryWriter(str(folder/"estimated"), flush_secs=2))
        print(f"[tracking] {folder}", flush=True)
        count = 0
        last = None
        now = time.monotonic()
        render = now
        try:
            while not glfw.window_should_close(window):
                glfw.poll_events()
                velocity = self.poll_command()
                wall = time.monotonic()
                now = max(now, wall-.05)
                while now <= wall:
                    self.robot.step(velocity)
                    if self.robot.state != last:
                        last = self.robot.state
                        print(f"[replay] M3 · {self.mode} · {last.name} · Z 起立 / C 接管 / X 趴下 / V 阻尼", flush=True)
                    count += 1
                    if count % (2*SUBSTEPS) == 0:
                        for writer, values in zip(writers, (self.robot.command, measured(self.scene))):
                            for name, value in zip(("vx_m_s","vy_m_s","yaw_rad_s"), values):
                                writer.add_scalar("Tracking/"+name, value, count//SUBSTEPS)
                        R = self.scene.data.body("base").xmat.reshape(3,3)
                        self.path_trace.record(writers[1], count//SUBSTEPS, self.robot.command,
                            self.scene.data.qpos[:2], math.atan2(R[1,0],R[0,0]),
                            math.atan2(R[2,1],R[2,2]), -math.asin(np.clip(R[2,0],-1,1)),
                            self.scene.dq[12:], self.robot.wheel)
                        if len(writers) == 3:
                            log_estimates(self.scene, writers[1:], count//SUBSTEPS)
                    now += DT
                if wall >= render:
                    self.draw(window, context, opt)
                    render = wall + 1/60
                    if frames is not None:
                        frames -= 1
                        if not frames:
                            break
                glfw.wait_events_timeout(.002)
        finally:
            for writer in writers:
                writer.close()
            context.free()
            glfw.destroy_window(window)
            glfw.terminate()

