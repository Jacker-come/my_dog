"""The obstacle-course replay and its three manual respawn locations."""
from dataclasses import dataclass
import math

import torch
from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.base import ViewerAction

from ..scene.terms import COMMAND
from ..scene.terrain import RACE_ORIGIN, race_terrain


@dataclass(frozen=True)
class RaceSpawn:
    label: str
    x: float
    y: float
    yaw: float


RACE_SPAWNS = {
    1: RaceSpawn("楼梯前", -2.85, -1.90, math.pi),
    2: RaceSpawn("斜坡前", -5.95, -0.05, -math.pi/2),
    3: RaceSpawn("坑区入口前", -5.85, -0.10, math.pi/2),
}


def spawn_position(env, key):
    point = RACE_SPAWNS[key]
    offset = env.scene.env_origins[0]-env.scene.env_origins.new_tensor(RACE_ORIGIN)
    return offset+offset.new_tensor((point.x, point.y, 0.))


def reset_race_pose(env, env_ids, spawn=1):
    key = getattr(env, "race_spawn", spawn)
    point = RACE_SPAWNS[key]
    robot = env.scene["robot"]
    state = robot.data.default_root_state[env_ids].clone()
    offset = env.scene.env_origins[env_ids]-state.new_tensor(RACE_ORIGIN)
    state[:,:3] += offset+state.new_tensor((point.x, point.y, 0.))
    state[:,3:7] = state.new_tensor((math.cos(point.yaw/2),0.,0.,math.sin(point.yaw/2)))
    state[:,7:] = 0.
    robot.write_root_link_pose_to_sim(state[:,:7],env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(state[:,7:],env_ids=env_ids)


def configure_race_replay(cfg, spawn=1):
    cfg.scene.terrain = race_terrain()
    cfg.events["reset_base"].func = reset_race_pose
    cfg.events["reset_base"].params = {"spawn":spawn}
    cfg.commands[COMMAND].stair_scene = False
    for name in ("pit_boundary","missed_stair_corridor","stair_course_finished","stalled_on_stairs"):
        cfg.terminations.pop(name,None)
    cfg.viewer.origin_type = cfg.viewer.OriginType.WORLD
    point = RACE_SPAWNS[spawn]
    cfg.viewer.lookat = (point.x,point.y,.25)
    cfg.viewer.distance = 4.
    cfg.viewer.elevation = -40.


class RaceReplay:
    def __init__(self, env, spawn=1):
        self.env = env
        self.env.race_spawn = spawn
        self.control = None
        self.viewer = None

    def select_spawn(self, key=None):
        if key is not None:
            if key not in RACE_SPAWNS:
                raise ValueError("Race spawn must be 1, 2 or 3")
            self.env.race_spawn = key
        term = self.env.command_manager.get_term(COMMAND)
        # Clear transfer and command state before resetting, including a stop
        # requested with the front and rear axles on different elevations.
        for name in ("request","vel_command_b","resume_speed","pause_at","crest_pause"):
            value = getattr(term,name,None)
            if value is not None:
                value.zero_()
        ranges = term.cfg.ranges
        ranges.lin_vel_x = ranges.lin_vel_y = ranges.ang_vel_z = (0.,0.)
        if self.control is not None:
            from common.replay.replay_control import write_velocity
            write_velocity(self.control.path,(0.,0.,0.))
            self.control.velocity = (0.,0.,0.)
            self.control._next_read = 0.
            self.control._announced = None
        if self.viewer is not None:
            self.viewer.recenter()
        print(f"[race] 重生到 {self.env.race_spawn} {RACE_SPAWNS[self.env.race_spawn].label}，速度已清零。",flush=True)


class RaceReplayViewer(NativeMujocoViewer):
    def __init__(self, env, policy, race):
        self.race = race
        super().__init__(env,policy,key_callback=self.race_key)
        race.viewer = self

    def _safe_key_callback(self, key):
        if key == ord(' '):
            self.request_action("CUSTOM","current")
        else:
            super()._safe_key_callback(key)

    def race_key(self, key):
        if key in (ord('1'),ord('2'),ord('3')):
            # This callback runs in the viewer thread. Only enqueue an action.
            self.request_action("CUSTOM",int(chr(key)))

    def _handle_custom_action(self, action, payload):
        if action == ViewerAction.CUSTOM and (payload == "current" or payload in RACE_SPAWNS):
            self.race.select_spawn(None if payload == "current" else payload)
            self.reset_environment()
            return True
        return super()._handle_custom_action(action,payload)

    def reset_environment(self):
        super().reset_environment()
        self.recenter()

    def recenter(self):
        if self.cfg.origin_type != self.cfg.OriginType.WORLD:
            return
        point = spawn_position(self.race.env,self.race.env.race_spawn)
        lookat = point.cpu().numpy()
        lookat[2] += .25
        self.cfg.lookat = tuple(lookat)
        if self.viewer is not None:
            with self.viewer.lock():
                self.viewer.cam.lookat[:] = lookat
                self.viewer.cam.distance = 4.
                self.viewer.cam.elevation = -40.
