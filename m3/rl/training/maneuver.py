"""V14 flat-ground braking and pivot training. No map information in commands."""
from .factory import typed
from dataclasses import dataclass
import torch
from mjlab.managers import RewardTermCfg
from common.scene.terrain import _mask
from ...env.locomotion.driving import COMMAND, M3VelocityCommandCfg
from .proprio import Commands, ProprioRunner, configure

TURN = .08
TASK = "M3-Maneuver"


class ManeuverRunner(ProprioRunner):
    task_name = TASK

    def save(self, path, infos=None):
        super().save(path, {**(infos or {}), "m3_task": self.task_name, "turn_threshold": TURN})


class Joystick(Commands):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stick = torch.zeros_like(self.request)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # V13 sustained drives and their pauses remain intact. Add release
        # and restart pairs on both axes and both turn directions.
        r = torch.rand((len(env_ids), 4), device=self.device)
        cmd = self.desired[env_ids]
        yaw = cmd[:, 2]
        cmd[:, 2] = torch.where(r[:, 0] < .35, yaw.sign() * (.11 + .17*r[:, 1]), yaw)
        self.desired[env_ids] = cmd
        duration = self.time_left[env_ids]
        moving = cmd.abs().amax(1) > .03
        pause = (duration < 10.) & moving & (r[:, 2] < .8)
        self.time_left[env_ids] = torch.where(pause, duration + 3., duration)
        # Parent clock uses 30 - time_left. Trigger after the original hold.
        self.pause_at[env_ids] = torch.where(pause, 27., self.pause_at[env_ids])
        self.pause_length[env_ids] = torch.where(pause, .65 + 1.55*r[:, 3], self.pause_length[env_ids])

    def _ramp_request(self):
        self.stick.copy_(self.request)
        super()._ramp_request()


@dataclass(kw_only=True)
class JoystickCfg(M3VelocityCommandCfg):
    turn_threshold: float = TURN

    def build(self, env):
        return Joystick(self, env)


class ReplayJoystick(Commands):
    """Ramp the GUI or CLI target once per policy step like training."""
    def _resample_command(self, env_ids):
        ranges = self.cfg.ranges
        self.desired[env_ids] = self.desired.new_tensor(
            [ranges.lin_vel_x[0], ranges.lin_vel_y[0], ranges.ang_vel_z[0]])
        self.pause_at[env_ids] = -1.
        self.reanchor[env_ids] = True

    def apply_replay_target(self, raw):
        self.desired.copy_(raw)
        self.vel_command_b.copy_(self.current)


@dataclass(kw_only=True)
class ReplayCfg(JoystickCfg):
    def build(self, env):
        return ReplayJoystick(self, env)


class ManeuverScore:
    """Per-episode anchors in the reward path only."""
    def __init__(self, xy):
        self.origin = xy.clone()
        self.last = xy.clone()
        self.travel = torch.zeros_like(xy[:, 0])
        self.age = torch.zeros_like(self.travel)
        self.mode = torch.zeros_like(self.travel)
        self.tick = -1

    def update(self, xy, stick, reset, dt):
        idle = stick.abs().amax(1) < .001
        pivot = (stick[:, :2].abs().amax(1) < .001) & (stick[:, 2].abs() > TURN)
        mode = torch.where(idle, 2., torch.where(pivot, stick[:, 2].sign(), 0.))
        new = reset | (mode != self.mode)
        self.mode.copy_(mode)
        self.origin = torch.where(new[:, None], xy, self.origin)
        distance = (xy-self.last).norm(dim=1)
        self.travel = torch.where(new, 0., self.travel + distance)
        self.age = torch.where(new, 0., self.age + dt)
        self.last.copy_(xy)
        drift = (xy-self.origin).norm(dim=1)
        # Total path minus net displacement catches a rebound even at the origin.
        rebound = (self.travel-drift-.012).clamp_min(0)
        self.stop = idle * ((self.age-.12)/.20).clamp(0, 1)
        self.brake = self.stop * (((drift-.03).clamp_min(0)/.055).square()
                                  + .55*(rebound/.055).square()).clamp_max(3)
        self.pivot = pivot * ((drift-.018).clamp_min(0)/.065).square().clamp_max(3)
        return self


def score(env):
    data = env.scene["robot"].data
    xy = data.root_link_pos_w[:, :2]
    if not hasattr(env, "maneuver_score"):
        env.maneuver_score = ManeuverScore(xy)
    state = env.maneuver_score
    if state.tick != env.common_step_counter:
        state.update(xy, env.command_manager.get_term(COMMAND).stick,
                     env.episode_length_buf <= 1, env.step_dt)
        state.flat = _mask(env, "flat")
        state.tick = env.common_step_counter
    return state


def braking(env):
    s = score(env)
    return s.flat * s.brake


def settle(env):
    s = score(env)
    data = env.scene["robot"].data
    wobble = (data.root_link_ang_vel_b[:, :2]/.60).square().sum(1)
    vertical = (data.root_link_lin_vel_b[:, 2]/.14).square()
    speed = (data.root_link_lin_vel_b[:, :2]/.13).square().sum(1)
    # Match the loaded PD target progressively after the final supporting step.
    pose = env.action_manager.get_term("legs").sent.square().mean(1)/.12**2
    return s.flat * s.stop * (wobble+vertical+speed+.45*pose).clamp_max(4)


def pivot(env):
    s = score(env)
    speed = env.scene["robot"].data.root_link_lin_vel_b[:, :2].square().sum(1)
    return s.flat * (s.pivot + (s.mode.abs()==1) * .30*(speed/.12**2).clamp_max(3))


def maneuver_env(cfg, play):
    cfg = configure(cfg, play)
    command = cfg.commands[COMMAND]
    command = cfg.commands[COMMAND] = typed(ReplayCfg if play else JoystickCfg, command)
    command.turn_threshold = TURN
    if not play:
        cfg.rewards["brake_distance"] = RewardTermCfg(func=braking, weight=-.95)
        cfg.rewards["stop_wobble"] = RewardTermCfg(func=settle, weight=-.65)
        cfg.rewards["pivot_drift"] = RewardTermCfg(func=pivot, weight=-1.20)
        cfg.rewards["step_coverage"].weight = .70
    return cfg
