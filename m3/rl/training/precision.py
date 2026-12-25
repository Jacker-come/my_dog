"""V16 flat-ground tracking. All pose references below are reward-only."""
import torch
from mjlab.managers import RewardTermCfg
from .crest import CrestCfg, CrestJoystick, CrestRunner, crest_env
from ...env.locomotion.driving import COMMAND
from .maneuver import score, TURN
from ...env.locomotion.hybrid import contact_observation
from ...spec.robot import robot_spec, LEG_JOINTS, WHEEL_HALF_TRACK, WHEEL_RADIUS

TASK = 'M3-Precision'


class PrecisionRunner(CrestRunner):
    task_name = TASK

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device)
        self.v28 = "verified_stride" in env.unwrapped.cfg.rewards
        self.v30 = "directed_motion" in env.unwrapped.cfg.rewards
        if self.v30:
            from ..versions.precision_v30 import FullTeacher
            self.alg.get_policy().obs_normalizer.until = 0
            self.alg.symmetry = FullTeacher(self.alg.symmetry, train_cfg["teacher_actor"], device, env.unwrapped)
            print("[M3] V30 full V27 teacher + directed stepping + vibration rejection")
        elif self.v28:
            from ..versions.precision_v28 import SelectiveTeacher
            self.alg.get_policy().obs_normalizer.until = 0
            self.alg.symmetry = SelectiveTeacher(self.alg.symmetry, train_cfg["teacher_actor"], device, env.unwrapped)
            version = "V29" if "level_motion" in env.unwrapped.cfg.rewards else "V28"
            print(f"[M3] {version} PPO + selective V27 distillation, verified wheel clearance")
        elif "backward_posture" in env.unwrapped.cfg.rewards:
            from .anchor import RetainOriginal
            source = train_cfg.get("teacher_actor")
            if not source:
                raise ValueError("V26 requires --agent.teacher-actor")
            self.alg.get_policy().obs_normalizer.until = 0
            self.alg.symmetry = RetainOriginal(self.alg.symmetry, source, device)
            print(f"[M3] V26 PPO, original actor anchor {source}")
        elif "landed_stride" in env.unwrapped.cfg.rewards:
            if train_cfg.get("initial_actor") or train_cfg.get("resume"):
                self.alg.get_policy().obs_normalizer.until = 0
            version = "V25" if "maneuver_onset" in env.unwrapped.cfg.rewards else "V21"
            print(f"[M3] {version} PPO, no teacher or motor overrides")
        elif "maneuver_accuracy" in env.unwrapped.cfg.rewards:
            from .balance import RetainManeuvers
            source = train_cfg.get("initial_actor")
            if not source:
                raise ValueError("V18 requires a reference via --agent.initial-actor")
            self.alg.get_policy().obs_normalizer.until = 0
            self.alg.symmetry = RetainManeuvers(self.alg.symmetry, source, device)
            print("[M3] V18 frozen actor normalization, maneuver teacher", source)

    def save(self, path, infos=None):
        if self.v28:
            from ..deploy.sensor_filter import PROFILE
            infos = {**(infos or {}), "velocity_profile": PROFILE}
        super().save(path, infos)
        if self.v30:
            from ..versions.precision_v30 import validate_checkpoint
            validate_checkpoint(path)


def servo_spec():
    spec = robot_spec()
    for joint in LEG_JOINTS:
        spec.joint(joint).frictionloss = .5
    return spec


class PrecisionJoystick(CrestJoystick):
    def _resample_command(self, ids):
        super()._resample_command(ids)
        # Add long holds and longer pivots without changing sustained stair drives.
        r = torch.rand((len(ids), 2), device=self.device)
        cmd = self.desired[ids]
        duration = self.time_left[ids]
        rest = cmd.abs().amax(1) < .001
        extra = torch.where((cmd[:,2].abs()>TURN)&(r[:,0]<.5), 2., 0.)
        self.time_left[ids] = torch.where(rest, 4.+5.*r[:,1], duration+extra)
        pause = self.pause_at[ids]>=0
        self.pause_length[ids] = torch.where(pause & (duration<10.) & (r[:,0]>.5),
                                              2.7, self.pause_length[ids])


class PrecisionCfg(CrestCfg):
    def build(self, env):
        return PrecisionJoystick(self, env)


class Reference:
    """Measure drift in the frame at the start of each pure command."""
    def __init__(self, xy):
        self.start = xy.clone()
        self.direction = torch.zeros_like(xy[:,0])
        self.released = self.direction.clone()
        self.heading = self.direction.clone()
        self.age = self.direction.clone()
        self.filtered = xy.new_zeros((len(xy),3))
        self.tick = -1

    def update(self, stick, xy, heading, twist, reset, dt):
        axis = stick.abs().argmax(1)
        sign = stick.gather(1, axis[:,None]).squeeze(1).sign()
        direction = sign*(axis+1)
        changed = (direction!=self.direction) | reset
        self.released = torch.where(changed, self.direction.abs(), self.released)
        self.released.masked_fill_(reset, 0.)
        self.direction.copy_(direction)
        self.start = torch.where(changed[:,None], xy, self.start)
        self.heading = torch.where(changed, heading, self.heading)
        self.age = torch.where(changed, 0., self.age+dt)
        self.filtered = torch.where(changed[:,None], 0., self.filtered.lerp(twist,dt/(.16+dt)))
        x,y = (xy-self.start).unbind(1)
        self.forward = x*self.heading.cos()+y*self.heading.sin()
        delta = heading-self.heading
        self.yaw = torch.atan2(delta.sin(),delta.cos())
        self.radius = (xy-self.start).norm(dim=1)
        self.ready = ((self.age-.20)/.35).clamp(0,1)


def reference(env):
    data = env.scene['robot'].data
    xy = data.root_link_pos_w[:,:2]
    if not hasattr(env, 'precision_ref'):
        env.precision_ref = Reference(xy)
    ref = env.precision_ref
    if ref.tick != env.common_step_counter:
        cmd = env.command_manager.get_term(COMMAND)
        twist = torch.cat((data.root_link_lin_vel_b[:,:2],data.root_link_ang_vel_b[:,2:3]),1)
        ref.update(cmd.stick,xy,data.heading_w,twist,env.episode_length_buf<=1,env.step_dt)
        ref.flat = score(env).flat
        ref.tick = env.common_step_counter
    return ref


def idle_motion(env):
    r = reference(env)
    gyro = env.scene['robot'].data.root_link_ang_vel_b
    rolling = env.action_manager.get_term('wheels').sent
    residual = (r.filtered[:,2]/.045).square() + (r.filtered[:,:2]/.035).square().sum(1)
    jitter = (gyro/.20).square().mean(1) + .2*rolling.square().mean(1)
    return r.flat * (r.direction==0) * r.ready * (residual + jitter).clamp_max(3)


def lateral_line(env):
    r = reference(env)
    drift = ((r.forward.abs()-.012).clamp_min(0)/.055).square()
    error = (r.filtered[:,0]/.055).square() + (r.yaw/.105).square()
    return r.flat*(r.direction.abs()==2)*r.ready*(drift+.45*error).clamp_max(3)


def pivot_center(env):
    r = reference(env)
    # Low-pass velocity lets the body transfer weight across the support legs.
    speed = (r.filtered[:,:2]/.065).square().sum(1)
    distance = ((r.radius-.025).clamp_min(0)/.09).square()
    return r.flat*(r.direction.abs()==3)*r.ready*(speed+.6*distance).clamp_max(3)


def rolling_height(env):
    r = reference(env)
    data = env.scene['robot'].data
    z = data.root_link_pos_w[:,2]-env.scene.env_origins[:,2]
    error = ((z-.313).abs()-.005).clamp_min(0)
    vz = data.root_link_lin_vel_w[:,2]
    return r.flat*(r.direction.abs()<=1)*((error/.021).square()+.20*(vz/.16).square()).clamp_max(3)


def step_braking(env):
    # The first 200 ms matter: the idle score only ramps up afterwards.
    r = reference(env)
    data = env.scene['robot'].data
    active = (r.direction==0) & (r.released>=2) & (r.age<.85)
    z = data.root_link_pos_w[:,2]-env.scene.env_origins[:,2]
    crouch = ((.292-z).clamp_min(0)/.04).square()
    tilt = (data.projected_gravity_b[:,:2].norm(dim=1)/.16).square()
    load = contact_observation(env).sum(1)
    support = torch.where(r.age<.20, 2., 3.)
    missing = (support-load).clamp_min(0.)
    return r.flat * active * (crouch+.4*tilt+.5*missing).clamp_max(4)


def step_wheels(env):
    r = reference(env)
    cmd = env.command_manager.get_term(COMMAND).request
    if not hasattr(r, "wheel_y"):
        names = env.action_manager.get_term("wheels").target_names
        r.wheel_y = cmd.new_tensor([WHEEL_HALF_TRACK if n[1]=='L' else -WHEEL_HALF_TRACK for n in names])
    goal = (cmd[:,:1] - cmd[:,2:3]*r.wheel_y)/WHEEL_RADIUS
    sent = env.action_manager.get_term("wheels").sent
    excess = ((sent-goal).abs()-2.).clamp_min(0.)
    return r.flat*(r.direction.abs()>=2)*(excess/5.).square().mean(1).clamp_max(3)


def axis_tracking(env):
    r = reference(env)
    request = env.command_manager.get_term(COMMAND).request
    axis = (r.direction.abs().long()-1).clamp_min(0)
    err = (r.filtered-request).gather(1,axis[:,None]).squeeze(1)
    return r.flat*(r.direction!=0)*r.ready*torch.exp(-(err/.085).square())


def side_swing_x(env):
    return env.m3_steps.side_cost


def side_swing_direction(env):
    return env.m3_steps.side_quality


def precision_env(cfg, play):
    cfg = crest_env(cfg, play)
    # Same 50 Hz policy rate with the 400 Hz actuator loop used in the sensor simulator.
    cfg.sim.mujoco.timestep = .0025
    cfg.decimation = 8
    cfg.scene.entities['robot'].spec_fn = servo_spec
    if play:
        from .transfer import configure_handover
        configure_handover(cfg)
    else:
        cfg.commands[COMMAND].__class__ = PrecisionCfg
        # linear_tracking updates all four swing histories once per step.
        for name in ("linear_tracking", "step_clearance"):
            reward = cfg.rewards[name]
            reward.params = dict(reward.params, side_steps=True)
        for fn, weight in [(side_swing_x,-1.1),(side_swing_direction,1.25),(idle_motion,-.65),(lateral_line,-.85),(pivot_center,-.60),
                           (rolling_height,-.75),(axis_tracking,1.15),
                           (step_braking,-1.35),(step_wheels,-.45)]:
            cfg.rewards[fn.__name__] = RewardTermCfg(func=fn,weight=weight)
    return cfg
