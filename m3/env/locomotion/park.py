"""Ordinary replay only: infer a level stance from the actor's proprioception (Crest replay helper)."""
import torch
from ...spec.robot import robot_spec, LEGS


class ProprioPark:
    def __init__(self, env):
        self.env = env
        self.age = torch.zeros(env.num_envs, device=env.device)
        self.blend = self.age.clone()
        spec = robot_spec()
        self.links = self.age.new_tensor([[list(spec.body(f"{leg}_{link}").pos)
                                          for leg in LEGS]
                                         for link in ("hip","thigh","calf","foot")])
        self.nominal = self.age.new_tensor([0., .8, -1.5])
    def height_spread(self, q, gravity):
        # M3 URDF: hip rotates about X, thigh and calf about local Y.
        hip, thigh, calf = q.unbind(2)
        base, offset, shin, wheel = self.links.unbind(0)
        def pitch(p, theta):
            x,y,z = p.unbind(1)
            c,s = theta.cos(),theta.sin()
            return torch.stack((x*c+z*s, y.expand_as(c), z*c-x*s),2)
        x,y,z = (offset + pitch(shin,thigh) + pitch(wheel,thigh+calf)).unbind(2)
        c,s = hip.cos(),hip.sin()
        xyz = base + torch.stack((x,y*c-z*s,y*s+z*c),2)
        heights = (xyz*gravity[:,None]).sum(2)
        return heights.amax(1)-heights.amin(1)

    def apply(self, obs, action):
        assert obs.shape[1] == 315
        dt = self.env.step_dt
        gyro = obs[:,12:15].norm(dim=1)*4
        gravity = obs[:,27:30]
        idle = obs[:,42:45].abs().amax(1)<.001
        q = obs[:,93:105].reshape(-1,4,3)+self.nominal
        dq = obs[:,153:165].abs().amax(1)*10
        spin = obs[:,181:185].abs().amax(1)*20
        spread = self.height_spread(q,gravity)
        reset = self.env.episode_length_buf<=1
        safe = idle & (gravity[:,2]<-.992) & (spread<.042) & (gyro<.6)
        ready = safe & (spread<.028) & (gyro<.32) & (spin<2.) & (dq<1.5)
        self.age = torch.where(ready & ~reset, self.age+dt, 0.)
        engage = safe & ((self.age>=.16)|(self.blend>0))
        self.blend = torch.where(engage,(self.blend+dt/.65).clamp_max(1.),
                                 (self.blend-dt/.25).clamp_min(0.))
        self.blend = torch.where(reset,ready.float(),self.blend)
        self.blend = torch.where(idle & ~safe, 0., self.blend)
        alpha = self.blend.square()*(3-2*self.blend)
        return action*(1-alpha[:,None])

    def wrap(self, policy):
        def parked(obs):
            return self.apply(obs["actor"],policy(obs))
        return parked
