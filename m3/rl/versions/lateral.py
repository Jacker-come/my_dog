"""Long pure lateral commands. World-frame errors label rewards only."""
import torch
from common.scene.terrain import _mask, _robot_course_pos, missed_stair_corridor
from ..training.precision import PrecisionJoystick, PrecisionCfg
from ..training.reference import reference
from . import shuffle
from .shuffle import shuffle_state, _wheel_quiet, _ground_gate

FLAT_LIMIT = 7.6


def corridor(env):
    x,y = _robot_course_pos(env)
    outside = (y.abs()>FLAT_LIMIT) | (x<.4) | (x>10.1)
    return torch.where(_mask(env,'flat'),outside,missed_stair_corridor(env))


def durations(bucket, u):
    # 25% short, 35% medium, 30% long, 10% interrupted.
    return torch.where(bucket<.25,2+3*u,torch.where(bucket<.60,5+5*u,
                       torch.where(bucket<.90,10+10*u,8+4*u)))


class LongJoystick(PrecisionJoystick):
    def _resample_command(self,ids):
        super()._resample_command(ids)
        convert,axis,sign,bucket,u,pause = torch.rand((6,len(ids)),device=self.device)
        cmd = self.desired[ids]
        time = self.time_left[ids]
        extra = ((time>20) | (cmd.abs().amax(1)<.03)) & (convert<.5)
        v = torch.where(sign<.5,-.3,.3)
        cmd[extra,0] = 0.
        cmd[:,1] = torch.where(extra,v*(axis<.5),cmd[:,1])
        cmd[:,2] = torch.where(extra,v*(axis>=.5),cmd[:,2])
        side = cmd[:,1].abs()>.05
        time = torch.where(extra,4+3*u,time)
        time = torch.where(side,durations(bucket,u),time)
        self.time_left[ids] = time
        self.desired[ids] = cmd
        self.is_standing_env[ids] = cmd.abs().amax(1)<.03
        # Parent counts from 30 - time_left. Interrupt across all terrains.
        stop = side & (bucket>=.90)
        self.pause_at[ids] = torch.where(stop,30-time+3+pause,
            torch.where(side|extra,-1.,self.pause_at[ids]))
        self.pause_length[ids] = torch.where(stop,.6+pause,self.pause_length[ids])
        self.reanchor[ids] = True


class LongCfg(PrecisionCfg):
    def build(self,env):
        return LongJoystick(self,env)


def cost(x):
    return (1+x.square()).sqrt()-1


def lateral_line(env):
    s,r = shuffle_state(env),reference(env)
    d = env.scene['robot'].data
    active = s.flat & s.lateral & (r.direction.abs()==2)
    ready = active*r.ready
    # Restoring terms penalize rates that increase an existing error.
    yaw = r.yaw
    omega = r.filtered[:,2]
    forward = r.filtered[:,0]*yaw.cos()-r.filtered[:,1]*yaw.sin()
    cross = r.forward
    heading = cost(yaw/.057)+.7*cost((omega+.55*yaw)/.055)
    path = cost(cross/.105)+.55*cost((forward+.45*cross)/.055)
    roll = d.projected_gravity_b[:,1].abs()
    level = cost((roll-.018).relu()/.034)
    start = (r.age<1.2)*cost(d.root_link_ang_vel_b[:,0]/.65)
    match = 1/(1+((r.filtered[:,1]-s.cmd[:,1])/.048).square())
    s.side_match = ready*match*_wheel_quiet(env)*_ground_gate(env)
    s.side_level = active*(level+.30*start)
    for side,sign in [('left',1),('right',-1)]:
        mask = active & (r.direction==2*sign) & (r.age>1.)
        for name,value in [('yaw_deg',yaw.abs().rad2deg()),('cross_m',cross.abs()),
                           ('roll_deg',roll.clamp_max(1).asin().rad2deg()),
                           ('speed_error',(r.filtered[:,1]-s.cmd[:,1]).abs())]:
            env.extras['log'][f'Line/{side}_{name}'] = torch.where(mask,value,0.).sum()/mask.sum().clamp_min(1)
    env.extras['log']['Line/over_10s'] = (active & (r.age>10)).float().mean()
    return ready*(heading+.7*path)


def component(env,key):
    return getattr(shuffle_state(env),key)



class LineTeacher(shuffle.StairTeacher):
    def __init__(self,*args):
        super().__init__(*args)
        # Mirror consistency only. Do not reuse original PPO likelihoods for reflected actions.
        if self.symmetry is not None:
            self.symmetry.use_data_augmentation = False
