"""Step response scoring. Each trial starts with 2.4 s of joystick prehistory."""
import sys
from pathlib import Path
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from compare_m3_runs import load_env_cfg, stair_terrain, ManagerBasedRlEnv, RslRlVecEnvWrapper, COMMAND, Actor


def commands(folder):
    log = EventAccumulator(str(folder / 'target')).Reload()
    fields = ('vx_m_s','vy_m_s','yaw_rad_s')
    values = np.array([[v.value for v in log.Scalars('Tracking/'+key)] for key in fields]).T
    starts = np.flatnonzero((values[:,1] > .001) & (np.roll(values[:,1], 1) <= .001))
    # The trace logs at 25 Hz and the network runs at 50 Hz. Require complete windows.
    starts = starts[(starts >= 60) & (starts+72 <= len(values))]
    if not len(starts):
        raise ValueError(f"No complete left movement in {folder}")
    return np.stack([np.repeat(values[i-60:i+72],2,axis=0) for i in starts],axis=1)


def run(traces, files):
    goals = np.concatenate([commands(folder) for folder in traces], axis=1)
    delays = [32, 35, 38, 41, 44, 47, 50, 53]
    repeats = len(delays) * goals.shape[1]
    cfg = load_env_cfg("M3-Precision",play=True)
    actors = [Actor(f) for f in files]
    if len({a.profile for a in actors}) > 1:
        return np.concatenate([run(traces,[f]) for f in files],axis=1)
    if actors[0].profile != "raw":
        from m3.precision_v28 import configure_velocity
        configure_velocity(cfg)
    cfg.scene.terrain = stair_terrain(play=True,start="flat")
    cfg.scene.num_envs = len(files)*repeats
    cmd = cfg.commands[COMMAND]
    cmd.resampling_time_range = (1e6,1e6)
    cmd.ranges.lin_vel_x = cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.,0.)
    env = ManagerBasedRlEnv(cfg=cfg,device='cuda:0')
    wrapper = RslRlVecEnvWrapper(env,clip_actions=1.)
    term = env.command_manager.get_term(COMMAND)
    d = env.scene['robot'].data
    actors = [a.cuda() for a in actors]
    rows = []
    with torch.inference_mode():
        obs = wrapper.get_observations()
        g = torch.tensor(goals,device='cuda',dtype=torch.float)
        for i in range(320):
            vals = [g[min(263,max(0,i-k))] for k in delays]
            term.desired.copy_(torch.cat(vals).repeat(len(files),1))
            act = torch.cat([a(x) for a,x in zip(actors,obs['actor'].split(repeats))])
            obs,_,done,_ = wrapper.step(act)
            rows.append(torch.cat([d.root_link_lin_vel_b,d.root_link_ang_vel_b,d.projected_gravity_b,done[:,None]],1))
    env.close()
    r = torch.stack(rows).cpu().numpy().reshape(len(rows),len(files),len(delays),-1,10)
    return np.concatenate([r[k+120:k+240,:,j] for j,k in enumerate(delays)],2)


def report(files,r):
    for path,b in zip(files,r.transpose(1,0,2,3)):
        y = b[:,:,1]
        delay = np.stack([y[i:i+10].mean(0)>.1 for i in range(111)]+[np.ones(y.shape[1])]).argmax(0)*.02
        recoil = np.maximum(0, -np.cumsum(y[:25],axis=0).min(0))*2
        metrics = [delay.mean(),np.percentile(delay,95),delay.max(),recoil.mean(),recoil.max(),
                   y[60:].mean(),abs(b[60:,:,0].mean(0)).mean(),abs(b[60:,:,5].mean(0)).mean(),
                   np.degrees(np.arccos(np.clip(-b[:,:,8],-1,1))).max(),b[:,:,9].sum()]
        print(Path(path).stem, 'mean/p95/max seconds, mean/max reverse cm, vy vx yaw tilt resets',np.round(metrics,3),flush=True)


if __name__=='__main__':
    r = run([Path(t) for t in sys.argv[1].split(',')],sys.argv[3:])
    np.savez(sys.argv[2],rows=r,files=sys.argv[3:])
    report(sys.argv[3:],r)
