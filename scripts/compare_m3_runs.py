"""Evaluate checkpoints on identical commands in MJLab. Ground truth used for scoring only."""
import sys
from pathlib import Path
import numpy as np
import torch
from bench_m3_play import load_env_cfg, stair_terrain, ManagerBasedRlEnv, RslRlVecEnvWrapper, COMMAND
from common.replay_race import configure_race_replay
from common.terrain import RACE_ORIGIN
from deploy.policy import Actor
from m3.robot import WHEEL_BODIES

def run(files, course=False, rear_margin=.02):
    cfg=load_env_cfg("M3-Precision",play=True)
    if course:
        configure_race_replay(cfg,1)
        targets=[[.30,0,0]]*8
    else:
        cfg.scene.terrain=stair_terrain(play=True,start="flat")
        targets=[[.3,0,0],[-.3,0,0],[0,0,.3],[0,0,-.3],[0,.3,0],[0,-.3,0]]
    policies=[Actor(f) for f in files]
    if len({a.profile for a in policies}) != 1:
        # Each environment needs the filter corresponding to its own checkpoint.
        return np.concatenate([run([f],course,rear_margin) for f in files],axis=1)
    if policies[0].profile != "raw":
        from m3.precision_v28 import configure_velocity
        configure_velocity(cfg)
    n=len(targets)
    cfg.scene.num_envs=len(files)*n
    cmd=cfg.commands[COMMAND]
    cmd.resampling_time_range=(1e6,1e6)
    cmd.ranges.lin_vel_x=cmd.ranges.lin_vel_y=cmd.ranges.ang_vel_z=(0.,0.)
    env=ManagerBasedRlEnv(cfg=cfg,device='cuda:0')
    try:
        wrapper=RslRlVecEnvWrapper(env,clip_actions=1.)
        policies=[a.to(env.device) for a in policies]
        term=env.command_manager.get_term(COMMAND)
        robot=env.scene['robot']
        data=robot.data
        wheel_ids,_=robot.find_bodies(WHEEL_BODIES,preserve_order=True)
        target=torch.tensor(targets,device=env.device).repeat(len(files),1)
        begin=torch.tensor([40,45,51,56,62,67,73,78] if course else [40]*n,device=env.device).repeat(len(files))
        released=torch.zeros_like(begin,dtype=torch.bool)
        samples=[]
        with torch.inference_mode():
            obs=wrapper.get_observations()
            for i in range(650 if course else 390):
                xyz=data.body_link_pos_w[:,wheel_ids]-env.scene.env_origins[:,None]
                if course:
                    xyz+=xyz.new_tensor(RACE_ORIGIN)
                    released |= (xyz[:,2:,0].amax(1)<-(4.39+rear_margin))&(xyz[:,2:,2].amin(1)>.41)
                else:
                    released |= i>=240
                term.desired.copy_(target*((i>=begin)&~released)[:,None])
                action=torch.cat([a(x) for a,x in zip(policies,obs['actor'].split(n))])
                obs,_,done,_=wrapper.step(action)
                samples.append(torch.cat((data.root_link_pos_w-env.scene.env_origins,
                    data.projected_gravity_b,data.root_link_lin_vel_b,data.root_link_ang_vel_b,
                    done[:,None],released[:,None],xyz.flatten(1)),1))
            r=torch.stack(samples).cpu().numpy()
        return r.reshape(len(r),len(files),n,-1)
    finally:
        env.close()

def report(files,r,course):
    for f,b in zip(files,r.transpose(1,0,2,3)):
        name=Path(f).stem
        if course:
            wheel=b[:,:,14:].reshape(len(b),-1,4,3)
            ok=[]
            for j in range(b.shape[1]):
                t=np.nonzero(b[:,j,13])[0]
                if not len(t) or t[0]+100>=len(b) or b[:t[0]+101,j,12].any():
                    ok.append('fail')
                    continue
                k=t[0]+100
                p=wheel[k,j]
                landed=(abs(p[:,2]-.43)<.03).all() and (abs(p[:,1]+1.90)<.4).all() and ((-p[:,0]>4.39)&(-p[:,0]<5.19)).all()
                ok.append(('ok' if landed else 'off')+' roll%.1f'%np.degrees(np.arcsin(abs(b[:k,j,4]).max())))
            print('STAIR',name,ok,flush=True)
        else:
            z=(b[:,:,2]-b[39,:,2])*1000
            xy=np.linalg.norm(b[:,:,0:2]-b[39,:,0:2],axis=2)
            print('FLAT',name,'rise',z[40:100,:2].max(0).round(1),'steady',z[140:240,:2].mean(0).round(1),
                  'stop_min',z[240:320,:2].min(0).round(1),'tilt',np.degrees(np.arccos(np.clip(-b[130:240,:2,5],-1,1))).mean(0).round(1),
                  'turn_cm',(xy[239,2:4]*100).round(1),'yaw',b[130:240,2:4,11].mean(0).round(2),
                  'vx',b[130:240,:2,6].mean(0).round(2),'resets',b[:,:,12].sum(0).astype(int),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest")
    parser.add_argument("kind",choices=["flat","stairs","raw"])
    parser.add_argument("files",nargs="+")
    parser.add_argument("--rear-margin",type=float,default=.02,help="Rear wheel center distance past the platform edge in m; scoring only")
    args=parser.parse_args()
    dest,kind,files=args.dest,args.kind,args.files
    course=kind.startswith('stairs')
    rows=run(files,course,args.rear_margin)
    np.savez(dest,rows=rows,files=files,kind=kind,rear_margin=args.rear_margin)
    report(files,rows,course)
