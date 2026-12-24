"""Run seven ordinary-replay inputs with and without the proprioceptive hold."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from m3.play import load_env_cfg, load_rl_cfg, stair_terrain, ManagerBasedRlEnv, RslRlVecEnvWrapper, MjlabOnPolicyRunner, COMMAND, asdict
from m3.park import ProprioPark

def run(task,path):
    cfg=load_env_cfg(task,play=True)
    cfg.scene.terrain=stair_terrain(play=True,start="flat")
    cfg.scene.num_envs=14
    cmd=cfg.commands[COMMAND]
    cmd.resampling_time_range=(1e6,1e6)
    cmd.ranges.lin_vel_x=cmd.ranges.lin_vel_y=cmd.ranges.ang_vel_z=(0.,0.)
    env=ManagerBasedRlEnv(cfg=cfg,device='cuda:0')
    try:
        agent=load_rl_cfg(task)
        wrapper=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        runner=MjlabOnPolicyRunner(wrapper,asdict(agent),device=env.device)
        runner.load(path,load_cfg={"actor":True},map_location=env.device)
        policy=runner.get_inference_policy(device=env.device)
        gate=ProprioPark(env)
        term=env.command_manager.get_term(COMMAND)
        data=env.scene['robot'].data
        targets=torch.tensor([[0,0,0],[.3,0,0],[-.3,0,0],[0,.3,0],[0,-.3,0],[0,0,.3],[0,0,-.3]],device=env.device).repeat(2,1)
        with torch.inference_mode():
            obs=wrapper.get_observations()
            samples=[]
            for i in range(420):
                term.desired.copy_(targets if 40<=i<240 else torch.zeros_like(targets))
                action=policy(obs)
                mixed=gate.apply(obs['actor'],action)
                obs,_,done,_=wrapper.step(torch.cat((action[:7],mixed[7:])))
                samples.append(torch.cat((data.root_link_lin_vel_b[:,:2],data.root_link_ang_vel_b,gate.blend[:,None],done[:,None]),1))
            r=torch.stack(samples).cpu()
            print('index: avg xy yaw | last 2s yaw gyro_rms | gate resets')
            for j in range(14):
                tail=r[-100:,j]
                print(j,r[130:240,j][:,[0,1,4]].mean(0).numpy().round(3),round(tail[:,4].mean().item(),4),round(tail[:,2:5].square().sum(1).mean().sqrt().item(),4),round(tail[-1,5].item(),2) if j>=7 else '-',int(r[:,j,6].sum()))
    finally:
        env.close()

if __name__=='__main__':
    run(*sys.argv[1:])
