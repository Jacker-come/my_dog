"""Preallocated policy-rate diagnostics. Never write files from the servo loop."""
from pathlib import Path
import time
import numpy as np
from .model_config import ACTION_NAMES, JOINTS, SUBSTEPS, DT

# Sampled after target generation and before the command is validated/sent.
FIELDS = dict(monotonic_s=1,tick=1,mode=1,stick=3,cmd=3,obs=315,actor=16,
              target_before_ema=12,filtered=12,proposed=12,wheel=4,
              q=12,dq=16,tau=16,touch=4,support=4,air_s=4,force_N=12,
              gravity=3,gyro=3,speed_est=3,phase=2,park=1,await_motion=1,
              sim_contact=4,sim_air_s=4)

class GaitTrace:
    def __init__(self, seconds=120):
        self.n=0
        self.size=max(1,round(seconds/(DT*SUBSTEPS)))
        self.data={key:np.full((self.size,width),np.nan,dtype=np.float64 if key=='monotonic_s'
                  else np.float32) for key,width in FIELDS.items()}

    def add(self,c,stick,obs,act,pre):
        s=c.scene.state
        i=self.n%self.size
        d=self.data
        d['monotonic_s'][i,0]=time.monotonic()
        d['tick'][i,0]=c.tick
        d['mode'][i,0]=c.state.value
        d['stick'][i]=stick
        d['cmd'][i]=c.command
        d['obs'][i]=obs[0]
        d['actor'][i]=act
        d['target_before_ema'][i]=pre
        d['filtered'][i]=c.goal if c.state.name=='RL' else c.target
        d['proposed'][i]=c.target
        d['wheel'][i]=c.wheel
        d['q'][i]=s.q
        d['dq'][i]=s.dq
        d['tau'][i]=s.previous.torque
        d['touch'][i]=s.contact.touch
        d['support'][i]=s.support
        d['air_s'][i]=s.air
        d['force_N'][i]=s.contact.force.ravel()
        d['gravity'][i]=s.gravity
        d['gyro'][i]=s.gyro
        d['speed_est'][i]=s.speed
        d['phase'][i]=obs[0,-2:]
        d['park'][i,0]=c.park
        d['await_motion'][i,0]=getattr(c,'await_motion',False)
        if hasattr(c.scene,'data'):
            d['sim_contact'][i]=c.scene.contacts()[0]
            d['sim_air_s'][i]=c.scene.air
        self.n+=1

    def save(self,folder):
        if not self.n:
            return None
        folder=Path(folder)
        folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        path=folder/f'gait_{time.time_ns()}.npz'
        ids=np.arange(max(0,self.n-self.size),self.n)%self.size
        tmp=path.with_suffix('.tmp')
        with tmp.open('xb') as f:
            np.savez(f,**{k:v[ids] for k,v in self.data.items()},joint_names=JOINTS,
                     action_names=ACTION_NAMES,legs=['FL','FR','RL','RR'],total=self.n)
        tmp.replace(path)
        print('Gait trace',path)
        return path
