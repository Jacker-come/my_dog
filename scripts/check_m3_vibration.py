"""Offline M3 vibration comparison. Reads CSV files and simulates only."""
import sys
from pathlib import Path
import numpy as np
import torch
from check_m3_motion import flat_bench, Actor, Controller, State
from deploy.model_config import DT
from deploy.motion import LEG_RATE

def rms(x):
    win=np.hanning(len(x))[:,None]
    p=abs(np.fft.rfft((x-x.mean(0))*win,axis=0))**2
    f=np.fft.rfftfreq(len(x),DT)
    return np.sqrt(2*p[(f>=10)&(f<=30)].sum()/(len(x)*x.shape[1]*np.sum(win**2)))

def run(path,folder,alpha):
    torch.set_num_threads(1)
    for f in sorted(folder.glob('rl_*.csv')):
        a=np.loadtxt(f,skiprows=1,delimiter=',')
        x=a[:,12:24]
        y=x.copy()
        # Approximate filter sensitivity from recorded servo targets, not raw actor outputs.
        gain=1-(1-alpha)**(1/8)
        for i in range(1,len(x)): y[i]=y[i-1]+gain*(x[i]-y[i-1])
        print(f.name,'target rms rad raw/filtered',rms(x),rms(y),flush=True)
    actor=Actor(path)
    import deploy.controller as control
    control.ACTION_ALPHA=alpha
    s=flat_bench()
    for axis in range(3):
        for sign in (1,-1):
            cmd=np.zeros(3);cmd[axis]=sign*(.6 if axis==2 else .3)
            s.trace=None
            c=Controller(s,actor)
            c.request('z')
            for _ in range(1200): c.step()
            c.request('c')
            for _ in range(300): c.step()
            s.trace=[]
            for _ in range(1200): c.step(cmd)
            for _ in range(400): c.step()
            r=np.asarray(s.trace)
            v=r[800:1200,28+axis].mean()
            stop=abs(r[-80:,28+axis]).mean()
            print(axis,sign,c.state.name,'speed/stop/peakNm/vibrationNm',np.round([v,stop,abs(r[:,12:24]).max(),rms(r[:,12:24])],4),flush=True)
            assert c.state==State.RL and sign*v>0 and abs(np.diff(r[:,:12],axis=0)).max()<LEG_RATE*DT+1e-7
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]))
