"""Simulate all six commands with the same 50 Hz trace as the Jetson."""
from check_m3_motion import flat_bench, Actor, Controller, State, torch, np, sys, Path
from deploy.gait_trace import GaitTrace

def run(path,dest):
    torch.set_num_threads(1)
    a=Actor(path)
    s=flat_bench()
    trace=GaitTrace()
    for j in range(3):
        for sign in (1,-1):
            cmd=np.zeros(3)
            cmd[j]=sign*(.6 if j==2 else .3)
            c=Controller(s,a)
            c.gait_trace=trace
            c.request('z')
            for _ in range(1200): c.step()
            assert c.state==State.STAND
            c.request('c')
            for _ in range(300): c.step()
            for _ in range(1200): c.step(cmd)
            for _ in range(600): c.step()
            assert c.state==State.RL
    f=trace.save(dest)
    with np.load(f,allow_pickle=False) as b:
        with torch.inference_mode():
            diff=abs(a(torch.from_numpy(b['obs'])).numpy()-b['actor']).max()
        print('Replay max error',diff)
        assert diff<1e-4
        np.testing.assert_allclose(b['touch'],b['obs'][:,281:285])
        np.testing.assert_allclose((b['air_s']/.25).clip(0,2),b['obs'][:,301:305])
        print('touch match',np.mean(b['touch']==b['sim_contact'],axis=0))
        print('air time MAE ms',1000*np.mean(abs(b['air_s']-b['sim_air_s']),axis=0))
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
