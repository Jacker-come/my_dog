"""Flat-world simulation measurements only. Report positions in initial body axes."""
from check_m3_motion import flat_bench, Actor, Controller, State, torch, np, sys, Path

def bench(s,a,axis,sign):
    c=Controller(s,a)
    c.request('z')
    for _ in range(1200): c.step()
    c.request('c')
    for _ in range(300): c.step()
    assert c.state==State.RL
    origin=s.data.qpos[:3].copy()
    rot=s.data.body('base').xmat.reshape(3,3).copy()
    cmd=np.zeros(3)
    cmd[axis]=sign*(.6 if axis==2 else .3)
    rows=[]
    for i in range(2800):
        c.step(cmd if i<1600 else (0.,0.,0.))
        if c.state!=State.RL:
            print(axis,sign,c.state,'after',i/400,flush=True)
            return
        m=rot.T@s.data.body('base').xmat.reshape(3,3)
        p=rot.T@(s.data.qpos[:3]-origin)
        rows.append([*p[:2],s.data.qpos[2]-origin[2],np.arctan2(m[1,0],m[0,0]),c.park,np.linalg.norm(s.gyro)])
    r=np.array(rows)
    print(axis,sign,'xy cm',(100*r[1599,:2]).round(1),'yaw deg',round(np.rad2deg(r[1599,3]),2),
          'dz mm',round(1000*r[800:1600,2].mean(),1),'stop last 1.5s deg',round(np.rad2deg(r[-1,3]-r[-600,3]),2),
          'gyro rms',round(np.mean(r[-600:,5]**2)**.5,3),'park',round(c.park,2),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    s=flat_bench()
    for f in sys.argv[1:]:
        print(f,flush=True)
        a=Actor(Path(f))
        for axis,sign in [(0,0),(0,1),(0,-1),(1,1),(1,-1),(2,1),(2,-1)]: bench(s,a,axis,sign)
