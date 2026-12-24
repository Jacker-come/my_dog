"""Score commands and wheel motion with the sensor-based deployment controller."""
from bench_m3_crest import start, Scene, flat_bench, Actor, torch, np, sys, Path, State

def flat_test(s,a):
    for axis in (0,1,2):
        for sign in (1,-1):
            c=start(s,a)
            cmd=np.eye(3)[axis]*sign*(.6 if axis==2 else .3)
            p=s.data.qpos[:2].copy()
            rows=[]
            for i in range(1600):
                c.step(cmd)
                if c.state != State.RL: break
                if i%8==7:
                    R=s.data.body('base').xmat.reshape(3,3)
                    rows.append([np.arctan2(R[2,1],R[2,2]),np.arcsin(-R[2,0]),np.arctan2(R[1,0],R[0,0])])
            if not rows: raise RuntimeError(c.state)
            deg=np.degrees(np.unwrap(rows,axis=0))
            print('xyz'[axis],sign,c.state.name,'roll/pitch mean',deg[-100:,:2].mean(0).round(2),
                  'yaw delta',round(deg[-1,2]-deg[0,2],2),'xy cm',((p-s.data.qpos[:2])*100).round(1),flush=True)

def stairs_test(s,a):
    c=start(s,a)
    rows=[]
    for i in range(4400):
        c.step((.30,0.,0.))
        if i%8==7:
            rows.append(np.stack([s.wheel_x, -s.data.geom_xpos[s.wheels,0],s.heights-.07,s.support]))
            if c.state!=State.RL or (rows[-1][1,2:] > 4.5).all(): break
    x,w,z,touch=np.stack(rows).transpose(1,0,2)
    for k in (1,2,3):
        for j in (0,1):
            hits=np.flatnonzero((abs(z[:,j]-.12*k)<.015)&(touch[:,j]>0)&(w[:,j]>3.75+.32*(k-1)))
            if not len(hits): continue
            i=hits[0]
            print('FL FR'.split()[j],k,'t',round(i*.02,2),'body x cm [-200,-100,0,100,200ms]',
                (100*x[max(0,i-10):i+11:5,j]).round(1),'wheel z cm',(100*z[max(0,i-10):i+11:5,j]).round(1),flush=True)
    print('end',c.state.name,w[-1].round(2),z[-1].round(2),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    for file in sys.argv[1:]:
        actor=Actor(Path(file))
        print(file,flush=True)
        stairs_test(Scene(True),actor)
        flat_test(flat_bench(),actor)
