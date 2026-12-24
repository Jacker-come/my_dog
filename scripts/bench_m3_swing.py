"""Measure separate wheel swings in body coordinates, in mm. No hardware I/O."""
from bench_m3_crest import start, Actor, flat_bench, np, torch, sys, Path

def measure(scene, actor, sign):
    c=start(scene,actor)
    rows=[]
    for i in range(2400):
        c.step((0,.3*sign,0))
        if c.state.name!='RL':
            print('Stopped',i/400,c.state.name)
            break
        if i%8==0:
            base=scene.data.body('base')
            p=(scene.data.geom_xpos[scene.wheels]-base.xpos)@base.xmat.reshape(3,3)
            rows.append(np.column_stack((p*1000,scene.contacts()[0])))
    trace=np.asarray(rows)
    for leg,t in zip(('FL','FR','RL','RR'),trace.transpose(1,0,2)):
        swings=[]
        ground=t[:,3].astype(bool)
        for off in np.flatnonzero(ground[:-1]&~ground[1:])+1:
            land=np.flatnonzero(ground[off:])
            if off<50 or not len(land) or not 2<=land[0]<=17: continue
            path=t[off:off+land[0]+1,:3]-t[off,:3]
            swings.append((path[-1,0],sign*path[-1,1],abs(path[:,0]).max(),path[:,2].max()))
        print('left' if sign==1 else 'right',leg,len(swings),'median dx, signed dy, peak |dx|, lift mm',
              np.median(swings,axis=0).round(1) if swings else '-',flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    scene=flat_bench()
    for f in sys.argv[1:]:
        print(f,flush=True)
        actor=Actor(Path(f))
        for sign in [1,-1]: measure(scene,actor,sign)
