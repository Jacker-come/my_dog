"""Offline supervised fitting of the policy head. Never changes runtime controls."""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from bench_crest import Actor, Scene, flat_bench, State, start


def collect(job):
    model,cmd,delay,stairs=job
    actor=Actor(model)
    scene=Scene(True) if stairs else flat_bench()
    c=start(scene,actor)
    for _ in range(delay):
        c.step()
    features,positions=[],[]
    def record(layer, inputs, output):
        features.append(inputs[0].numpy().copy()[0])
        d=scene.data
        base=d.body('base')
        xyz=(d.geom_xpos[scene.wheels]-base.xpos)@base.xmat.reshape(3,3)
        positions.append(xyz[[0,1,3,2],0])
    actor.mlp[-1].register_forward_hook(record)
    for i in range(3600 if stairs else 2000):
        c.step(cmd if stairs or i<1680 else (0,0,0))
        if c.state!=State.RL:
            raise RuntimeError((cmd,c.state))
    return np.array(features,dtype=float),np.array(positions),cmd[1]


def fit(samples,lag,ridge):
    # Linearize wheel x near the standing pose: dX/d(thigh action) ~ -0.16 m.
    # Center per rollout to preserve each leg's support point and body pitch.
    H,Y=[],[]
    for features,x,side in samples:
        y=np.zeros((len(x),4))
        weight=np.full(len(x),3.)
        if side:
            a=x[72+lag:195+lag]
            y[72:195]=(a-a.mean(0))/.16
            weight[72:195]=1.
        H.append(features*weight[:,None])
        Y.append(y*weight[:,None])
    h,y=np.vstack(H),np.vstack(Y)
    return np.linalg.solve(h.T@h+ridge*np.eye(h.shape[1]),h.T@y).T


def save(source,path,delta):
    state=torch.load(source,map_location='cpu',weights_only=True)
    weights=state['actor_state_dict']
    weights['mlp.6.weight'][1:12:3]+=torch.as_tensor(delta,dtype=torch.float32)
    torch.save({'actor_state_dict':weights,'infos':state['infos']},path)


def rollout(job):
    source, change, sign = job
    net = Actor(source)
    with torch.no_grad():
        net.mlp[-1].weight[1:12:3].add_(torch.as_tensor(change, dtype=torch.float32))
    s = flat_bench()
    c = start(s, net)
    initial = s.data.body('base')
    origin = initial.xpos.copy()
    heading = initial.xmat.copy().reshape(3,3)
    feet, path = [], []
    for i in range(3200):
        c.step((0,.30*sign,0))
        if c.state != State.RL:
            raise RuntimeError(c.state)
        if i%8 != 7:
            continue
        base = s.data.body('base')
        R = base.xmat.reshape(3,3)
        feet.append(((s.data.geom_xpos[s.wheels]-base.xpos)@R)[:,:2])
        relative = heading.T@R
        x,y,_ = (base.xpos-origin)@heading
        yaw = np.degrees(np.arctan2(relative[1,0],relative[0,0]))
        path.append([x,sign*y,yaw])
    f = np.array(feet)
    x,y,yaw = np.array(path).T
    dx,dy = np.percentile(abs(f[80:]-f[75:-5])*1000,95,axis=0).T
    return [x[-25:].mean(),yaw[-25:].mean(),(yaw[-50:].mean()-yaw[100:150].mean())/5,
            (y[-1]-y[74])/6.5, dx.mean(),dx.max(),dy.mean()]


def loss(rows):
    x,yaw,rate,speed,mean,peak,travel = rows.reshape(-1,2,7).T
    return ((x/.065)**2+(yaw/3)**2+(rate/.45)**2+((speed-.30)/.035)**2+
            ((mean-9).clip(0)/3)**2+((peak-14).clip(0)/4)**2+
            ((36-travel).clip(0)/3)**2).mean(0)


def search(args,pool,basis):
    rng = np.random.default_rng(33)
    center = np.repeat([0.,2.6,0.],4)
    candidates = np.vstack([center,center+np.eye(12)*1.6,center-np.eye(12)*1.6])
    def delta(w):
        return np.einsum('ij,ijk->jk',w.reshape(3,4),basis)
    W = np.empty((0,12))
    Y = np.empty((0,14))
    for i in range(4):
        jobs = [(args.model,delta(w),k) for w in candidates for k in (1,-1)]
        rows = np.array(pool.map(rollout,jobs,chunksize=1)).reshape(-1,14)
        Y = np.vstack((Y,rows))
        W = np.vstack((W,candidates))
        cost = loss(Y)
        np.savez(args.out/'search.npz',W=W,Y=Y,cost=cost,basis=basis)
        best = cost.argsort()[:5]
        for j in best:
            save(args.model,args.out/f's{j}.pt',delta(W[j]))
            print(i,j,round(cost[j],2),Y[j].round(3),flush=True)
        if i == 3:
            break
        # Use the local linear model only to propose trials. Rank by simulation.
        design = np.c_[np.ones(len(W)),W-center]
        slope = np.linalg.lstsq(design,Y,rcond=None)[0]
        draws = rng.normal(size=(60000,12))*[1.2,.9,.6][i]+W[rng.choice(best,60000)]
        draws = np.clip(draws,center-3,center+3)
        scores = loss(np.c_[np.ones(len(draws)),draws-center]@slope)
        candidates = draws[scores.argsort()[:12]]


def transition_features(job):
    """Teacher features during a direction change and during steady movement."""
    model, mu, sign, delay = job
    net = Actor(model)
    scene = flat_bench()
    scene.model.geom_friction[scene.wheels,0] = mu
    ctrl = start(scene,net)
    for _ in range(delay):
        ctrl.step()
    features = []

    def capture(layer, inputs, output):
        features.append(inputs[0].numpy().copy()[0])

    handle = net.mlp[-1].register_forward_hook(capture)
    for direction, ticks in [(sign,1000),(0,600),(-sign,1000),(sign,1000)]:
        for _ in range(ticks):
            ctrl.step((0,.3*direction,0))
            if ctrl.state != State.RL:
                raise RuntimeError(ctrl.state)
    handle.remove()
    h = np.array(features,dtype=float)
    assert len(h) == 450
    return h[375:420], np.vstack((h[75:125],h[275:325],h[435:450]))


def finalize(args,pool):
    # Fixed selection from the V33 model_999 closed-loop sweep. Reproduce the
    # selected policy from search.npz, with no dependency on other checkpoints.
    with np.load(args.finalize) as data:
        weights, basis = data['W'], data['basis']
    source = Actor(args.model).mlp[-1].weight.detach()[1:12:3]
    def candidate(index):
        delta = np.einsum('ij,ijk->jk', weights[index].reshape(3,4), basis)
        return (source + torch.tensor(delta,dtype=torch.float32)) - source
    # The motion tests selected this point between two ridge fits.
    change = (source + (.6*candidate(37)+.2*candidate(38)) - source).numpy()
    jobs = [(args.model,mu,sign,t) for mu,t in [(1.1,0),(.8,0),(1.4,0),(1.1,104)]
            for sign in (1,-1)]
    samples = pool.map(transition_features,jobs)
    reverse, steady = [np.vstack(x) for x in zip(*samples)]
    gram = steady.T@steady + 100*np.eye(steady.shape[1])
    # Least squares with a penalty on changing the teacher during reversals.
    delta = np.linalg.solve(gram+3*(reverse.T@reverse), gram@change.T).T
    save(args.model,args.out/'model_15.pt',delta)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--finalize',type=Path,help='Reproduce the V33 P15 fit from search.npz')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    cmds=[(0,.3,0),(0,-.3,0)]
    jobs=[(args.model,c,t,False) for c in cmds for t in (0,64,168)]
    jobs.extend((args.model,c,0,False) for c in ((.3,0,0),(-.3,0,0),(0,0,.6),(0,0,-.6)))
    jobs.append((args.model,(.3,0,0),0,True))
    with mp.get_context('fork').Pool(5) as pool:
        if args.finalize:
            finalize(args,pool)
            sys.exit(0)
        samples=pool.map(collect,jobs)
        basis=np.stack([fit(samples,lag,50.)*1.3 for lag in (2,4,6)])
        search(args,pool,basis)
