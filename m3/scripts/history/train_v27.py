"""Offline reverse recovery. Both teachers are used only for sample collection."""
from datetime import datetime
from pathlib import Path
import argparse
import os
import numpy as np
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from bench_crest import Actor, State, Scene, flat_bench, start
from common.train.snapshot import write_snapshot

ROOT = Path(__file__).resolve().parents[3] / 'logs/m3/precision'
BASE = Path(os.environ.get('BASE_CKPT', ROOT / '2026-12-22_14-35-11_m3_v25_ppo/model_9999.pt'))
REVERSE = Path(os.environ.get('REVERSE_CKPT', ROOT / '2026-12-22_14-15-54_m3_v24_balance/model_2400.pt'))


def collect():
    groups = {}
    for key, path, commands in [
        ('reverse', REVERSE, [(-.30,0,0),(-.15,0,0),(-.24,0,0)]),
        ('flat', BASE, [(.3,0,0),(0,.3,0),(0,-.3,0),(0,0,.3),(0,0,-.3)]),
        ('stairs', BASE, [(.3,0,0)])]:
        actor = Actor(path)
        assert actor.rolling is None and actor.stride is None
        rows = []
        def capture(module, inputs, output):
            rows.append(torch.cat((inputs[0], output), 1))
        actor.register_forward_hook(capture)
        for j, cmd in enumerate(commands):
            s = Scene(True) if key == 'stairs' else flat_bench()
            c = start(s, actor)
            for _ in range(j*32):
                c.step()
            for i in range(5200 if key == 'stairs' else 1400):
                c.step(cmd)
                if c.state != State.RL:
                    raise RuntimeError((key, cmd, i))
                if key == 'stairs' and (-s.data.geom_xpos[s.wheels[2:],0]).min()>4.42:
                    break
            for _ in range(600):
                c.step()
                if c.state != State.RL:
                    raise RuntimeError((key, cmd, 'stop'))
        data = torch.cat(rows)
        data[:,265:305] = 0
        if key == 'reverse':
            data = data[data[:,42] < -.005]
        groups[key] = data.numpy()
        print(key, data.shape, flush=True)
    return groups


def train(groups, out):
    torch.manual_seed(27)
    student = Actor(BASE).cuda()
    teacher = Actor(BASE).cuda().requires_grad_(False)
    reverse = Actor(REVERSE).cuda().requires_grad_(False)
    rows = [torch.tensor(groups[k], device='cuda') for k in ('reverse','flat','stairs')]
    opt = torch.optim.Adam(student.parameters(), lr=.00008)
    for i in range(1, 1501):
        rev, flat, stairs = [v[torch.randint(len(v),(512,),device='cuda')] for v in rows]
        x = torch.cat((rev,flat,stairs))[:,:315].clone()
        # Correlated perturbations across the history to retain local feedback.
        for lo, hi, scale in [(0,15,.016),(15,30,.02),(45,105,.035),(105,165,.035),
                              (165,185,.025),(185,265,.05)]:
            x[:,lo:hi].view(len(x),5,-1).add_(torch.randn(len(x),1,(hi-lo)//5,device='cuda')*scale)
        with torch.no_grad():
            goal = torch.cat((reverse(x[:512]),teacher(x[512:])))
        # Preserve raw output on saturated channels too, so gradients do not vanish.
        raw = student.mlp((x-student.mean)/(student.std+.01))
        err = (raw.clamp(-1,1)-goal).square() + .1*(raw-goal).square()
        back, keep, climb = err.view(3,512,16).mean((1,2))
        loss = back + 4*keep + 4*climb
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i%500 == 0:
            print(i,back.item(),keep.item(),climb.item(),flush=True)
            assert torch.isfinite(loss)
            state = torch.load(BASE,map_location='cpu',weights_only=True)['actor_state_dict']
            state.update({'mlp.'+k:v.cpu() for k,v in student.mlp.state_dict().items()})
            assert not state['mlp.0.weight'][:,265:305].count_nonzero()
            info = dict(m3_task='M3-Precision',turn_threshold=.08,method='V27 supervised reverse recovery',step=i)
            torch.save(dict(actor_state_dict=state,infos=info),out/f'model_{i}.pt')


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',type=Path)
    args = parser.parse_args()
    folder = ROOT / datetime.now().strftime('%Y-%m-%d_%H-%M-%S_m3_v27_reverse')
    folder.mkdir()
    print(folder,flush=True)
    groups = dict(np.load(args.samples)) if args.samples else collect()
    np.savez_compressed(folder/'samples.npz',**groups)
    write_snapshot(folder,extra=dict(experiment='m3_v27_reverse',initial_actor=str(BASE),reverse_source=str(REVERSE)))
    train(groups,folder)
