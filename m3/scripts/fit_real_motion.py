"""Offline ridge distillation on M3 real feedback. Outputs inference-only actors."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from m3.runtime.deploy.policy import Actor


def load_trace(path):
    with np.load(path, allow_pickle=False) as data:
        x = torch.from_numpy(data['obs']).float()
        u = torch.from_numpy(data['actor']).float()
        cmd = torch.from_numpy(data['cmd']).float()
        stamp = torch.from_numpy(data['monotonic_s']).flatten()
    if not torch.isfinite(x).all() or x.shape != (len(cmd),315):
        raise ValueError('Invalid trace')
    return x,u,cmd,stamp


def variation(y, mask):
    return y.diff(dim=0)[mask[1:] & mask[:-1],:12].abs().mean().item()


def alternating_features(x):
    # Fourth difference across each five-frame history. This keeps constant
    # and smoothly varying signals in the original first-layer subspace.
    coeff = torch.tensor([1.,-4.,6.,-4.,1.],dtype=x.dtype)/16
    return torch.cat([(x[:,a:b].reshape(len(x),5,-1)*coeff[None,:,None]).sum(1)
                      for a,b in [(0,15),(105,165),(165,185),(185,265)]],1)


@torch.no_grad()
def fit(model, trace, output):
    actor = Actor(model)
    if actor.version != 33 or actor.profile != 'raw':
        raise ValueError('Expected raw V33')
    x,recorded,cmd,t = load_trace(trace)
    torch.testing.assert_close(actor(x),recorded,atol=2e-5,rtol=0)
    forward = (cmd[:,0]>.22) & (cmd[:,1:].abs().amax(1)<.03)
    # Use early forward motion only. Never use the following validation
    # segments to calculate the weights.
    train = forward & (t-t[0]<40)
    valid = forward & (t-t[0]>50)
    if train.sum()<40 or valid.sum()<40:
        raise ValueError('Need separate sustained forward train and validation segments')
    normalized = ((x-actor.mean)/(actor.std+.01)).double()
    kernel = alternating_features(torch.eye(315,dtype=torch.float64))
    h = actor.mlp[0](normalized.float()).double()
    # Teacher labels are the symmetric temporal mean of hidden responses.
    ids = torch.where((train[2:] & train[1:-1] & train[:-2]) &
                      ((t[2:]-t[:-2]-.04).abs()<.004))[0]+1
    features = normalized[ids]@kernel
    residual = .25*(h[ids-1]+h[ids+1]-2*h[ids])
    gram = features.T@features
    delta = torch.linalg.solve(gram+torch.eye(len(gram),dtype=h.dtype)*.5,
                               features.T@residual)
    change = (kernel@delta).T
    state = torch.load(model, map_location='cpu', weights_only=True)
    weights = state['actor_state_dict']
    base = weights['mlp.0.weight'].clone()
    output.mkdir(exist_ok=False,parents=True)
    for percent in [0,30,50,65,80,100]:
        weights['mlp.0.weight'] = base + change.float()*(percent/100)
        path = output/f'model_{percent}.pt'
        torch.save(dict(actor_state_dict=weights,infos=state['infos']),path)
        y = Actor(path)(x)
        print(percent,'mean |delta leg action| train/validation',
              round(variation(y,train),5),round(variation(y,valid),5),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['model','trace','output']:
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    fit(args.model,args.trace,args.output)
