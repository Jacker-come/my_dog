"""Rebuild a selected V23 network from the saved offline search results.

Only the existing final linear layer changes. The search projections and
simulation metrics are training artifacts and never loaded by the actor.
"""
import argparse
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.snapshot import write_snapshot
from deploy.policy import Actor

BASE = ROOT / 'logs/m3/precision/2026-12-22_12-51-37_m3_v22_recovery/model_2400.pt'


def build(search):
    state = torch.load(BASE, map_location='cpu', weights_only=True)
    assert Actor(BASE).rolling is None
    with np.load(search) as data:
        # Two rank-one updates obtained by batched simulator evaluation.
        delta = data['side'] + data['ascent']
    assert delta.shape == (16, 65) and np.isfinite(delta).all()
    actor = state['actor_state_dict']
    actor['mlp.6.weight'] += torch.from_numpy(delta[:, :64])
    actor['mlp.6.bias'] += torch.from_numpy(delta[:, 64])
    assert torch.count_nonzero(actor['mlp.0.weight'][:, 265:305]) == 0
    state['infos'] = dict(m3_task='M3-Precision', turn_threshold=.08,
                          method='V23 offline weight search', initial_actor=str(BASE.relative_to(ROOT)))
    folder = BASE.parent.parent / datetime.now().strftime('%Y-%m-%d_%H-%M-%S_m3_v23_balance')
    folder.mkdir()
    (folder / 'search.npz').write_bytes(search.read_bytes())
    torch.save(state, folder / BASE.name)
    write_snapshot(folder, extra=dict(experiment='m3_v23_balance', initial_actor=str(BASE)))
    print(folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('search', type=Path, help='Archived V23 search.npz')
    build(parser.parse_args().search)
