"""Reproduce the V24 actor from the two stages of offline weight search."""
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

BASE = ROOT / 'logs/m3/precision/2026-12-22_14-02-37_m3_v23_balance/model_2400.pt'


def build(search):
    state = torch.load(BASE, map_location='cpu', weights_only=True)
    assert Actor(BASE).rolling is None
    weights = state['actor_state_dict']
    with np.load(search) as data:
        for stage in ('joint_search', 'pitch_refinement'):
            delta = data[stage]
            if delta.shape != (16, 65) or not np.isfinite(delta).all():
                raise ValueError(f"Invalid search result for {stage}")
            weights['mlp.6.weight'] += torch.from_numpy(delta[:, :64])
            weights['mlp.6.bias'] += torch.from_numpy(delta[:, 64])
    assert torch.count_nonzero(weights['mlp.0.weight'][:, 265:305]) == 0
    state['infos'] = dict(m3_task='M3-Precision', turn_threshold=.08,
                          method='V24 offline weight search', initial_actor=str(BASE.relative_to(ROOT)))
    folder = BASE.parent.parent / datetime.now().strftime('%Y-%m-%d_%H-%M-%S_m3_v24_balance')
    folder.mkdir()
    (folder / 'search.npz').write_bytes(search.read_bytes())
    torch.save(state, folder / BASE.name)
    write_snapshot(folder, extra=dict(experiment='m3_v24_balance', initial_actor=str(BASE)))
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('search', type=Path, help='Archived V24 search.npz')
    build(parser.parse_args().search)
