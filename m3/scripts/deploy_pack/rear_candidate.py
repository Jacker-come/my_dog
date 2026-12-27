"""Build an isolated file-only motor map, preserving the site's USB assignments."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

PROFILE = Path(__file__).resolve().parents[2] / 'config/rear_hip_candidate.json'


def candidate(source):
    profile = json.loads(PROFILE.read_text())
    cfg = deepcopy(source)
    if cfg.get('profile') or len(cfg['motors']) != 16:
        raise ValueError('Expected unmodified V33 mapping')
    for i, row in enumerate(cfg['motors']):
        leg, axis = divmod(i, 4)
        name = ('FL','FR','RL','RR')[leg] + '_' + ('hip','thigh','calf','foot')[axis] + '_joint'
        if (row['slot'], row['name'], row['sign']) != (i, name, -1 if leg % 2 and axis else 1):
            raise ValueError(f'Unexpected original mapping at {name}')
        if name in profile['signs']:
            row['sign'] = profile['signs'][name]
    if profile['profile'] != 'rear_hip_candidate' or profile['simulation_only'] is not True or (
            profile['signs'] != {'RL_hip_joint': -1, 'RR_hip_joint': -1}):
        raise ValueError('Unexpected candidate settings')
    cfg.update(profile=profile['profile'], simulation_only=True)
    return cfg


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    src = args.source / 'mapping.json'
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest + '  mapping.json' not in (args.source / 'SHA256SUMS').read_text().splitlines():
        raise ValueError('Source mapping checksum mismatch')
    cfg = candidate(json.loads(src.read_text()))
    args.dest.mkdir(parents=True, exist_ok=False)
    (args.dest / 'mapping.json').write_text(json.dumps(cfg, indent=2))
