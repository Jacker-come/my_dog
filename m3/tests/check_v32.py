"""Offline V31/V32 configuration, scoring, and checkpoint selection checks."""
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.replay.path_trace import PathTrace
from m3.rl.cli import prepare_training
from m3.rl.training.proprio import executed, reserved
from m3.rl.versions.precision_v32 import durations, LongCfg
from m3.scripts.select_model import publish


def config(version):
    args, setup = prepare_training("M3-Precision", [f"--m3-v{version}"])
    env = setup.env_factory()
    assert not args and not env.rewards
    setup(SimpleNamespace(env=env, agent=SimpleNamespace(actor=SimpleNamespace(distribution_cfg={}))))
    assert env.m3_version == version and env.m3_recipe.mask == ('stairs','flat')
    assert env.train_loss_mask and env.train_loss_mask_flat
    assert type(env.actions['legs']) is env.m3_recipe.leg_action
    assert type(env.actions['wheels']) is env.m3_recipe.wheel_action
    for group in env.observations.values():
        for key in ('wheel_contact', 'wheel_air_time'):
            assert group.terms[key].func is reserved
    return env


def main():
    a,b = config(31),config(32)
    assert len(a.rewards)==80 and len(b.rewards)==82
    assert 'side_line' not in a.rewards and 'v31_lateral_yaw_drift' not in b.rewards
    assert a.rewards['tilt'] is not b.rewards['tilt']
    assert b.observations['actor'].terms['last_action'].func is executed
    assert not b.m3_recipe.zero_wheels and type(b.commands['twist']) is LongCfg
    buckets = torch.tensor([.1,.4,.8,.95])
    assert durations(buckets,torch.zeros(4)).tolist()==[2,5,10,8]
    assert durations(buckets,torch.ones(4)).tolist()==[5,10,20,12]
    trace = PathTrace()
    data = {}
    writer = SimpleNamespace(add_scalar=lambda k,v,t: data.update({k:v}))
    for i,xy in enumerate([(0.,0.),(-.2,.05)]):
        trace.record(writer,i,[0,.3,0],xy,math.pi/2,0.,0.,[0]*4,[0]*4)
    assert abs(data['Path/lateral_drift_m']-.05)<1e-6
    assert len(data)==13
    with TemporaryDirectory() as tmp:
        for step,issues,score in ((1,[],8),(2,['roll'],6),(3,['stairs'],3)):
            path = Path(tmp)/f'model_{step}.pt'
            path.touch()
            publish(path,{'issues':[]},{'issues':issues,'score':score})
        assert (Path(tmp)/'validation/recommended.txt').read_text().strip()=='model_1.pt'
    print('PASS V31/V32 independent recipes, observations, timing, path trace and ranking')


if __name__=="__main__":
    main()
