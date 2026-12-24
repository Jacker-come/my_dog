"""M3 sensor-controller simulation. Only scoring reads course coordinates."""
import sys
import numpy as np
import torch
from bench_m3_crest import Actor, Scene, State, start, flat_bench


def stairs(actor):
    s = Scene(True)
    c = start(s, actor)
    rows = []
    for tick in range(3200):
        c.step((.3, 0, 0))
        assert c.state == State.RL
        if tick % 8:
            continue
        x = -s.data.geom_xpos[s.wheels, 0]
        rows.append(np.r_[s.wheel_x[:2], x[:2], s.heights[:2]-.07, s.support[:2]])
        if x[2:].min() > 4.5:
            break
    r = np.array(rows)
    for step in (1, 2):
        for j, side in enumerate(('FL', 'FR')):
            events = np.flatnonzero((abs(r[:, 4+j]-.12*step) < .015) &
                                    (r[:, 6+j] > 0) & (r[:, 2+j] > 3.75+.32*(step-1)))
            assert len(events), (step, side, 'no landing')
            t = events[0]
            leg = r[t:t+30, j]*100
            wheel = r[t:t+40, 2+j]*100
            assert len(wheel) == 40
            print('step', step, side, 'time_s', t*.02,
                  'peak_cm, extra_cm, retract_cm, rollback_cm',
                  np.round([leg.max(), leg.max()-leg[0], drawdown(leg), drawdown(wheel)], 2))


def drawdown(x):
    return (np.maximum.accumulate(x)-x).max()


def turns(actor):
    s = flat_bench()
    for sign in (1, -1):
        c = start(s, actor)
        origin = s.data.qpos[:2].copy()
        rows = []
        for tick in range(1600):
            c.step((0, 0, .6*sign))
            assert c.state == State.RL
            if tick % 8 == 7:
                rows.append(np.r_[100*(origin-s.data.qpos[:2]), s.data.qvel[5]])
        r = np.array(rows)
        print('turn', sign, '1.5s min/max x cm, 4s drift cm, steady yaw rad/s',
              np.round([r[:75, 0].min(), r[:75, 0].max(),
                        np.linalg.norm(r[-1, :2]), r[100:, 2].mean()], 2))


if __name__ == '__main__':
    torch.set_num_threads(1)
    for path in sys.argv[1:]:
        print(path, flush=True)
        actor = Actor(path)
        stairs(actor)
        turns(actor)
