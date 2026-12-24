"""Regression tests for the packaged M3 policy. Only the scoring harness sees map coordinates."""
import sys
from pathlib import Path
from bench_m3_crest import start, flat_bench, Scene, Actor, State, np, torch


def straight(actor):
    scene = flat_bench()
    controller = start(scene, actor)
    z0 = scene.data.qpos[2]
    for sign in (1,-1):
        samples = []
        for i in range(2000):
            controller.step((sign*.3,0,0) if i<1200 else (0,0,0))
            assert controller.state == State.RL
            if i%8 == 0:
                samples.append([scene.data.qpos[2]-z0, *scene.gravity[:2], -scene.data.qvel[0]])
        samples = np.asarray(samples)
        height = np.abs(samples[:,0]).max()
        tilt = np.degrees(np.arcsin(np.linalg.norm(samples[:,1:3],axis=1))).max()
        speed = samples[100:150,3].mean()
        print('straight', sign, 'peak height change mm', round(height*1000,2),
              'peak tilt deg',round(tilt,2),'speed',round(speed,3),flush=True)
        assert height<.012 and tilt<2.5 and abs(speed-sign*.30)<.035


def stairs(scene, actor, trigger):
    controller = start(scene, actor)
    release = crest = None
    for i in range(5700):
        pause = release is not None and i-release<400
        controller.step((0,0,0) if pause or crest is not None else (.3,0,0))
        assert controller.state == State.RL
        if i%8:
            continue
        # Simulated operator releases the stick for 1 s, then drives to the platform.
        x = -scene.data.geom_xpos[scene.wheels,0]
        if trigger is not None and release is None and x[:2].min()>trigger:
            release = i
        if crest is None and x[2:].min()>4.41 and scene.heights[2:].min()>.41:
            crest = i
        if crest is not None and i-crest>=800:
            break
    print('pause at',trigger,'release tick',release,'crest tick',crest,'wheel x',x.round(2),flush=True)
    assert trigger is None or release is not None
    assert crest is not None and i-crest>=800
    assert (abs(scene.heights-.43)<.03).all() and (x>4.39).all() and (x<5.19).all()


if __name__ == '__main__':
    torch.set_num_threads(1)
    actor = Actor(Path(sys.argv[1]))
    assert actor.rolling is not None
    straight(actor)
    scene = Scene(True)
    for point in (None,3.82,4.12,4.45):
        stairs(scene,actor,point)
