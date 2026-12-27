"""Independent simulation only: stress motion with delayed feedback and joint drag."""
from collections import deque
from pathlib import Path
import argparse
import multiprocessing as mp
import numpy as np
import torch
from bench_crest import Actor, flat_bench, start, State
from m3.runtime.deploy.gait_trace import GaitTrace
from m3.runtime.deploy.motion import INPUT, MAX_CMD


def run_trial(job):
    path, lag, friction, axis, drive_lag, noise, tyre_drag, hip_shift, rear_sign, *probe = job
    s = flat_bench()
    actor = Actor(path)
    ctrl = start(s,actor)
    # set_passive clears joint drag on entering RL. Apply the test value afterwards.
    s.model.dof_frictionloss[s.vi[:12]] = friction
    s.model.dof_frictionloss[s.vi[12:]] = tyre_drag
    # Delay sensor samples only. Physical PD still uses instantaneous motor state.
    # Simulate an encoder/command convention mismatch after standing.
    # Apply both directions of the virtual motor interface, including effort.
    signs = np.ones(16)
    signs[[6,9]] = rear_sign
    queue = deque([s.state.previous]*lag)
    update = s.state.update
    def delayed(frame,dt):
        frame.position = frame.position * signs
        frame.dq = frame.dq * signs
        frame.torque = frame.torque * signs
        queue.append(frame)
        update(queue.popleft(),dt)
    s.state.update = delayed
    rng = np.random.default_rng(33)
    apply = s.step
    targets = deque([(ctrl.target.copy(),ctrl.wheel.copy())]*drive_lag)
    # Sensitivity trial, not an estimate of physical encoder zeros.
    bias = np.zeros(12)
    bias[::3] = np.array([.13,-.12,-.21,.22])*hip_shift
    # Replay only the alternating component, then remove it to test recovery.
    def drive(q,w,k,d,wk):
        targets.append((q.copy(),w.copy()))
        old_q,old_w = targets.popleft()
        apply(old_q*signs[:12]-bias,old_w,k,d,wk)
        s.state.q = s.state.q + bias
        if noise:
            # Sensor perturbation only; leave motor PD and true qvel untouched.
            s.state.dq = s.state.dq + rng.normal(0,noise,16)
        if probe and 600 <= i < 1400:
            s.state.dq = s.state.dq + (-1)**(i//8) * probe[0]
    s.step = drive
    ctrl.gait_trace = GaitTrace()
    cmd = np.zeros(3)
    cmd[abs(axis)-1] = np.sign(axis)*INPUT[abs(axis)-1]
    actual = []
    for i in range(1800):
        ctrl.step(cmd)
        if i == 599:
            np.testing.assert_allclose(ctrl.command, cmd*MAX_CMD/INPUT, atol=1e-6)
        if ctrl.state != State.RL:
            return rear_sign,lag,friction,drive_lag,noise,tyre_drag,hip_shift,axis,'failed',ctrl.state.name
        if i>=600:
            R = s.data.body('base').xmat.reshape(3,3)
            actual.append([*(R.T@s.speed[:3])[:2],(R@s.gyro)[2]])
    y = ctrl.gait_trace.data['filtered'][75:ctrl.gait_trace.n]
    if probe:
        def calf_delta(segment):
            return round(float(abs(np.diff(segment[:,8])).mean()), 5)
        return path.name, lag, round(float(np.linalg.norm(probe[0])), 2), calf_delta(y[8:99]), calf_delta(y[110:]), round(float(np.mean(actual,axis=0)[0]),3)
    ripple = np.abs(np.diff(y,axis=0)).mean(axis=0).max()
    return rear_sign,lag,friction,drive_lag,noise,tyre_drag,hip_shift,axis,np.round(np.mean(actual,axis=0),3),round(float(ripple),4)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument("--compare-rear",action="store_true")
    parser.add_argument("--probe", type=Path, help="Real gait trace with forward segment at 4.35–6.35 s")
    parser.add_argument("--models", nargs="+", type=Path, default=[])
    args=parser.parse_args()
    torch.set_num_threads(1)
    jobs=[(args.model,t,f,k,d,n,w,b,1) for t,f,d,n,w,b in [
        (0,0.,0,0.,0.,0), (0,.5,0,.05,0.,0), (1,.5,2,.05,0.,0), (2,.5,3,.05,0.,0),
        (2,.5,3,.05,.35,0), (3,1.5,3,.05,.35,0), (4,2.5,2,.05,.35,0),
        (2,.5,3,.05,.35,.5), (2,.5,3,.05,.35,1), (2,.5,3,.05,.35,-.5)]
        for k in (1,-1,2,-2,3,-3)]
    if args.compare_rear:
        jobs = [(args.model,t,.5,k,t,.05,0.,0,sign)
                for t in (0,2) for sign in (1,-1) for k in (1,-1,2,-2,3,-3)]
    if args.probe:
        with np.load(args.probe, allow_pickle=False) as data:
            t = data["monotonic_s"].ravel()
            t = t - t[0]
            interval = (t > 4.35) & (t < 6.35)
            speeds = data["dq"][interval]
            if speeds.shape != (100,16) or not np.all(data["cmd"][interval,0] > .22):
                parser.error("Expected 100 forward samples")
            amp = (speeds[::2] - speeds[1::2]).mean(0) / 2
        jobs = [(model,t,.5,1,t,.05,0.,0,1,amp*gain)
                for model in [args.model,*args.models] for t in (0,2) for gain in (.5,1.)]
        print("model lag disturbance_norm calf_delta_on calf_delta_recovery vx")
    else:
        print("rear_sign feedback_lag friction drive_lag noise tyre_drag hip_bias axis [vx vy yaw_rate] ripple")
    with mp.get_context('fork').Pool(3, maxtasksperchild=5) as pool:
        for row in pool.imap(run_trial,jobs):
            print(*row,flush=True)
