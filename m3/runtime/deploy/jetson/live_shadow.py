"""Input-only M3 monitor. No actuator transport. Ctrl+C or LB+X terminates."""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from contextlib import ExitStack

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from shadow import Actor, ROOT, Controller, DT, RobotState, SensorFrame, mapping, np, require
from live_inputs import Inputs


class Feedback:
    """Controller backend which consumes fresh feedback and discards all targets."""
    def __init__(self,cfg,source):
        self.source=source
        self.order,self.sign=mapping(cfg)
        self.state=RobotState()
        self.timestamp=None
        self.key=''
        self.cmd=(0.,0.,0.)

    def next_frame(self):
        row,self.key,self.cmd=self.source()
        require(row.shape==(59,) and np.isfinite(row).all(),'invalid/missing telemetry')
        require(abs(np.linalg.norm(row[49:53])-1)<.01,'invalid quaternion')
        require(len(self.cmd)==3 and np.isfinite(self.cmd).all(),'bad Xbox command')
        if self.timestamp is not None:
            require(abs(row[0]-self.timestamp-DT)<.0005,'stream not synchronized at 400 Hz')
        self.timestamp=row[0]
        motors=(row[1:49].reshape(3,16)*self.sign)[:,self.order]
        return SensorFrame(*motors,row[49:53],row[53:56],row[56:])

    def reset(self,spawn,pose,height):
        self.state.reset(self.next_frame(),pose,DT)

    def set_passive(self,passive):
        pass

    def step(self,q,wheel,kp,kd,wk):
        require(np.isfinite(q).all() and np.isfinite(wheel).all(),'invalid inference target')
        self.state.update(self.next_frame(),DT)


class TimedInputs:
    def __init__(self,devices):
        self.devices=devices
        self.deadline=None

    def __call__(self):
        if self.deadline is None:
            warm=time.monotonic()+.3
            while time.monotonic()<warm:
                pass
            if hasattr(self.devices,'wait_async_legs'):
                self.devices.wait_async_legs()
                self.devices.imu.reset_input_buffer()
                hold=time.monotonic()+.002
                while time.monotonic()<hold:
                    pass
            row,event,cmd=self.devices.read(.035)
            self.deadline=time.monotonic()+DT
            row[0]=self.deadline
            return row,event,cmd
        self.deadline+=DT
        delay=self.deadline-time.monotonic()
        require(delay>-.005,'computation overrun')
        while time.monotonic()<self.deadline:
            pass
        row,event,cmd=self.devices.read(DT)
        row[0]=self.deadline
        return row,event,cmd


def process(actor,source,steps,log,expected=None):
    backend=Feedback(actor.cfg,source)
    controller=Controller(backend,actor)
    count=0
    maximum=0.
    for i in range(steps):
        if backend.key:
            controller.request(backend.key)
        controller.step(backend.cmd)
        if actor.calls:
            x,y=actor.calls.pop()
            if expected is not None:
                ref=expected[count]
                require(int(ref[0])==i+140,'policy cycle mismatch')
                maximum=max(maximum,float(abs(ref[1:316]-x[0]).max()),float(abs(ref[316:]-y[0]).max()))
            count+=1
            if log:
                log.write(json.dumps(dict(tick=i,state=controller.state.name,cmd=controller.command.tolist(),
                    contact=backend.state.contacts()[0].tolist(),velocity=backend.state.speed.tolist(),
                    action=y[0].tolist()),allow_nan=False)+'\n')
    if expected is not None:
        require(count==len(expected) and maximum<1e-4,'failed parity')
    return dict(cycles=steps,calls=count,state=controller.state.name,max_error=maximum if expected is not None else None)


def replay(actor):
    for name in ('flat','stairs','ramp','turn'):
        with np.load(ROOT/(name+'.npz'),allow_pickle=False) as f:
            raw,trace,expected=f['raw'],f['trace'],f['predictions']
        def stream():
            for i,row in enumerate(raw):
                control=trace[i-140,:4] if 140<=i<len(raw)-1 else (0,0,0,0)
                yield row,chr(int(control[0])) if control[0] else '',control[1:]
        print(name,process(actor,iter(stream()).__next__,len(trace),None,expected),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--listen',action='store_true',help='Read-only register/status polling. No control frames.')
    parser.add_argument('--seconds',type=int,default=10,choices=range(1,121),metavar='1..120')
    args=parser.parse_args()
    actor=Actor(ROOT.parent/'offline')
    if not args.listen:
        replay(actor)
    else:
        folder=HERE/'logs'
        folder.mkdir(exist_ok=True)
        path=folder/f'{time.time_ns()}.jsonl'
        print('SHADOW ONLY',path,flush=True)
        with path.open('x') as log:
            try:
                gc.collect()
                gc.disable()
                sys.setswitchinterval(.0005)
                try: os.sched_setaffinity(0,{2})
                except OSError: pass
                with ExitStack() as stack:
                    devices=Inputs(stack,actor.cfg)
                    devices.start_async()
                    stack.callback(devices.stop_async)
                    devices.wait_async_legs()
                    print('Xbox and drive register checks passed',flush=True)
                    print(process(actor,TimedInputs(devices),args.seconds*400,log))
            except (Exception,KeyboardInterrupt) as error:
                msg=f'{type(error).__name__}: {error}'
                log.write(json.dumps({'stopped':msg})+'\n')
                sys.exit('SHADOW STOP '+msg)
