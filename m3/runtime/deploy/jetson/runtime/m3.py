"""M3 deployment. Default and --pad never open motor ports."""
import sys, time, signal, argparse, gc, os, json
from contextlib import ExitStack
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE/'shadow/monitor'),str(BASE/'shadow')]
from live_shadow import Feedback, Controller, Actor, ROOT, np, require, DT
from deploy.gait_trace import GaitTrace
from deploy.controller import DEFAULT, DURATION, State
from deploy.motion import LEG_NM, WHEEL_NM
from deploy.model_config import JOINTS
from live_inputs import Pad, Inputs, request, classify, write_all

class RLTrace:
    """Last four seconds of proposed commands, including rejected frames."""
    def __init__(self):
        self.rows = np.zeros((round(4 / DT), 103))
        self.count = 0

    def add(self, ctrl, stick, state, q, wheel, k, d, wk, tau):
        r = self.rows[self.count % len(self.rows)]
        r[:6] = time.monotonic(), ctrl.elapsed, ctrl.await_motion, k, d, wk
        r[6:9] = stick
        r[9:12] = ctrl.command
        r[12:24] = q
        r[24:36] = state.q
        r[36:52] = state.dq
        r[52:68] = state.previous.torque
        r[68:80] = tau
        r[80:84] = wheel
        r[84:87] = state.gravity
        r[87:] = np.nan
        self.count += 1

    def save(self, folder):
        if not self.count:
            return
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = folder / f'rl_{time.time_ns()}.csv'
        fields = 'monotonic_s elapsed_s await_motion kp kd wk stick_x stick_y stick_yaw cmd_x cmd_y cmd_yaw'.split()
        for key, names in [('proposed_rad', JOINTS[:12]), ('actual_rad', JOINTS[:12]),
                           ('dq', JOINTS), ('feedback_Nm', JOINTS), ('estimated_Nm', JOINTS[:12]),
                           ('proposed_rad_s', JOINTS[12:])]:
            fields.extend(f'{joint}_{key}' for joint in names)
        fields.extend(['gx','gy','gz'])
        fields.extend(f'{joint}_encoded_estimate_Nm' for joint in JOINTS)
        rows = self.rows[:self.count]
        if self.count > len(self.rows):
            rows = np.roll(self.rows, -(self.count % len(self.rows)), axis=0)
        with path.open('x') as f:
            np.savetxt(f,rows,delimiter=',',header=','.join(fields),comments='',fmt='%.8f')
        print('RL trace',path)


class RiseTrace:
    """One bounded trace per run. File I/O only after motor shutdown requests."""
    def __init__(self):
        self.rows = np.zeros((int((DURATION+2)/DT)+4, 64))
        self.n = 0

    def add(self, t, target, state):
        if self.n >= len(self.rows):
            return
        r = self.rows[self.n]
        r[0] = t
        r[1:13] = target
        r[13:25] = state.q
        r[25:37] = state.dq[:12]
        r[37:49] = state.previous.torque[:12]
        r[49:53] = state.heights
        r[53:57] = state.support
        r[57] = state.gravity[2]
        r[58:60] = state.speed[:2]
        r[60:63] = state.gyro
        r[63] = time.monotonic()
        self.n += 1

    def save(self, folder):
        if not self.n:
            return
        from deploy.model_config import JOINTS
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = folder / f'rise_{time.time_ns()}.csv'
        fields = ['elapsed_s']
        for name in ('target_rad','actual_rad','velocity_rad_s','feedback_Nm'):
            fields.extend(f'{joint}_{name}' for joint in JOINTS[:12])
        for name in ('height_m','support'):
            fields.extend(f'{leg}_{name}' for leg in ('FL','FR','RL','RR'))
        fields.extend('gravity_z vx vy gx gy gz monotonic_s'.split())
        data = self.rows[:self.n]
        with path.open('x') as f:
            np.savetxt(f,data,delimiter=',',header=','.join(fields),comments='',fmt='%.8f')
        print('GET_UP trace',path)
        settled = data[data[:,0] >= DURATION]
        if len(settled):
            error = settled[:,13:25] - DEFAULT
            k = int(np.argmax(np.median(abs(error),axis=0)))
            print('GET_UP',JOINTS[k],'signed error rad min/median/max',
                  np.percentile(error[:,k],[0,50,100]).round(4),
                  'median feedback Nm',round(float(np.median(settled[:,37+k])),3),
                  'frames with any error >=0.21',int((np.max(abs(error),axis=1)>=.21).sum()),'/',len(error))


class RealController(Controller):
    """Separate stable four-wheel support from policy transfer readiness."""
    ready_time = 0.

    def supported(self):
        s = self.scene.state
        return (s.gravity[2] < -.9945 and s.support.all()
                and np.linalg.norm(s.speed[:2]) < .09
                and np.linalg.norm(s.gyro) < .35 and not s.contacts()[1]
                and np.isfinite(s.heights).all())

    def loaded_pose(self):
        # Special case for static load on the hip axes. Keep raw policy inputs.
        s = self.scene.state
        if not self.supported():
            return False
        error = (s.q - DEFAULT).reshape(4, 3)
        if abs(error[:, 1:]).max() >= .15 or abs(error[:, 0]).max() >= .25:
            return False
        dq = s.dq[:12]
        feedback = s.previous.torque[:12]
        # Check the complete joint vector against the stand PD law, in Nm.
        residual = feedback + 100. * error.ravel() + 5. * dq
        return (abs(dq).max() < .25 and abs(feedback).max() < 25.
                and abs(residual).max() < 3.)

    def stand_ready(self):
        return (super().stand_ready() or (self.supported() and
                abs(self.scene.state.q - DEFAULT).max() < .15) or self.loaded_pose())

    def level(self):
        return super().level() or (self.state == State.STAND and self.supported())

    def transfer_ok(self):
        if self.pending or self.scene.state.contacts()[1]:
            return False
        if np.max(abs(self.scene.state.q - DEFAULT)) < .15:
            return self.level()
        return self.loaded_pose()

    def fold_complete(self):
        # Only use this session's measured resting pose, never a learned offset.
        if getattr(self, 'rest_heights', None) is None:
            return super().fold_complete()
        s = self.scene.state
        ok = (abs(s.q - self.lie).max() < .12
              and abs(s.heights - self.rest_heights).max() < .035
              and s.gravity[2] < -.95 and np.linalg.norm(s.gyro) < .35
              and np.linalg.norm(s.speed) < .1 and abs(s.dq[:12]).max() < .35
              and abs(s.previous.torque[:12]).max() < 8.)
        self.fold_time = self.fold_time + DT if ok else 0.
        return self.fold_time >= .20

    def enter(self, state):
        if state == State.GET_UP:
            self.rest_heights = self.scene.state.heights.copy()
            self.lie = self.lie.copy()
        if state == State.GET_DOWN:
            self.fold_time = 0.
        super().enter(state)
        if state == State.RL:
            # Preserve loaded standing position until the first policy step.
            self.target = DEFAULT.copy()

    def step(self, velocity=(0., 0., 0.)):
        if (self.state == State.RL and self.await_motion and not self.pending
                and self.elapsed >= .5 and max(map(abs, velocity)) > .03
                and not self.transfer_ok()):
            self.enter(State.STAND)
            self.ready_time = 0.
        super().step(velocity)
        if self.state == State.STAND and self.transfer_ok():
            self.ready_time += DT
        else:
            self.ready_time = 0.

    def request(self, key):
        if key == 'c' and self.state == State.STAND:
            if self.ready_time < .20 or not self.transfer_ok():
                self.note = 'RL blocked ' + self.status()
                return
        super().request(key)

    def status(self):
        s = self.scene.state
        error = s.q - DEFAULT
        i = int(abs(error).argmax())
        return (f'support={s.support.astype(int).tolist()} '
                f'height_mm={(1000*s.heights).round(1).tolist()} '
                f'joint_error_rad={error.round(3).tolist()} '
                f'max_joint={i} err={error[i]:.3f} loaded_pose={self.loaded_pose()} '
                f'ready_ms={self.ready_time*1000:.0f} pending={self.pending}')


def gate_pad(key,cmd,mode):
    if key=='v':
        raise InterruptedError('Xbox stop')
    if not np.isfinite(cmd).all():
        raise ValueError('invalid Xbox command')
    if mode=='RL':
        return key,cmd
    # Never queue stick movement or an off-centre start/transfer.
    if any(cmd) and key in ('z','c'):
        key=''
    return key,(0.,0.,0.)


def pose_fault(mode,t,s,best):
    if mode not in ('GET_UP','GET_DOWN'):
        return f'{mode} controller fault at {t:.3f}s'
    reason='tilt' if s.gravity[2]>-.80 else 'timeout'
    err=abs(s.q-DEFAULT)
    return (f'{mode} {reason} at {t:.3f}s gravity_z={s.gravity[2]:.4f} '
            f'wheel_height_spread_mm={1000*np.ptp(s.heights):.1f} '
            f'support_FL_FR_RL_RR={s.support.astype(int).tolist()} '
            f'vxy={np.linalg.norm(s.speed[:2]):.3f} gyro={np.linalg.norm(s.gyro):.3f} '
            f'max_stand_error_rad={err.max():.3f} joint_index={err.argmax()} '
            f'best_stable_ms={best*1000:.1f}')


def encode(q,v,k,d,wheel):
    vmax=200 if wheel else 45
    require(-12.5<=q<=12.5 and abs(v)<=vmax and 0<=k<=100 and 0<=d<=5,'invalid MIT target')
    p=int((q+12.5)*65535/25)
    speed=int((v+vmax)*4095/(2*vmax))
    return (p<<48 | speed<<36 | int(k*4095/500)<<24 | int(d*4095/5)<<12 | 2047).to_bytes(8,'big')

def packet_effort(packet, pos, vel, wheel):
    # Reconstruct the MIT command including quantisation and feed-forward bias.
    n = int.from_bytes(packet, 'big')
    vmax, tmax = (200., 10.) if wheel else (45., 54.)
    q = (n >> 48) * (25./65535) - 12.5
    v = ((n >> 36) & 4095) * (2*vmax/4095) - vmax
    k = ((n >> 24) & 4095) * (500./4095)
    d = ((n >> 12) & 4095) * (5./4095)
    return k*(q-pos) + d*(v-vel) + (n & 4095)*(2*tmax/4095) - tmax


def bounded_packet(q, v, k, d, wheel, pos, vel):
    # Keep the rate-limited targets. Scale both gains only when the actual
    # encoded packet would exceed the simulated effort at the latest sample.
    limit = WHEEL_NM if wheel else LEG_NM
    packet = encode(q, v, k, d, wheel)
    tau = packet_effort(packet, pos, vel, wheel)
    if abs(tau) > limit:
        gain = (limit - (.12 if wheel else .35)) / abs(tau)
        packet = encode(q, v, k*gain, d*gain, wheel)
        tau = packet_effort(packet, pos, vel, wheel)
    require(abs(tau) <= limit, 'MIT effort envelope')
    return packet, tau


class Output(Feedback):
    def __init__(self,cfg,source,sink):
        super().__init__(cfg,source)
        self.sink=sink
        self.encoded=np.zeros(16)
        self.slots=[(r['observation'],r['sign']) for r in cfg['motors']]
    def step(self,q,wheel,kp,kd,wk):
        wheel=np.broadcast_to(wheel,(4,))
        require(q.shape==(12,) and np.isfinite(q).all() and np.isfinite(wheel).all(),'bad target')
        if kp:
            require(np.max(abs(q))<3.4,'position envelope')
        packets=[]
        for i,sign in self.slots:
            if i >= 12:
                packet,tau=bounded_packet(0,sign*float(wheel[i-12]),0,wk,True,
                                          0,sign*float(self.state.dq[i]))
            else:
                packet,tau=bounded_packet(sign*float(q[i]),0,kp,kd,False,
                                          sign*float(self.state.q[i]),sign*float(self.state.dq[i]))
            packets.append(packet)
            self.encoded[i]=sign*tau
        self.sink(packets,self.state,q,wheel,kp,kd,wk)
        self.last_target=q
        self.state.update(self.next_frame(),DT)

def check_motor_map(cfg):
    profile = cfg.get("profile")
    require(profile in (None, "rear_hip_candidate", "m3_rear_outward_minus_plus"), "unknown motor profile")
    rear = profile is not None
    if profile == "rear_hip_candidate":
        require(cfg.get("simulation_only") is True, "offline mapping only")
    # Independent oracle for the two physical rear hip slots.
    expected_signs = [-1 if (j % 4 and (j // 4) % 2) or (rear and j in (8,12)) else 1
                      for j in range(16)]
    require([r["sign"] for r in cfg["motors"]] == expected_signs, "motor sign mismatch")
    expected_names = [f"{leg}_{joint}_joint" for leg in ("FL","FR","RL","RR")
                      for joint in ("hip","thigh","calf","foot")]
    require([r["name"] for r in cfg["motors"]] == expected_names, "motor slot mismatch")
    return expected_signs


def check(actor):
    expected_signs = check_motor_map(actor.cfg)
    for name in ('flat','stairs','ramp','turn'):
        with np.load(ROOT/(name+'.npz')) as f:
            raw,trace,expected=f['raw'],f['trace'],f['predictions']
        def stream():
            for i,row in enumerate(raw):
                a=trace[i-140,:4] if 140<=i<len(raw)-1 else (0,0,0,0)
                yield row,chr(int(a[0])) if a[0] else '',a[1:]
        count=0
        def sink(frames,state,q,w,k,d,wk):
            nonlocal count
            require(len(frames)==16,'missing output')
            for j,frame in enumerate(frames):
                n=int.from_bytes(frame,'big')
                leg,axis=divmod(j,4)
                sign=expected_signs[j]
                if axis==3:
                    require(abs(((n>>36)&4095)*400/4095-200-sign*w[leg])<.098,'wheel order')
                else:
                    require(abs((n>>48)*25/65535-12.5-sign*q[3*leg+axis])<.00039,'leg order')
            count+=1
        scene=Output(actor.cfg,iter(stream()).__next__,sink)
        ctrl=RealController(scene,actor)
        ctrl.gait_trace=GaitTrace()
        calls=0
        for i in range(len(trace)):
            if scene.key: ctrl.request(scene.key)
            ctrl.step(scene.cmd)
            if actor.calls:
                x,y=actor.calls.pop()
                ref=expected[calls]
                require(ref[0]==i+140 and abs(ref[1:316]-x[0]).max()<1e-4 and
                        abs(ref[316:]-y[0]).max()<1e-4,'policy mismatch')
                calls+=1
        require(calls==len(expected),'missing inference')
        d=ctrl.gait_trace.data
        require(ctrl.gait_trace.n==calls,'trace count')
        for field,ref in [('obs',expected[:,1:316]),('actor',expected[:,316:]),('touch',expected[:,282:286]),('air_s',expected[:,302:306]),('phase',expected[:,314:316])]:
            actual=d[field][:calls]
            if field=='air_s': actual=np.clip(actual/.25,0,2)
            require(np.allclose(actual,ref,atol=1e-4),'trace mismatch '+field)
        print(name,count,'cycles',calls,'inferences',count*16,'mock packets')
    print('PASS 模拟输出通过，未连接驱动器。--pad 测试 Xbox，--inspect 只读检查驱动配置。')

def pad_test(stack):
    pad=Pad()
    pad.open(stack)
    print('Xbox OK | A 起立 | RB+十字上 策略 | B 趴下 | LB+X 退出测试 | 无电机输出')
    last=None
    while True:
        key,cmd=pad.poll()
        if key or cmd!=last:
            print(key or '-', 'vx %.3f vy %.3f yaw %.3f'%cmd)
        if key=='v': return
        last=cmd
        time.sleep(.02)

def inspect(dev):
    failures=[]
    for i,r in enumerate(dev.rows):
        port=dev.buses[r['serial_port']]
        ident=r['can_id']
        values=[]
        for reg in (9,10):
            msg=request(ident,0x33,reg)
            require(port.write(msg)==len(msg),'short register read')
            until=time.monotonic()+.1
            rec=None
            while not rec and time.monotonic()<until:
                for raw,_ in dev.parsers[port].feed(port.read(1024)):
                    rec=classify(raw,ident,0x33,reg,r['mst_id'])
                    if rec: break
                time.sleep(.001)
            require(rec is not None,'missing configuration '+r['name'])
            values.append(rec['value'])
        scales=tuple(dev.scales[i][x] for x in ('PMAX','VMAX','TMAX'))
        print(r['name'],'timeout(raw),mode',values,'scales',scales)
        if values[1]!=1 or scales!=((12.5,200,10) if ident==4 else (12.5,45,54)):
            failures.append(r['name'])
    require(not failures,'禁止带载，检查 MIT 模式及量程 '+str(failures))

class Drives(Inputs):
    active=False
    pending=None
    def batch(self,frames):
        buffers={}
        require(len(frames)==16,'incomplete batch')
        for row,data in zip(self.rows,frames):
            require(len(data)==8,'frame length')
            ident=row['can_id']
            packet=bytearray(request(ident,0xcc,0))
            packet[13:17]=ident.to_bytes(4,'little')
            packet[21:29]=data
            buffers.setdefault(row['serial_port'],[]).append(bytes(packet))
        return buffers
    def send(self,frames):
        for path,packets in self.batch(frames).items():
            for packet in packets:
                write_all(self.buses[path],packet)
    def stop(self):
        # A second terminal interrupt must not cut short the remaining buses.
        if not self.active: return
        disable=self.batch([b'\xff'*7+b'\xfd']*16)
        for _ in range(3):
            for path,packets in disable.items():
                try:
                    for packet in packets:
                        write_all(self.buses[path],packet)
                except Exception as e: print('disable failed',path,e)
            time.sleep(.004)
        self.active=False
        print('已请求失能，未确认停机，请现场确认动力断开')
    def source(self):
        if self.pending is None:
            self.pending=[encode(0,0,0,0,i%4==3) for i in range(16)]
        self.tick=getattr(self,'tick',0)+1
        self.due+=DT
        now=time.monotonic()
        delay=self.due-now
        gap=now-getattr(self,'_last_end',now)
        require(delay>-.003,
                f'loop overrun {delay*1000:.1f}ms tick {self.tick} '
                f'prev_read={getattr(self,"_last_read",0)*1000:.1f}ms '
                f'prev_send={getattr(self,"_last_send",0)*1000:.1f}ms '
                f'gap={gap*1000:.1f}ms')
        if delay>0:
            while time.monotonic()<self.due:
                pass
            self.last=time.monotonic()
            require(self.last-self.due<.0005,'scheduler overrun')
        else:
            self.last=time.monotonic()
        started=time.monotonic()
        row,key,cmd=self.read(DT)
        self._last_read=time.monotonic()-started
        self._last_end=time.monotonic()
        row[0]=self.due
        key,cmd=gate_pad(key,cmd,self.mode)
        return row,key,cmd
    def output(self,frames,state,q,w,k,d,wk):
        require(state.gravity[2]<-.80 and np.linalg.norm(state.gyro)<5,'attitude')
        require(abs(w).max()<=10 and abs(state.dq[12:]).max()<30,'wheel limit')
        require(abs(wk*(w-state.dq[12:])).max()<10,'wheel torque limit')
        if self.mode not in ('GET_UP','GET_DOWN'):
            tau = k*(q-state.q)-d*state.dq[:12]
            if self.mode == 'RL':
                self.rl_trace.add(self.ctrl,self.stick,state,q,w,k,d,wk,tau)
                if hasattr(getattr(self.ctrl, "scene", None), "encoded"):
                    self.rl_trace.rows[(self.rl_trace.count-1)%len(self.rl_trace.rows),87:] = self.ctrl.scene.encoded
            if not abs(tau).max() < 55:
                i = int(abs(tau).argmax())
                raise ValueError(f'estimated torque limit mode={self.mode} joint={JOINTS[i]} '
                                 f'estimate={tau[i]:.2f} Nm feedback={state.previous.torque[i]:.2f} Nm '
                                 f'target={q[i]:.4f} q={state.q[i]:.4f} dq={state.dq[i]:.3f} '
                                 f'kp={k:.1f} kd={d:.2f}')
            if k:
                err=abs(q-state.q).max()
                require(err<.8,f'tracking error {err:.2f}')
        self.pending=frames
    def async_request(self,timeout):
        frames,self.pending=self.pending,None
        require(frames is not None,'missing command')
        now=time.monotonic()
        require(now-self.last<.004,f'missed control deadline {(now-self.last)*1000:.1f}ms')
        started=time.monotonic()
        self.send(frames)
        self._last_send=time.monotonic()-started
    def prime_feedback(self):
        frames=[encode(0,0,0,0,i%4==3) for i in range(16)]
        deadline=time.monotonic()+1.
        while time.monotonic()<deadline:
            if self.async_error: raise ConnectionError(self.async_error)
            self.send(frames)
            now=time.monotonic()
            if all(x is not None and now-x[0]<.005 for x in self.latest):
                self.imu.reset_input_buffer()
                return
            until=time.monotonic()+.002
            while time.monotonic()<until:
                pass
        raise ConnectionError('no initial feedback')
    def run(self,actor):
        old_interval=sys.getswitchinterval()
        try:
            sys.setswitchinterval(.0005)
            try: os.sched_setaffinity(0,{2})
            except OSError: pass
            gc.collect()
            gc.disable()
            scene=Output(actor.cfg,self.source,self.output)
            self.moving=False
            self.mode='PASSIVE'
            trace=RiseTrace()
            gait=GaitTrace()
            self.rl_trace=RLTrace()
            self.active=True
            self.strict_async=False
            self.stale_limit=.010
            try:
                warm=time.monotonic()+.3
                while time.monotonic()<warm:
                    pass
                self.send([b'\xff'*7+b'\xfc']*16)
                hold=time.monotonic()+.01
                while time.monotonic()<hold:
                    pass
                self.start_async()
                self.strict_async=True
                self.stale_limit=.015
                started=time.monotonic()
                self.prime_feedback()
                print('反馈就绪 %.1f ms'%(1000*(time.monotonic()-started)),flush=True)
                self.last=self.due=time.monotonic()
                ctrl=RealController(scene,actor)
                ctrl.gait_trace=gait
                self.ctrl=ctrl
                ctrl.relaxed_getup=True
                scene.key=''
                best=0.
                announced=False
                prev=''
                while True:
                    if scene.key:
                        ctrl.request(scene.key)
                        print('按键',scene.key,flush=True)
                        if ctrl.note:
                            print(ctrl.note,flush=True)
                            ctrl.note=''
                    name=ctrl.state.name
                    require(name!='DAMPING','controller fault')
                    if name!=prev:
                        announced=False
                        print(name,ctrl.status() if name=="STAND" else "")
                        if prev and name=='PASSIVE': return
                        prev=name
                    self.moving=name=='RL'
                    self.mode=name
                    self.stick=scene.cmd
                    t=ctrl.elapsed+DT
                    ctrl.step(scene.cmd)
                    if name=="GET_UP":
                        trace.add(t,scene.last_target,scene.state)
                    if ctrl.state.name=='DAMPING':
                        raise ValueError(pose_fault(name,t,scene.state,best))
                    if name=='GET_UP' and t>=DURATION:
                        best=max(best,ctrl.stable)
                    if name=='STAND' and ctrl.ready_time >= .20 and not announced:
                        announced=True
                        print('RL READY',flush=True)
                    actor.calls.clear()
            finally:
                for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,signal.SIG_IGN)
                try: self.stop()
                finally: self.stop_async()
                self.ctrl=None
                try: gait.save(BASE/'logs'/'gait')
                except Exception as error: print('gait save failed',repr(error))
                try: self.rl_trace.save(BASE/'logs'/'rl')
                except Exception as error: print('RL trace save failed',repr(error))
                try: trace.save(BASE/'logs'/'rise')
                except Exception as error: print('trace save failed',repr(error))
        finally:
            gc.enable()
            sys.setswitchinterval(old_interval)

def deploy_contract():
    path=BASE/'deploy.json'
    if path.is_file():
        return json.loads(path.read_text())
    return dict(label='M3 V12',checkpoint='model_59331.pt',confirm='M3-V12')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    for mode in ('pad','inspect','operate'):
        modes.add_argument('--'+mode,action='store_true')
    args=parser.parse_args()
    actor=Actor(BASE/'offline')
    contract=deploy_contract()
    check_motor_map(actor.cfg)
    require(contract.get("profile") == actor.cfg.get("profile")
            or actor.cfg.get("simulation_only") is True, "drive profile mismatch")
    require(actor.cfg['checkpoint']==contract['checkpoint'],'wrong checkpoint')
    require(contract.get('task') is None or actor.task==contract['task'],'wrong task')
    require(contract.get('turn_threshold') is None or actor.turn_threshold==contract['turn_threshold'],'wrong turn threshold')
    print(contract.get('label','M3'),actor.cfg['checkpoint'])
    with ExitStack() as stack:
        if args.pad: return pad_test(stack)
        if not (args.inspect or args.operate): return check(actor)
        require(not actor.cfg.get("simulation_only") and
                actor.cfg.get("profile") != "rear_hip_candidate", "offline mapping only")
        dev=Drives(stack,actor.cfg)
        inspect(dev)
        if args.inspect: return
        require(sys.stdin.isatty(),'interactive terminal required')
        confirm=contract.get('confirm','M3-V12')
        require(input(f'仅限已验证断联失能、零位、方向并有防坠支撑的现场操作员。输入 {confirm} 使能全部电机：')==confirm,'cancelled')
        deadline=time.monotonic()+3.
        prompted=False
        while True:
            key,cmd=dev.pad.poll()
            require(not key,'stop requested')
            if not any(cmd) and not any(dev.pad.buttons.values()):
                break
            if not prompted:
                print('请松开手柄摇杆和按键...',flush=True)
                prompted=True
            require(time.monotonic()<deadline,'center controller')
            time.sleep(.02)
        def abort(*_): raise InterruptedError('signal')
        for sig in (signal.SIGTERM,signal.SIGHUP): signal.signal(sig,abort)
        dev.run(actor)

if __name__=='__main__':
    try: main()
    except (KeyboardInterrupt,Exception) as e: sys.exit('STOP '+repr(e))
