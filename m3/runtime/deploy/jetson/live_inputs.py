"""M3 input-only sources. Only register and status queries reach the USB adapters."""
import fcntl
import os
from pathlib import Path
import select
import struct
import sys
import threading
import time

import numpy as np
import serial

VENDOR = Path.home() / 'M3_hardware_monitor/vendor'
sys.path[:0] = [str(VENDOR / p) for p in ('damiao_monitor_app', 'dm_imu_monitor')]
from damiao_monitor.monitor import open_adapter
from damiao_monitor.protocol import FrameParser, classify, decode_state, request
from server import FrameParser as ImuParser

PORTS = {'FL':'2.3', 'FR':'2.2', 'RL':'1', 'RR':'2.4'}
IMU = '/dev/serial/by-id/usb-DM-Tech_DM-IMU-L1_DMIMU20250212-if00'
SCALES = {21:'PMAX', 22:'VMAX', 23:'TMAX'}


def write_all(port, data):
    fd, view = port.fileno(), memoryview(data)
    while view:
        try:
            written = os.write(fd, view)
        except BlockingIOError:
            if not select.select([], [port], [], .005)[1]:
                raise IOError('short write')
            continue
        if written <= 0:
            raise IOError('short write')
        view = view[written:]


def read_port(port, size):
    try:
        data = os.read(port.fileno(), size)
    except BlockingIOError:
        return b''
    if not data:
        raise ConnectionError('serial disconnected')
    return data


def state_record(raw, expected_master):
    if (len(raw) != 16 or raw[0] != 0xaa or raw[1] != 0x11
            or raw[2] != 8 or raw[15] != 0x55
            or int.from_bytes(raw[3:7], 'little') != expected_master):
        return None
    data = raw[7:15]
    return {
        'kind': 'state', 'target': data[0] & 15, 'state_code': data[0] >> 4,
        'position_raw': int.from_bytes(data[1:3], 'big'),
        'velocity_raw': (data[3] << 4) | (data[4] >> 4),
        'torque_raw': ((data[4] & 15) << 8) | data[5],
        'mos_c': data[6], 'rotor_c': data[7],
    }


def packet(target, reg):
    if target not in (1, 2, 3, 4) or reg not in (0, 7, 8, 21, 22, 23):
        raise ValueError('query outside read whitelist')
    op = 0x33 if reg else 0xcc
    data = request(target, op, reg)
    header = bytes.fromhex('55 aa 1e 03 01000000 0a000000 00 ff070000 00 08 00 00')
    if data != header + bytes([target, 0, op, reg]) + bytes(5):
        raise ValueError('noncanonical USB-CAN query')
    return data


class Pad:
    def __init__(self):
        self.buttons = {}
        self.axes = {}

    def consume(self, buf):
        event = ''
        for _,value,kind,i in struct.iter_unpack('IhBB',buf):
            if kind & 1:
                self.buttons[i]=bool(value)
            elif kind & 2:
                self.axes[i]=value
            if kind & 128:
                continue
            if self.buttons.get(6) and self.buttons.get(3):
                return 'v', (0.,0.,0.)
            if kind==1 and value:
                if i==1:
                    event='x'
                elif i==0 and not event:
                    event='z'
            if kind==2 and i==7 and value < -16000 and self.buttons.get(7) and not event:
                event='c'
        def axis(i):
            a=self.axes.get(i,0)/32767
            return 0. if abs(a)<.12 else max(-1.,min(1.,a))
        return event,(-.3*axis(1),-.3*axis(0),-.6*axis(2))

    def open(self,stack):
        if Path('/sys/class/input/js0/device/name').read_text().strip()!='Xbox Wireless Controller':
            raise RuntimeError('unexpected pad')
        self.fd=os.open('/dev/input/js0',os.O_RDONLY|os.O_NONBLOCK)
        stack.callback(os.close,self.fd)
        if list(fcntl.ioctl(self.fd,0x80406a32,bytes(64))[:8])!=[0,1,2,5,9,10,16,17]:
            raise RuntimeError('axis map changed')
        if struct.unpack('512H',fcntl.ioctl(self.fd,0x84006a34,bytes(1024)))[:8]!=tuple(range(304,312)):
            raise RuntimeError('button map changed')
        key,cmd=self.poll()
        if key or any(cmd) or any(self.buttons.values()) or self.axes.get(7)!=0:
            raise RuntimeError('center pad first')

    def poll(self):
        try:
            data=os.read(self.fd,4096)
        except BlockingIOError:
            data=None
        if data==b'':
            raise ConnectionError('Xbox disconnected')
        return self.consume(data or b'')


class Inputs:
    def __init__(self,stack,cfg):
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                name=(proc/'comm').read_text().strip()
            except OSError:
                continue
            if name.startswith('rl_real'):
                raise RuntimeError('existing controller active')
        self.pad=Pad()
        self.pad.open(stack)
        self.rows=cfg['motors']
        self.buses={}
        self.addr={}
        self.addr_master={}
        self.scales=[{} for _ in self.rows]
        self.parsers={}
        for i,r in enumerate(self.rows):
            leg,joint,_=r['name'].split('_')
            path='/dev/serial/by-path/platform-3610000.usb-usb-0:'+PORTS[leg]+':1.0'
            ident={'hip':1,'thigh':3,'calf':2,'foot':4}[joint]
            if (r['serial_port'],r['can_id'],r['mst_id'])!=(path,ident,ident*17):
                raise RuntimeError('wrong drive mapping')
            if path not in self.buses:
                self.buses[path]=stack.enter_context(open_adapter(path))
                self.parsers[self.buses[path]]=FrameParser()
            self.addr[self.buses[path],ident]=i
            self.addr_master[self.buses[path],r['mst_id']]=i
        for reg in [7,8,*SCALES]:
            data=self.exchange(reg,.15)
            for i,r in enumerate(self.rows):
                if i not in data:
                    raise RuntimeError(f"no register {reg} for {r['name']}")
                value=data[i][1]['value']
                if reg in SCALES:
                    self.scales[i][SCALES[reg]]=value
                elif value!=r['mst_id' if reg==7 else 'can_id']:
                    raise RuntimeError('motor identity mismatch')
        self.imu=serial.Serial(None,921600,timeout=0,exclusive=True)
        self.imu.dtr=False
        self.imu.rts=False
        self.imu.port=IMU
        self.imu.open()
        stack.enter_context(self.imu)
        self.parser=ImuParser()
        self.async_mode=False
        self.strict_async=False
        self.stale_limit=.005
        self.async_error=None
        self.async_stop=None
        self.async_threads=[]
        self.latest=None
        self.async_imu=None

    def exchange(self,reg,timeout):
        found={}
        required=[i for i,r in enumerate(self.rows) if reg or not r['name'].endswith('_foot_joint')]
        for ident in sorted({self.rows[i]['can_id'] for i in required}):
            msg=packet(ident,reg)
            for port in self.buses.values():
                write_all(port,msg)
        deadline=time.monotonic()+timeout
        while any(i not in found for i in required):
            remaining=deadline-time.monotonic()
            if remaining<=0:
                break
            for port in select.select(list(self.parsers),[],[],remaining)[0]:
                for raw,_ in self.parsers[port].feed(read_port(port,1024)):
                    ident=raw[7]&15
                    i=self.addr.get((port,ident))
                    if i is None:
                        continue
                    rec=(classify(raw,ident,0x33,reg,self.rows[i]['mst_id']) if reg
                         else state_record(raw,self.rows[i]['mst_id']))
                    if rec and (reg or rec['target']==ident):
                        found[i]=(time.monotonic(),rec)
        return found

    def start_async(self):
        if self.async_mode:
            return
        for port in self.buses.values():
            port.reset_input_buffer()
        self.imu.reset_input_buffer()
        self.latest=[None]*len(self.rows)
        self.async_error=None
        self.async_stop=threading.Event()
        self.async_can_parsers={port:FrameParser() for port in self.buses.values()}
        self.async_mode=True
        self.stale_limit=.010
        self.async_threads=[threading.Thread(target=self._can_reader,daemon=True)]
        for thread in self.async_threads:
            thread.start()

    def stop_async(self):
        if not self.async_mode:
            return
        self.async_stop.set()
        for thread in self.async_threads:
            thread.join(timeout=.5)
        self.async_mode=False

    def _can_reader(self):
        ports=list(self.buses.values())
        while not self.async_stop.is_set():
            try:
                ready=select.select(ports,[],[],.005)[0]
            except Exception as error:
                self.async_error=f'CAN select {error!r}'
                return
            for port in ready:
                try:
                    chunk=read_port(port,4096)
                except Exception as error:
                    self.async_error=f'CAN read {error!r}'
                    return
                for raw,_ in self.async_can_parsers[port].feed(chunk):
                    if len(raw)!=16:
                        continue
                    master=int.from_bytes(raw[3:7],'little')
                    i=self.addr_master.get((port,master))
                    if i is None:
                        if self.strict_async:
                            self.async_error=f'unexpected feedback {master}'
                            return
                        continue
                    rec=state_record(raw,self.rows[i]['mst_id'])
                    if not rec or rec['target']!=self.rows[i]['can_id']:
                        if self.strict_async:
                            self.async_error='invalid feedback frame'
                            return
                        continue
                    self.latest[i]=(time.monotonic(),rec)

    def async_request(self,timeout):
        required=[i for i,r in enumerate(self.rows) if not r['name'].endswith('_foot_joint')]
        for ident in sorted({self.rows[i]['can_id'] for i in required}):
            msg=packet(ident,0)
            for port in self.buses.values():
                write_all(port,msg)

    def wait_async_legs(self,timeout=.5):
        required=[i for i,r in enumerate(self.rows) if not r['name'].endswith('_foot_joint')]
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if self.async_error:
                raise ConnectionError(self.async_error)
            self.async_request(.0025)
            now=time.monotonic()
            if all(self.latest[i] is not None and now-self.latest[i][0]<.005 for i in required):
                return
            time.sleep(.002)
        raise ConnectionError('no initial status feedback')

    def _read_imu(self,start,timeout):
        # Only collect frames from this read. Reserve time for estimation.
        samples={}
        total=0
        deadline=min(start+timeout*.6, getattr(self,'due',start)+timeout*.6,
                     time.monotonic()+.0005)
        while True:
            pending=self.imu.in_waiting
            if not self.async_mode and pending>400 and timeout<=.005:
                raise ConnectionError('stale IMU backlog')
            buf=self.imu.read(max(1,pending))
            total+=len(buf)
            stamp=time.monotonic()
            for rid,v,*_ in self.parser.feed(buf):
                if rid in (1,2,4):
                    samples[rid]=(stamp,v)
            if self.parser.crc_errors:
                raise ConnectionError(f'IMU CRC errors={self.parser.crc_errors} bytes={total}')
            if len(samples)==3:
                return samples
            remaining=deadline-time.monotonic()
            if remaining<=0 or not select.select([self.imu],[],[],remaining)[0]:
                break
        missing=[name for i,name in ((1,'accel'),(2,'gyro'),(4,'quat')) if i not in samples]
        raise ConnectionError(f'IMU missing={missing} bytes={total} buffered={len(self.parser.buffer)} '
                              f'parse_errors={self.parser.parse_errors} elapsed_ms={(time.monotonic()-start)*1000:.2f}')

    def read(self,timeout):
        sample_time=time.monotonic()
        event,cmd=self.pad.poll()
        if event=='v':
            raise InterruptedError('Xbox stop')
        if self.async_mode:
            self.async_request(timeout)
            if self.async_error:
                raise ConnectionError(self.async_error)
            data={i:item for i,item in enumerate(self.latest) if item is not None}
        else:
            data=self.exchange(0,timeout)
        samples=self._read_imu(sample_time,timeout)
        # Wheel drives only report state after enable; read-only monitoring zero-fills them.
        missing=[r['name'] for i,r in enumerate(self.rows) if i not in data and not r['name'].endswith('_foot_joint')]
        if missing:
            raise ConnectionError(f"{len(data)}/16 drives, no status: {', '.join(missing)}")
        if self.async_mode and self.strict_async and len(data)<len(self.rows):
            raise ConnectionError(f"{len(data)}/16 drives, no status")
        stamps=[]
        motors=[]
        for i,r in enumerate(self.rows):
            if i not in data:
                motors.append([0.,0.,0.])
                continue
            stamp,rec=data[i]
            if self.async_mode and self.strict_async:
                if rec['state_code']!=1 or max(rec['mos_c'],rec['rotor_c'])>=75:
                    raise RuntimeError(f"{r['name']} drive fault {rec['state_code']}")
            elif rec['state_code'] not in (0,1):
                raise RuntimeError(f"{r['name']} fault {rec['state_code']}")
            decoded=decode_state(rec,self.scales[i])
            motors.append([decoded[k] for k in ('position_rad','velocity_rad_s','torque_estimate_Nm')])
            stamps.append(stamp)
        now=time.monotonic()
        imu=[samples[i] for i in (4,2,1)]
        if now-min([t for t,_ in imu]+stamps)>self.stale_limit:
            raise ConnectionError('stale sample')
        return np.concatenate([[sample_time],np.array(motors).T.ravel()]+[v for _,v in imu]), event, cmd
