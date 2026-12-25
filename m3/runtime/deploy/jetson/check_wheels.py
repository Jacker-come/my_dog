"""M3 bench telemetry. Fixed ID 4 only. No controller or motor SDK lifecycle."""
import argparse
import json
from pathlib import Path
import select
import sys
import time

HOME = Path.home()
sys.path.insert(0, str(HOME/'M3_hardware_monitor/vendor/damiao_monitor_app'))
from damiao_monitor.protocol import FrameParser, classify, request, decode_state

PORTS = {"FL":"2.3","FR":"2.2","RL":"1","RR":"2.4"}
READS = (7, 8, 10, 13, 14, 36, 21, 22, 23, 0)


def guard(frame):
    # Exact USB-CAN envelope and only whitelisted wheel reads.
    header = bytes.fromhex("55 aa 1e 03 01000000 0a000000 00 ff070000 00 08 00 00")
    if (len(frame)!=30 or frame[:21]!=header or frame[21:23]!=b'\x04\x00'
            or frame[25:]!=bytes(5) or frame[24] not in READS
            or frame[23]!=(0x33 if frame[24] else 0xcc)):
        raise ValueError("Not a whitelisted wheel read")


def ask(port, reg):
    op = 0x33 if reg else 0xcc
    packet = request(4,op,reg)
    guard(packet)
    if port.write(packet)!=30:
        raise IOError("Short write")
    parser = FrameParser()
    deadline = time.monotonic()+.25
    unmatched = []
    while time.monotonic()<deadline:
        if not select.select([port],[],[],.005)[0]:
            continue
        for raw,_ in parser.feed(port.read(512)):
            rec=classify(raw,4,op,reg,68)
            if rec:
                return rec
            unmatched.append(raw.hex())
    return {"timeout":True,"other":unmatched,"discarded":parser.discarded}


def selftest(log):
    for reg in READS:
        guard(request(4,0x33 if reg else 0xcc,reg))
    good=request(4,0xcc,0)
    for i in range(30):
        bad=bytearray(good)
        bad[i]^=1
        try:
            guard(bad)
        except ValueError:
            continue
        raise AssertionError(i)
    seen=set()
    for line in log.read_text().splitlines():
        joint,reg,data=line.split()
        if len(data)!=32:
            continue
        rec=classify(bytes.fromhex(data),4,0x33,int(reg),68)
        if not rec or rec['kind']!='register':
            raise AssertionError(line)
        seen.add((joint,int(reg)))
    assert len(seen)==24
    # Synthetic stationary wheel response, strictly local decoder test.
    r=classify(bytes.fromhex('aa110844000000048000800800151155'),4,0xcc,0,68)
    assert r and r['velocity_raw']==2048
    print("Passed 30 rejected mutations, 24 register frames, synthetic wheel state")


def check():
    from damiao_monitor.monitor import open_adapter
    rows=json.loads((HOME/'M3_V12_Deploy/offline/mapping.json').read_text())['motors']
    for leg,usb in PORTS.items():
        path='/dev/serial/by-path/platform-3610000.usb-usb-0:'+usb+':1.0'
        r,=[r for r in rows if r['name']==leg+'_foot_joint']
        if (r['serial_port'],r['can_id'],r['mst_id'],r['motor_type'])!=(path,4,68,'DM3519'):
            raise ValueError('Unexpected mapping')
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                name=(proc/'comm').read_text().strip()
            except OSError:
                continue
            if name.startswith('rl_real'):
                raise RuntimeError('Controller active')
        with open_adapter(path) as port:
            data={}
            for reg in READS:
                rec=ask(port,reg)
                if reg:
                    data[reg]=rec.get('value')
                    if reg in (7,8) and data[reg]!={7:68,8:4}[reg]:
                        break
                elif rec.get('kind')=='state':
                    data[0]=decode_state(rec,dict(zip(('PMAX','VMAX','TMAX'),[data[i] for i in (21,22,23)])))
                else:
                    data[0]=rec
        print(json.dumps(dict(leg=leg,registers=data)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--selftest',type=Path)
    mode.add_argument('--read-status',action='store_true')
    args=parser.parse_args()
    if args.selftest:
        selftest(args.selftest)
    else:
        check()
