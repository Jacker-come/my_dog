"""M3 file-only replay. This module has no hardware transport."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MUJOCO_GL","disable")
sys.path.insert(0,str(ROOT/"lib"))
import numpy as np
import onnxruntime as ort
from deploy.controller import Controller
from deploy.model_config import DT, SUBSTEPS, ACTION_NAMES, JOINTS, DEFAULT, STEP_PERIOD, TURN_THRESHOLD
from deploy.robot_state import RobotState, SensorFrame


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mapping(cfg):
    rows=cfg['motors']
    require(len(rows)==16 and [r['slot'] for r in rows]==list(range(16)), "missing drive")
    require(len({(r['serial_port'],r['can_id']) for r in rows})==16,"duplicate bus address")
    for field, names in (('observation',JOINTS),('action',ACTION_NAMES)):
        require(sorted(r[field] for r in rows)==list(range(16)), "invalid permutation")
        require(all(names[r[field]]==r['name'] for r in rows), "joint order")
    signs=np.array([r['sign'] for r in rows])
    require(np.all(abs(signs)==1), "invalid sign")
    require(cfg['dt']==DT*SUBSTEPS and np.array_equal(cfg['default'],DEFAULT)
            and cfg['period']==STEP_PERIOD and cfg['turn_threshold'] in (TURN_THRESHOLD, .08), "policy contract")
    return np.argsort([r['observation'] for r in rows]),signs


class Actor:
    def __init__(self,folder):
        files=('mapping.json','policy.onnx')
        hashes={name:sha for sha,name in (line.split() for line in (folder/'SHA256SUMS').read_text().splitlines())}
        for name in files:
            require(hashlib.sha256((folder/name).read_bytes()).hexdigest()==hashes[name],name+' checksum')
        self.cfg=json.loads((folder/'mapping.json').read_text())
        mapping(self.cfg)
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(folder/'policy.onnx'),opt,providers=['CPUExecutionProvider'])
        meta=self.net.get_modelmeta().custom_metadata_map
        self.profile = meta.get('velocity_profile', 'raw')
        require(self.profile == self.cfg.get('velocity_profile','raw'), 'velocity filter mismatch')
        self.task = meta.get("task", "M3-Blind")
        self.lateral_handover = float(meta.get("lateral_handover",1.))
        if not .55 <= self.lateral_handover <= 1.:
            raise ValueError("invalid lateral handover duration")
        self.turn_threshold = float(meta.get('turn_threshold', TURN_THRESHOLD))
        require(self.turn_threshold == self.cfg['turn_threshold'], 'model and mapping turn thresholds differ')
        require(meta['action_order']==','.join(ACTION_NAMES) and meta['joint_observation_order']==','.join(JOINTS)
                and float(meta['control_dt'])==DT*SUBSTEPS and meta['normalization']=='embedded'
                and self.net.get_inputs()[0].shape==[1,315] and self.net.get_outputs()[0].shape==[1,16],
                "wrong network contract")
        self.calls=[]

    def infer_numpy(self,x):
        require(x.shape==(1,315) and np.isfinite(x).all(),"bad observation")
        y=self.net.run(['actions'],{'observations':x})[0]
        require(y.shape==(1,16) and np.isfinite(y).all() and np.max(abs(y))<=1.,"bad inference")
        self.calls.append((x,y))
        return y


def validate(raw):
    require(raw.ndim==2 and raw.shape[1]==59 and len(raw)>141,"incomplete 16-drive stream")
    require(np.isfinite(raw).all(),"nonfinite sensor")
    require(np.max(abs(np.diff(raw[:,0])-DT)) < .0005,"stale or discontinuous sample")
    require(np.max(abs(np.linalg.norm(raw[:,49:53],axis=1)-1)) < .01,"invalid quaternion")


class Replay:
    """One-way sensor stream. Targets terminate here and cannot reach any bus."""
    def __init__(self,raw,cfg):
        validate(raw)
        order,signs=mapping(cfg)
        self.state=RobotState()
        self.drives=raw[:,1:49].reshape(-1,3,16)[:,:,order]*signs[order]
        self.imu=raw[:,49:]
        self.i=0

    def frame(self):
        v=self.imu[self.i]
        return SensorFrame(*self.drives[self.i],v[:4],v[4:7],v[7:])

    def reset(self,spawn,folded,height):
        self.i=0
        self.state.reset(self.frame(),folded,DT)

    def set_passive(self,passive):
        pass

    def step(self,q,wheel,kp,kd,wk):
        require(np.isfinite(q).all() and np.isfinite(wheel).all(),"invalid buffered target")
        self.i+=1
        self.state.update(self.frame(),DT)


def run(actor, raw, commands):
    require(commands.shape==(len(raw)-141,4) and np.isfinite(commands).all(),"invalid commands")
    require(np.isin(commands[:,0],[0,*map(ord,'zcxv')]).all(),"unknown event")
    actor.calls.clear()
    scene=Replay(raw,actor.cfg)
    controller=Controller(scene,actor)
    times=[]
    results=[]
    ticks=[]
    for row in commands:
        key=int(row[0])
        if key:
            controller.request(chr(key))
        before=len(actor.calls)
        begin=perf_counter_ns()
        controller.step(row[1:4])
        times.append((perf_counter_ns()-begin)/1e6)
        if len(actor.calls)>before:
            ticks.append(scene.i-1)
        s=scene.state
        results.append(np.r_[controller.state.value,controller.target,controller.wheel,s.contacts()[0],s.speed])
    require(np.isfinite(results).all(),"nonfinite results")
    return np.array(results), np.array(ticks), np.array(times), controller.state.name


def replay_file(actor,path,out):
    # Reject missing channels instead of padding the previous 12-drive bench dump.
    if path.suffix=='.jsonl':
        with path.open() as fp:
            joint_names=[r['name'] for r in map(json.loads,fp) if 'name' in r]
        missing=sorted(set(JOINTS)-set(joint_names))
        require(not missing,'missing drives: '+','.join(missing))
        raise ValueError("unsynchronized bench log, require synchronized NPZ")
    with np.load(path,allow_pickle=False) as f:
        raw,commands=f['raw'],f['commands']
    result,ticks,times,final=run(actor,raw,commands)
    require(len(ticks)>0,"no inference in capture")
    obs,actions=map(np.vstack,zip(*actor.calls))
    with out.open('xb') as fp:
        np.savez_compressed(fp,diagnostics=result,ticks=ticks,obs=obs,actions=actions,compute_ms=times)
    print(json.dumps(dict(frames=len(result),calls=len(ticks),final=final)))


def evaluate(actor,path):
    with np.load(path,allow_pickle=False) as f:
        raw,trace,expected=(f[k] for k in ('raw','trace','predictions'))
    require(trace.shape==(len(raw)-141,28) and np.isfinite(trace).all(),"invalid reference")
    require(expected.ndim==2 and expected.shape[1]==332 and len(expected)>0
            and np.isfinite(expected).all(),"invalid predictions")
    y,ticks,times,final=run(actor,raw,trace[:,:4])
    require(np.array_equal(ticks,expected[:,0]),"policy scheduling mismatch")
    e=abs(y-trace[:,4:])
    require(np.isfinite(e).all(),"nonfinite results")
    obs,actions=map(np.vstack,zip(*actor.calls))
    times=np.array(times)
    report=dict(case=path.stem, n=len(trace), calls=len(ticks), final=final,
        obs=float(abs(obs-expected[:,1:316]).max()), action=float(abs(actions-expected[:,316:]).max()),
        state_mismatches=int(np.count_nonzero(e[:,0])), goal=float(e[:,1:17].max()),
        contact_mismatches=int(np.count_nonzero(e[:,17:21])), speed=float(e[:,21:].max()),
        ms_p50_p95_p99_max=np.percentile(times,[50,95,99,100]).round(5).tolist(),
        above_2_5ms=int((times>2.5).sum()))
    print(json.dumps(report),flush=True)
    require(report['state_mismatches']==report['contact_mismatches']==0 and
            max(report[k] for k in ('obs','action','goal','speed'))<1e-4,"reference mismatch")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['flat','stairs','ramp','turn','all'],default='all')
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if bool(args.input)!=bool(args.output):
        parser.error('--input and --output must be paired')
    actor=Actor(ROOT.parent/'offline')
    if args.input:
        replay_file(actor,args.input,args.output)
        sys.exit(0)
    for case in (['flat' ,'stairs','ramp','turn'] if args.case=='all' else [args.case]):
        evaluate(actor,ROOT/(case+'.npz'))
