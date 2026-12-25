"""Pure file replay. No hardware, ROS, driver imports or command outputs."""
from collections import deque
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort


def main():
    root = Path(__file__).resolve().parent
    cfg = json.loads((root/"mapping.json").read_text())
    rows = cfg["motors"]
    frames = np.load(root/"simulation.npy",allow_pickle=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    net = ort.InferenceSession(str(root/"policy.onnx"),options,providers=["CPUExecutionProvider"])
    meta = net.get_modelmeta().custom_metadata_map
    assert meta.get("velocity_profile","raw")==cfg.get("velocity_profile","raw")
    assert float(meta.get("turn_threshold", .20)) == cfg["turn_threshold"]
    for key, field in [("action_order","action"),("joint_observation_order","observation")]:
        assert meta[key].split(",")==[r["name"] for r in sorted(rows,key=lambda r:r[field])]
    assert float(meta["control_dt"])==cfg["dt"] and net.get_inputs()[0].shape==[1,315]
    assert np.isfinite(frames).all() and len(frames)>0
    order = np.argsort([r["observation"] for r in rows])
    signs = np.array([r["sign"] for r in rows])
    history = deque(maxlen=5)
    times = []
    max_obs = max_act = 0.
    tick = -1
    for row in frames:
        pos, vel, gyro, gravity, cmd, last, contact, air, step, ref, expected = np.split(
            row,[16,32,35,38,41,57,61,65,66,381])
        if step[0]==0:
            history.clear()
            tick = -1
        tick += 1
        assert step[0]==tick
        q = (pos*signs)[order]
        dq = (vel*signs)[order]
        angle = tick*cfg["dt"]*2*np.pi/cfg["period"]
        phase = np.array([np.sin(angle),np.cos(angle)])
        if abs(cmd[1])<=.05 and abs(cmd[2])<=cfg["turn_threshold"]:
            phase.fill(0.)
        sample = (gyro*.25,gravity,cmd,q[:12]-cfg["default"],dq[:12]*.1,dq[12:]*.05,
                  last,contact,np.clip(air/.25,0.,2.),phase)
        history.append(sample)
        while len(history)<5:
            history.append(sample)
        obs = np.concatenate([np.concatenate(group) for group in zip(*history)]).astype(np.float32)
        begin = perf_counter_ns()
        y = net.run(["actions"],{"observations":obs[None,:]})[0][0]
        times.append((perf_counter_ns()-begin)/1e6)
        np.testing.assert_allclose(obs,ref,atol=2e-6,rtol=0)
        np.testing.assert_allclose(y,expected,atol=2e-5,rtol=0)
        max_obs=max(max_obs,float(np.max(abs(obs-ref))))
        max_act=max(max_act,float(np.max(abs(y-expected))))
    print(json.dumps(dict(checkpoint=cfg["checkpoint"],frames=len(times),source="simulation",
        provider=net.get_providers(),ort=ort.__version__,max_obs_error=max_obs,max_action_error=max_act,
        inference_ms=dict(zip(["median","p95","p99","max"],np.percentile(times,[50,95,99,100]))),
        over_20ms=sum(t>20 for t in times)),indent=2))


if __name__=="__main__":
    main()
