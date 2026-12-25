"""Deployment constants. The portable bundle freezes the training definitions."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
if (ROOT/"frozen.json").is_file():
    cfg = json.loads((ROOT/"frozen.json").read_text())
    (WHEEL_RADIUS, LEG_ACTION_SCALE, WHEEL_TARGET_LIMIT, STAND_CALF_OFFSET,
     STEP_PERIOD, TURN_THRESHOLD, JOINTS, WHEEL_GEOMS) = [
        cfg[k] for k in ("WHEEL_RADIUS", "LEG_ACTION_SCALE", "WHEEL_TARGET_LIMIT",
                          "STAND_CALF_OFFSET", "STEP_PERIOD", "TURN_THRESHOLD", "JOINTS", "WHEEL_GEOMS")]
else:
    from m3.spec.constants import (WHEEL_RADIUS, LEG_ACTION_SCALE, WHEEL_TARGET_LIMIT,
                              STAND_CALF_OFFSET, LEG_JOINTS, WHEEL_JOINTS, WHEEL_GEOMS,
                              STEP_PERIOD, TURN_THRESHOLD)
    JOINTS = LEG_JOINTS + WHEEL_JOINTS

DT = 0.0025
SUBSTEPS = 8
DEFAULT = np.tile([0., .8, -1.5], 4)
ACTION_NAMES = tuple(f"{leg}_{joint}_joint" for joint_group in
                     (("hip", "thigh", "calf"), ("foot",))
                     for leg in ("FL","FR","RR","RL") for joint in joint_group)
TO_MOTOR = [ACTION_NAMES.index(name) for name in JOINTS]
TO_POLICY = [JOINTS.index(name) for name in ACTION_NAMES]
