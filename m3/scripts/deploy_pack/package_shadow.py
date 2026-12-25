"""Freeze the M3 dynamics and shared state machine for file-only replay."""
import json
from pathlib import Path
import shutil
import sys

import mujoco as mj

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from m3.runtime.deploy import model_config as cfg
from m3.spec.robot import robot_spec


def package(dst):
    base=dst/'deploy'
    base.mkdir(parents=True,exist_ok=True)
    for mod in ('__init__','model_config','motion','sensor_filter','gait_trace','controller','history','kinematics','robot_state',
                'contact_estimator','posture_estimator','velocity_estimator'):
        shutil.copyfile(ROOT/'m3/runtime/deploy'/(mod+'.py'),base/(mod+'.py'))
    frozen = {key:getattr(cfg,key) for key in ('WHEEL_RADIUS','LEG_ACTION_SCALE','WHEEL_TARGET_LIMIT',
              'STAND_CALF_OFFSET','STEP_PERIOD','TURN_THRESHOLD','JOINTS','WHEEL_GEOMS')}
    (base/'frozen.json').write_text(json.dumps(frozen,indent=2))
    mj.mj_saveModel(robot_spec().compile(),str(base/'m3.mjb'),None)
    for name in ('shadow.py','test_shadow.py'):
        shutil.copyfile(ROOT/'m3/runtime/deploy/jetson'/name,dst/name)


if __name__=='__main__':
    package(Path(sys.argv[1]))
