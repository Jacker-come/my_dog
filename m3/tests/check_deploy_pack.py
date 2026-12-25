"""Smoke test: build the Jetson shadow bundle and check its module layout."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PACKAGER = ROOT / 'm3/scripts/deploy_pack/package_shadow.py'
REQUIRED = {
    '__init__.py', 'model_config.py', 'motion.py', 'sensor_filter.py', 'gait_trace.py',
    'controller.py', 'history.py', 'kinematics.py', 'robot_state.py',
    'contact_estimator.py', 'posture_estimator.py', 'velocity_estimator.py',
}


def main():
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder)
        result = subprocess.run([sys.executable, str(PACKAGER), str(dest)],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        deploy = dest / 'deploy'
        files = {path.name for path in deploy.iterdir() if path.is_file()}
        missing = REQUIRED - files
        assert not missing, f'missing packaged modules: {sorted(missing)}'
        assert (dest / 'shadow.py').is_file() and (dest / 'test_shadow.py').is_file()
        frozen = json.loads((deploy / 'frozen.json').read_text())
        for key in ('WHEEL_RADIUS', 'LEG_ACTION_SCALE', 'WHEEL_TARGET_LIMIT',
                    'STAND_CALF_OFFSET', 'STEP_PERIOD', 'TURN_THRESHOLD', 'JOINTS', 'WHEEL_GEOMS'):
            assert key in frozen, key
        for path in dest.rglob('*.py'):
            compile(path.read_text(), str(path), 'exec')
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            print('SKIP bundle import (onnxruntime unavailable)')
        else:
            env = dict(__import__('os').environ, PYTHONPATH=str(dest))
            check = subprocess.run([sys.executable, '-B', '-c', 'import shadow'],
                                   cwd=dest, env=env, capture_output=True, text=True)
            assert check.returncode == 0, check.stderr
    print('PASS Jetson bundle layout, frozen constants and packaging')


if __name__ == '__main__':
    main()
