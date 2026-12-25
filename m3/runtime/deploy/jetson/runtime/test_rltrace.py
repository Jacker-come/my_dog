from pathlib import Path
import unittest,tempfile
from types import SimpleNamespace
from m3 import Drives,RLTrace,np,DEFAULT

class TestRLTrace(unittest.TestCase):
    def test_rejected_command_never_queued(self):
        d=object.__new__(Drives)
        d.mode='RL'
        d.ctrl=SimpleNamespace(elapsed=.6,await_motion=False,command=[0,.3,0])
        d.rl_trace=RLTrace()
        d.stick=(0,.3,0)
        s=SimpleNamespace(q=DEFAULT.copy(),dq=np.zeros(16),gyro=np.zeros(3),
            gravity=np.array([0,0,-1.]),previous=SimpleNamespace(torque=np.zeros(16)))
        for i in range(1603):
            d.ctrl.elapsed=i*.0025
            d.output([],s,DEFAULT,np.zeros(4),100,2.5,.5)
        d.pending=None
        target=DEFAULT.copy()
        target[6]=.55
        with self.assertRaisesRegex(ValueError,'RL_hip_joint.*55.00'):
            d.output([1],s,target,np.zeros(4),100,2.5,.5)
        self.assertIsNone(d.pending)
        with tempfile.TemporaryDirectory() as folder:
            d.rl_trace.save(Path(folder))
            data=np.genfromtxt(next(Path(folder).glob('*.csv')),delimiter=',',names=True)
            self.assertEqual(len(data),1600)
            self.assertAlmostEqual(data['elapsed_s'][0],.01)
            self.assertAlmostEqual(data['RL_hip_joint_estimated_Nm'][-1],55)
            self.assertEqual(data['cmd_y'][-1],.3)
