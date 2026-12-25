import tempfile, unittest
from types import SimpleNamespace
from pathlib import Path
from m3 import RiseTrace, DEFAULT, np, DT

class TestRise(unittest.TestCase):
    def test_trace(self):
        trace=RiseTrace()
        state=SimpleNamespace(q=DEFAULT.copy(),dq=np.zeros(16),previous=SimpleNamespace(torque=np.zeros(16)),
              heights=np.array([0,0,0,.0666]),support=np.ones(4,bool),gravity=[0,0,-.9993],
              speed=np.array([.003,0,0]),gyro=np.array([.033,0,0]))
        state.q[9]=-.211
        state.previous.torque[9]=12.3
        for i in range(1601): trace.add((i+1)*DT,DEFAULT,state)
        state.q[9]=0
        with tempfile.TemporaryDirectory() as d:
            trace.save(Path(d))
            data=np.genfromtxt(next(Path(d).glob('*.csv')),delimiter=',',names=True)
            self.assertEqual(len(data),1601)
            self.assertEqual(data['RR_hip_joint_actual_rad'][-1],-.211)
            self.assertEqual(data['RR_hip_joint_feedback_Nm'][-1],12.3)
            self.assertEqual(data['RR_hip_joint_target_rad'][-1],0.)
