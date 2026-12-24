import unittest
from types import SimpleNamespace
from m3 import gate_pad,pose_fault,np,DEFAULT

class TestTransfer(unittest.TestCase):
    def test_sticks(self):
        moving=(.1,0.,0.)
        zero=(0.,0.,0.)
        for mode in ('PASSIVE','GET_UP','STAND','GET_DOWN'):
            for key in ('','z','c'):
                self.assertEqual(gate_pad(key,moving,mode),('',zero))
            self.assertEqual(gate_pad('x',moving,mode),('x',zero))
            self.assertEqual(gate_pad('c',zero,mode),('c',zero))
        self.assertEqual(gate_pad('',moving,'RL'),('',moving))
        with self.assertRaises(InterruptedError): gate_pad('v',moving,'GET_UP')
        with self.assertRaises(ValueError): gate_pad('',(np.nan,0,0),'STAND')
    def test_diagnosis(self):
        s=SimpleNamespace(q=DEFAULT,gravity=np.array([0.,0.,-1.]),heights=np.zeros(4),
                          support=np.array([True,False,True,False]),speed=np.zeros(3),gyro=np.zeros(3))
        msg=pose_fault('GET_UP',4.0025,s,.075)
        self.assertIn('timeout',msg)
        self.assertIn('best_stable_ms=75.0',msg)
        self.assertIn('[1, 0, 1, 0]',msg)
        s.gravity[2]=-.7
        self.assertIn('tilt',pose_fault('GET_UP',1.,s,0.))
