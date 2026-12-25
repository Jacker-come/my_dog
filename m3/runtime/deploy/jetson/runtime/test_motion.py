import unittest
import numpy as np
from m3 import bounded_packet, packet_effort, encode
from deploy.motion import ramp, MAX_CMD, INPUT, LEG_NM, WHEEL_NM, LEG_RATE, slew, DT

class Motion(unittest.TestCase):
    def test_ramp(self):
        x=np.zeros(3)
        for _ in range(200):
            x=ramp(x, INPUT)
        np.testing.assert_allclose(x,MAX_CMD/2)
        for _ in range(200):
            x=ramp(x, INPUT)
        np.testing.assert_allclose(x,MAX_CMD)
        for _ in range(80):
            x=ramp(x, -INPUT)
        np.testing.assert_allclose(x,0,atol=1e-12)
        with self.assertRaises(ValueError):
            ramp(x,[0,np.nan,0])
        np.testing.assert_allclose(slew(np.zeros(12),np.ones(12),LEG_RATE),LEG_RATE*DT)

    def test_quantization(self):
        rng=np.random.default_rng(17)
        for wheel in [False,True]:
            for _ in range(1000):
                q,v,k,d,pos,vel=(0.,rng.uniform(-10,10),0.,.5,0.,rng.uniform(-29,29)) if wheel else (
                    rng.uniform(-2.4,2.4),0.,100.,rng.uniform(2.5,5),rng.uniform(-2.4,2.4),rng.uniform(-20,20))
                p,t=bounded_packet(q,v,k,d,wheel,pos,vel)
                limit=WHEEL_NM if wheel else LEG_NM
                self.assertLessEqual(abs(t),limit)
                original=encode(q,v,k,d,wheel)
                if abs(packet_effort(original,pos,vel,wheel))<=limit:
                    self.assertEqual(p,original)
                self.assertEqual(p[:3],original[:3])
                self.assertEqual(p[3]>>4,original[3]>>4)
        for signed in [-1,1]:
            _,t=bounded_packet(.48*signed,0,100,2.5,False,0,0)
            self.assertTrue(39<t*signed<=40)
            _,t=bounded_packet(0,10*signed,0,.5,True,0,-8*signed)
            self.assertTrue(6<t*signed<=6.47)
