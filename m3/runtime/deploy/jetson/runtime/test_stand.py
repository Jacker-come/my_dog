import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from m3 import RealController, State, DEFAULT, np, DURATION

class StandTest(unittest.TestCase):
    def setUp(self):
        self.s=s=SimpleNamespace(q=DEFAULT.copy(),dq=np.zeros(16),gravity=np.array([0.,0.,-.9991]),
            speed=np.array([.003,0.,0.]),gyro=np.array([.032,0.,0.]),support=np.ones(4,bool),
            heights=np.array([0.,0.,0.,.067]),wheel_x=np.zeros(4),contacts=lambda:(None,False))
        s.q[9]=.197
        s.previous=SimpleNamespace(torque=np.zeros(16))
        s.previous.torque[9]=-19.7
        c=self.c=object.__new__(RealController)
        c.scene=Mock(state=s)
        c.actor=SimpleNamespace(turn_threshold=.08,profile='raw')
        c.tick=0
        c.previous_x=None
        c.lie=DEFAULT.copy()
        c.policy_step=Mock()
        c.enter(State.GET_UP)
        c.elapsed=DURATION
    def advance(self,n):
        for _ in range(n): self.c.step()
    def test_real_sample(self):
        self.advance(900)
        self.assertEqual(self.c.state,State.STAND)
        self.s.previous.torque[9]=0
        self.c.request('c')
        self.assertEqual(self.c.state,State.STAND)
        self.assertIn('max_joint=9',self.c.note)
        self.s.q[9]=.1
        self.advance(85)
        self.c.request('c')
        self.assertEqual(self.c.state,State.RL)
        self.assertFalse(self.c.level())
    def test_loss_of_support(self):
        self.s.q[9]=0.
        self.advance(200)
        self.s.support[0]=False
        self.c.request('c')
        self.assertEqual(self.c.state,State.STAND)
    def test_fold(self):
        self.advance(200)
        self.c.request('x')
        self.advance(125)
        self.assertEqual(self.c.state,State.GET_DOWN)
    def test_fault(self):
        self.s.gravity[2]=-.70
        self.advance(1)
        self.assertEqual(self.c.state,State.DAMPING)

    def test_loaded_transfer(self):
        s=self.s
        s.q[:]=DEFAULT+[.13,-.024,-.068,-.123,-.002,-.048,-.194,-.041,-.095,.208,-.019,-.075]
        s.previous.torque[:12]=[-13.1,2.5,6.7,12.2,.4,4.9,19.3,4.,9.6,-20.9,2.,7.8]
        self.advance(90)
        self.c.request('c')
        self.assertEqual(self.c.state,State.STAND)
        self.advance(85)
        self.c.request('c')
        self.assertEqual(self.c.state,State.RL)
        np.testing.assert_array_equal(self.c.target,DEFAULT)
        self.advance(205)
        s.support[1]=False
        self.c.step((.3,0,0))
        self.assertEqual(self.c.state,State.STAND)

    def test_invalid_load(self):
        self.assertTrue(self.c.loaded_pose())
        self.s.dq[9]=.4
        self.assertFalse(self.c.loaded_pose())
        self.s.dq[9]=0
        self.s.previous.torque[9]=19.7
        self.assertFalse(self.c.loaded_pose())
        self.s.previous.torque[9]=-19.7
        self.s.q[1]+=.16
        self.s.previous.torque[1]=-16.
        self.assertFalse(self.c.loaded_pose())

    def test_session_pose(self):
        c=self.c
        c.lie=np.array([.819,.781,-2.358,-.834,1.061,-2.333,-.773,.787,-2.375,.804,.634,-2.223])
        c.enter(State.GET_DOWN)
        c.elapsed=DURATION
        self.advance(100)
        self.assertEqual(c.state,State.GET_DOWN)
        self.s.q=c.lie.copy()
        self.advance(100)
        self.assertEqual(c.state,State.GET_DOWN)
        self.s.previous.torque[:]=0.
        self.advance(81)
        self.assertEqual(c.state,State.PASSIVE)
