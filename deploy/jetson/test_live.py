import struct
import time
import unittest
from unittest.mock import Mock, patch
from live_shadow import Feedback, Actor, ROOT, np
from live_inputs import Inputs, Pad, packet, state_record


class Checks(unittest.TestCase):
    def test_inputs(self):
        def event(i,v=1,k=1):
            return struct.pack('IhBB',0,v,k,i)
        pad=Pad()
        self.assertEqual(pad.consume(event(0,k=129))[0],'')
        self.assertEqual(pad.consume(event(0))[0],'z')
        self.assertEqual(pad.consume(event(7)+event(7,-32767,2))[0],'c')
        self.assertEqual(pad.consume(event(1))[0],'x')
        self.assertEqual(pad.consume(event(1,-32767,2)+event(0,32767,2)+event(2,-32767,2))[1],(.3,-.3,.6))
        self.assertEqual(pad.consume(event(6)+event(3)),('v',(0.,0.,0.)))

    def test_state_record(self):
        raw=bytes.fromhex('aa110811000000110033090000303055')
        rec=state_record(raw,17)
        self.assertEqual((rec['target'],rec['state_code']), (1,1))
        self.assertEqual(rec['position_raw'],0x0033)
        self.assertIsNone(state_record(raw,18))

    def test_reads(self):
        for i in range(1,5):
            for reg in [0,7,8,21,22,23]:
                self.assertEqual(len(packet(i,reg)),30)
        for i,r in [(0,0),(5,0),(4,0xfc),(1,0xfe),(3,10)]:
            with self.assertRaises(ValueError):
                packet(i,r)

    def test_stale(self):
        with np.load(ROOT/'flat.npz') as f:
            row=f['raw'][0].copy()
        actor=Actor(ROOT.parent/'offline')
        fb=Feedback(actor.cfg,lambda:(row,'',[0]*3))
        fb.next_frame()
        with self.assertRaisesRegex(ValueError,'synchronized'):
            fb.next_frame()
        row[0]+=.0025
        row[21]=np.nan
        with self.assertRaisesRegex(ValueError,'invalid/missing'):
            fb.next_frame()

    def test_read_missing_wheels(self):
        rows=Actor(ROOT.parent/'offline').cfg['motors']
        dev=object.__new__(Inputs)
        dev.rows=rows
        dev.async_mode=False
        dev.strict_async=False
        dev.stale_limit=.005
        dev.pad=Mock()
        dev.pad.poll.return_value=('',(0.,0.,0.))
        dev.scales=[{} for _ in rows]
        dev.imu=Mock()
        dev.imu.in_waiting=0
        dev.imu.read.return_value=b'\0'
        dev.parser=Mock(crc_errors=0)
        dev.parser.feed.return_value=[(4,np.zeros(4)),(2,np.zeros(3)),(1,np.zeros(3))]
        legs=[i for i,r in enumerate(rows) if not r['name'].endswith('_foot_joint')]
        wheels=[i for i,r in enumerate(rows) if r['name'].endswith('_foot_joint')]
        dev.exchange=Mock(return_value={i:(time.monotonic(),{'state_code':1}) for i in legs})
        with patch('live_inputs.decode_state',return_value=dict(position_rad=1.,velocity_rad_s=2.,torque_estimate_Nm=3.)):
            row,event,cmd=dev.read(.01)
        self.assertEqual(row.shape,(59,))
        self.assertTrue(np.isfinite(row).all())
        self.assertTrue(np.all(row[1:49].reshape(3,16)[:,wheels]==0.))
        self.assertTrue(np.all(row[1:49].reshape(3,16)[:,legs]!=0.))
        dev.exchange.return_value={i:(time.monotonic(),{'state_code':1}) for i in legs[1:]}
        with self.assertRaisesRegex(ConnectionError,'no status'):
            dev.read(.01)


if __name__=='__main__':
    unittest.main(verbosity=2)
