import unittest
from unittest.mock import Mock, patch
from live_inputs import Inputs

class TestIMU(unittest.TestCase):
    def setUp(self):
        self.d=d=object.__new__(Inputs)
        d.imu=Mock(in_waiting=1)
        d.imu.read.return_value=b'x'
        d.async_mode=True
        d.parser=Mock(crc_errors=0,buffer=b'',parse_errors=0)

    @patch('live_inputs.time.monotonic',return_value=1.)
    @patch('live_inputs.select.select',return_value=([1],[],[]))
    def test_split(self,ready,clock):
        self.d.parser.feed.side_effect=[[(1,'a'),(2,'g')],[(4,'q')]]
        self.assertEqual(self.d._read_imu(1.,.0025)[4][1],'q')
        self.assertLessEqual(ready.call_args.args[3],.000501)

    def test_crc(self):
        self.d.parser.feed.return_value=[(1,0),(2,0),(4,0)]
        self.d.parser.crc_errors=1
        with self.assertRaisesRegex(ConnectionError,'IMU CRC'):
            self.d._read_imu(0,.0025)

    def test_drop(self):
        self.d.parser.feed.side_effect=[[(1,0),(2,0),(4,0)],[(1,0),(2,0)]]
        self.d._read_imu(0,.0025)
        with self.assertRaisesRegex(ConnectionError,'missing=.*quat'):
            self.d._read_imu(0,.0025)

if __name__=='__main__':
    unittest.main()
