import unittest
from unittest.mock import Mock, patch
import m3
from m3 import Actor,BASE,Drives,inspect,encode
class Test(unittest.TestCase):
    def setUp(self):
        d=self.d=object.__new__(Drives)
        d.rows=Actor(BASE/'offline').cfg['motors']
        d.buses={r['serial_port']:Mock() for r in d.rows}
        for port in d.buses.values(): port.write.side_effect=len
        self.calls=[]
        self.patch=patch('m3.write_all',side_effect=lambda port,data:self.calls.append((port,data)))
        self.patch.start()
        self.addCleanup(self.patch.stop)
    def test_partial_write(self):
        d=self.d
        d.active=True
        ports=list(d.buses.values())
        bad=ports[0]
        def fake(port,data):
            if port is bad: raise OSError('unplugged mock')
            self.calls.append((port,data))
        m3.write_all.side_effect=fake
        with self.assertRaises(OSError):
            try: d.send([bytes(8)]*16)
            finally: d.stop()
        self.assertFalse(d.active)
        for port in ports[1:]:
            frames=[data for p,data in self.calls if p is port]
            self.assertEqual(len(frames),12)
            for buf in frames:
                self.assertEqual(len(buf),30)
                self.assertEqual(buf[21:29],b'\xff'*7+b'\xfd')
    def test_disconnect(self):
        d=self.d
        d.imu=Mock()
        d.pad=Mock()
        d.pad.poll.side_effect=ConnectionError('unplugged')
        d.start_async=Mock()
        d.prime_feedback=Mock()
        d.stop_async=Mock()
        with self.assertRaises(ConnectionError): d.run(Actor(BASE/'offline'))
        self.assertFalse(d.active)
        for p in d.buses.values():
            self.assertEqual(sum(port is p for port,_ in self.calls),16)
        self.assertTrue(all(len(data)==30 for _,data in self.calls))
    def test_invalid(self):
        for x in (float('nan'),13,-13):
            with self.assertRaises(ValueError): encode(x,0,0,0,False)
        self.assertEqual(encode(0,0,0,0,False).hex(),'7fff7ff0000007ff')
    def test_watchdog(self):
        d=self.d
        d.rows=d.rows[3:4]
        d.scales=[dict(PMAX=12.5,VMAX=200,TMAX=10)]
        port=d.buses[d.rows[0]['serial_port']]
        from live_inputs import FrameParser
        d.parsers={port:FrameParser()}
        port.read.side_effect=[bytes.fromhex('aa110844000000040033090000000055'),bytes.fromhex('aa1108440000000400330a0000000055')]
        with self.assertRaisesRegex(ValueError,'禁止带载'): inspect(d)
        self.assertFalse(d.active)
    def test_inspect_allows_zero_timeout(self):
        d=self.d
        d.rows=d.rows[3:4]
        d.scales=[dict(PMAX=12.5,VMAX=200,TMAX=10)]
        port=d.buses[d.rows[0]['serial_port']]
        from live_inputs import FrameParser
        d.parsers={port:FrameParser()}
        port.read.side_effect=[bytes.fromhex('aa110844000000040033090000000055'),bytes.fromhex('aa1108440000000400330a0100000055')]
        inspect(d)
if __name__=='__main__': unittest.main()
