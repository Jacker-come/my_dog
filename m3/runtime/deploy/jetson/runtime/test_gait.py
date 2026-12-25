import tempfile
import unittest
from m3 import GaitTrace, np

class TestGait(unittest.TestCase):
    def test_ring(self):
        g=GaitTrace(.04)
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(g.save(folder))
            for i in range(5):
                g.data['tick'][g.n%g.size]=i
                g.n+=1
            with np.load(g.save(folder)) as f:
                np.testing.assert_array_equal(f['tick'][:,0],[3,4])
                self.assertEqual(f['obs'].shape,(2,315))
                self.assertEqual(int(f['total']),5)
