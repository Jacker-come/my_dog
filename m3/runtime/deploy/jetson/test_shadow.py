"""Offline fault injection. Never opens a device."""
import copy
import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock

from shadow import Actor, JOINTS, ROOT, mapping, np, replay_file, run, validate


class Faults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/'flat.npz',allow_pickle=False) as f:
            cls.raw=f['raw']
            cls.cmd=f['trace'][:,:4]
        cls.actor=Actor(ROOT.parent/'offline')

    def test_sensors(self):
        for index,value in [(0,0.), (0,1.), (20,np.nan), (36,np.inf), (49,5.)]:
            with self.subTest(index=index),self.assertRaises(ValueError):
                a=self.raw.copy()
                a[20,index]=value
                validate(a)

    def test_bad_mapping(self):
        for field,value in [('sign',0),('action',1),('observation',1),('can_id',3)]:
            cfg=copy.deepcopy(self.actor.cfg)
            cfg['motors'][0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                mapping(cfg)

    def test_inference_failure(self):
        for result in [np.full((1,16),np.nan),np.zeros((1,15)),np.ones((1,16))*2]:
            actor=copy.copy(self.actor)
            actor.net=Mock()
            actor.net.run.return_value=[result]
            with self.assertRaises(ValueError):
                actor.infer_numpy(np.zeros((1,315),np.float32))
        actor.net.run.side_effect=RuntimeError('injected')
        with self.assertRaises(RuntimeError):
            actor.infer_numpy(np.zeros((1,315),np.float32))

    def test_bad_event(self):
        commands=self.cmd.copy()
        commands[2,0]=100
        with self.assertRaises(ValueError):
            run(self.actor,self.raw,commands)

    def test_blob(self):
        with tempfile.TemporaryDirectory() as d:
            src,out=Path(d)/'input.npz',Path(d)/'result.npz'
            np.savez(src,raw=self.raw,commands=self.cmd)
            replay_file(self.actor,src,out)
            with np.load(out,allow_pickle=False) as r:
                self.assertEqual(r['actions'].shape,(233,16))
                self.assertEqual(r['obs'].shape,(233,315))
            src=Path(d)/'legs.jsonl'
            src.write_text(''.join(
                json.dumps({'name': name})+'\n'
                for name in JOINTS if not name.endswith('_foot_joint')))
            with self.assertRaisesRegex(ValueError,'missing drives: FL_foot_joint,FR_foot_joint,RL_foot_joint,RR_foot_joint'):
                replay_file(self.actor,src,Path(d)/'blocked.npz')
            self.assertFalse((Path(d)/'blocked.npz').exists())


if __name__=='__main__':
    unittest.main(verbosity=2)
