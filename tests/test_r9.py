import hashlib
import pathlib
import random
import sys
import tempfile
import unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from experiment_store import ExperimentStore
from native_bridge import NativeBridge
from test_evolution import experiment


class StoreTests(unittest.TestCase):
    def test_restart(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'journal.db'; report=experiment()
            s=ExperimentStore(p,'overlap'); digest=s.save(report)
            s.remember('one','orchard research','fixture-a')
            s.remember('one','orchard research','fixture-a')
            with self.assertRaises(ValueError):s.remember('one','changed','fixture-b')
            self.assertEqual(s.save(report),digest)
            with self.assertRaises(ValueError):s.activate(digest)
            self.assertEqual(s.activate(digest,approved=True),'idf-edit');s.close()
            s=ExperimentStore(p,'ignored');self.assertEqual(s.active,'idf-edit')
            with self.assertRaises(ValueError):s.activate(digest,approved=True)
            self.assertEqual(s.rollback(),'overlap');s.close()
            s=ExperimentStore(p,'ignored');self.assertEqual(s.active,'overlap')
            self.assertEqual(s.records(),{'one':{'text':'orchard research','source':'fixture-a'}})
            self.assertEqual(s.events(),[('activate','idf-edit',digest),('rollback','overlap',None)])
            with self.assertRaises(ValueError):s.rollback()
            with self.assertRaises(ValueError):s.save(dict(report,selected='bad'))
            s.close()


def bridge_test(path):
    digest=hashlib.sha256(path.read_bytes()).hexdigest();bridge=NativeBridge(path,digest)
    rng=random.Random(5101)
    for _ in range(128):
        a,b=rng.getrandbits(64),rng.getrandbits(64)
        for op,want in [('add',a+b),('mul',a*b),('xor',a^b)]:
            assert bridge.arithmetic(a,op,b)['answer']==want%2**64
    for a,op,b in [(1,'halt',2),(-1,'add',1),(True,'mul',1)]:
        try:bridge.arithmetic(a,op,b)
        except ValueError:pass
        else:raise AssertionError('invalid input')
    try:NativeBridge(path,'0'*64)
    except ValueError:pass
    else:raise AssertionError('bad digest accepted')
    print('PASS 384 actual SkellLang calls; malformed operations and hash rejection')


if __name__=='__main__':
    if len(sys.argv)>1:bridge_test(pathlib.Path(sys.argv.pop(1)))
    unittest.main()
