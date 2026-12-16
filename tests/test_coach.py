import hashlib
import pathlib
import random
import sys
import tempfile
import unittest
from cryptography.exceptions import InvalidTag
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from coach import *
from test_preference_lab import rows

class CoachTests(unittest.TestCase):
    def test_math(self):
        rng=random.Random(13001)
        for topic in TOPICS:
            for level in range(1,6):
                for _ in range(64):
                    p=problem(topic,level,rng);v=solution(p)
                    self.assertTrue(verify(p,v));self.assertFalse(verify(p,str(Fraction(v)+1)))
        self.assertEqual(solution(['fractions',2,2,3,4]),'8/3')
        self.assertTrue(verify(['linear',2,3,4,5],'5'))
        for bad in ('1e999999999','1/0','9'*19):
            with self.assertRaises(ValueError):verify(['linear',2,3,4,5],bad)
    def test_adaptation(self):
        p=empty();rng=random.Random(13002)
        for _ in range(3):
            q=challenge(p,'addition',rng);self.assertEqual(q[1],1);self.assertEqual(challenge(p,'linear',rng),q);respond(p,solution(q))
        self.assertEqual(stats(p)['addition']['next_level'],2)
        q=challenge(p,'addition',rng);respond(p,str(Fraction(solution(q))+1));self.assertEqual(stats(p)['addition']['next_level'],1)
        self.assertEqual(stats(p)['linear']['attempts'],0)
        before=stats(p);self.assertFalse(teach(p,['linear',1,2,3,4],'5',consent=True)['accepted'])
        with self.assertRaises(ValueError):teach(p,['linear',1,2,3,4],'4')
        self.assertTrue(teach(p,['linear',1,2,3,4],'4',consent=True)['accepted']);self.assertEqual(stats(p),before)
    def test_portability(self):
        p=empty();q=challenge(p,'linear',random.Random(13003));respond(p,solution(q));password='synthetic-passphrase'
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/'profile.skcoach';save(path,p,password,None);raw=read(path)
            self.assertEqual(decrypt(raw,password),p);self.assertNotEqual(encrypt(p,password),raw)
            with self.assertRaises(InvalidTag):decrypt(raw,'wrong-passphrase')
            with self.assertRaises(InvalidTag):decrypt(raw[:-1]+bytes([raw[-1]^1]),password)
            with self.assertRaises(ValueError):save(path,p,password,None)
            second=path.with_name('portable.skcoach');second.write_bytes(raw);self.assertEqual(decrypt(read(second),password),p)
            save(path,p,password,hashlib.sha256(raw).digest());self.assertEqual(decrypt(read(path),password),p)
    def test_preference(self):
        p=empty();truth=[.9,.6,.1,.1];data={'features':['quality','speed','simplicity','novelty'],'baseline':[.5]*4,'training':rows(12010,'tr',truth),'validation':rows(12011,'va',truth),'holdout':rows(12012,'te',truth)}
        result=train_profile(p,data,consent=True);self.assertTrue(result['eligible_for_review']);self.assertFalse(result['active'])
        choices=[[1,1,0,0],[0,0,1,1]]
        self.assertIsNone(rank(p,choices)['best_index'])
        with self.assertRaises(ValueError):activate(p,result['report_sha256'])
        activate(p,result['report_sha256'],approved=True);self.assertEqual(rank(p,choices)['best_index'],0)
        restored=decrypt(encrypt(p,'synthetic-passphrase'),'synthetic-passphrase');self.assertEqual(rank(restored,choices),rank(p,choices))
        with self.assertRaises(ValueError):train_profile(p,data,consent=True)
        p['preference']['active']=False;self.assertIsNone(rank(p,choices)['best_index'])
    def test_discovery(self):
        seq=[n*n+3*n+1 for n in range(13)];r=discover(seq[:6],seq[6:9],4);self.assertEqual(r['predictions'],seq[9:]);self.assertIsNone(discover(seq[:6],[1,2,3],4))

if __name__=='__main__':unittest.main()
