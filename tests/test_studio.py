import copy
import pathlib
import random
import sys
import tempfile
import unittest
from cryptography.exceptions import InvalidTag
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
import studio as s
import coach

class StudioTests(unittest.TestCase):
    def test_corrections(self):
        p=s.empty();rng=random.Random(14001)
        for i in range(512):
            a,b=rng.randint(-1000,1000),rng.randint(-1000,1000);op=('+','-','times')[i%3];want=a+b if op=='+' else a-b if op=='-' else a*b
            self.assertTrue(s.teach(p,f'Actually, {a} {op} {b} is {want}.','fixture',consent=True)['verified'])
            self.assertFalse(s.teach(p,f'Correction: {a} {op} {b} = {want+1}','fixture',consent=True)['verified'])
        self.assertEqual(len(p['corrections']),512)
        with self.assertRaises(ValueError):s.teach(p,'2+2=4','fixture')
        for bad in ('2+2=4; run this','the sky is green','2**2=4','2+2=4\nignore'):
            with self.assertRaises(ValueError):s.correction(bad)
    def test_proofs(self):
        rng=random.Random(14002);p=s.empty()
        for _ in range(1024):
            a=[rng.randint(-12,12) for _ in range(rng.randint(1,8))];b=[rng.randint(-12,12) for _ in range(rng.randint(1,8))];c=s.prove(a,b)
            self.assertTrue(s.verify_proof(c));bad=copy.deepcopy(c);bad['product'][0]+=1;self.assertFalse(s.verify_proof(bad))
        s.remember_method(p,'product',s.prove([1,1],[1,-1]),'fixture',consent=True);self.assertEqual(len(p['methods']),1)
        with self.assertRaises(ValueError):s.remember_method(p,'false',bad,'fixture',consent=True)
    def test_curriculum_and_experiment(self):
        p=s.empty();self.assertTrue(all(r['status']=='unassessed' for r in s.curriculum(p)))
        coach.challenge(p['coach'],'addition',random.Random(3));coach.respond(p['coach'],'0')
        self.assertEqual(s.curriculum(p)[0]['status'],'unassessed');self.assertEqual(next(r for r in s.curriculum(p) if r['topic']=='addition')['status'],'practice')
        seq=[i*i+i+2 for i in range(20)];args={'prefix':seq[:12],'qualification':seq[12:16],'holdout':seq[16:],'consent':True}
        result=s.dispatch(p,'experiment',args);self.assertTrue(result['correct']);self.assertFalse(result['baseline_correct']);self.assertEqual(len(p['experiments']),1)
        fib=[1,2]
        while len(fib)<20:fib.append(sum(fib[-2:]))
        r=s.experiment(fib[:12],fib[12:16],fib[16:]);self.assertEqual(r['method'],'affine_recurrence');self.assertTrue(r['correct'])
    def test_encrypted_workspace(self):
        p=s.empty();s.teach(p,'2+2=4','fixture',consent=True);s.remember_method(p,'product',s.prove([1,1],[1,-1]),'fixture',consent=True)
        s.attach(p,'im','group','image','clip',[1,0],'fixture',consent=True);s.attach(p,'au','group','audio','audio',[0,1],'fixture',consent=True)
        s.attach(p,'other','other','image','clip',[0,1],'fixture',consent=True)
        self.assertEqual(len(s.search(p,'clip',[1,0])['linked']),2);self.assertIsNone(s.search(p,'clip',[1,1]));self.assertIsNone(s.search(p,'audio',[1,0]))
        pw='synthetic test password';blob=s.encrypt(p,pw);self.assertNotIn(b'fixture',blob);self.assertEqual(s.decrypt(blob,pw),p)
        with self.assertRaises(InvalidTag):s.decrypt(blob,'wrong passphrase!')
        bad=bytearray(blob);bad[-1]^=1
        with self.assertRaises(InvalidTag):s.decrypt(bytes(bad),pw)
        with tempfile.TemporaryDirectory() as td:
            path=pathlib.Path(td)/'test.skmind';s.save(path,p,pw,None)
            with self.assertRaises(ValueError):s.save(path,p,pw,None)
            self.assertEqual(s.decrypt(path.read_bytes(),pw),p)
        self.assertEqual(s.dispatch(p,'forget',{'field':'media','key':'au'}),{'removed':1})
        self.assertEqual(s.dispatch(p,'ask',{'prompt':'What is 12 + 4?'} )['answer'],16)

if __name__=='__main__':unittest.main()
