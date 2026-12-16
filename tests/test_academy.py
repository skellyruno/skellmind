import json,pathlib,random,sys,tempfile,unittest,wave,copy
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
import academy,academy_workspace as aw,studio,offline_snapshot
from cryptography.exceptions import InvalidTag

class AcademyTests(unittest.TestCase):
    def test_corpus(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td);r=academy.build_corpus(p);seen=set()
            for split in r:
                for row in map(json.loads,(p/(split+'.jsonl')).read_text().splitlines()):
                    self.assertNotIn(row['id'],seen);seen.add(row['id']);self.assertTrue(academy.verify(row['task'],row['answer']))
                    a=row['answer'];bad=not a if type(a) is bool else a+1 if type(a) is int else a+[100] if isinstance(a,list) else '0'
                    self.assertFalse(academy.verify(row['task'],bad))
            self.assertEqual(len(seen),1120)
    def test_discovery(self):
        rng=random.Random(15006)
        for _ in range(512):
            a=[rng.randint(-9,9) for _ in range(rng.randint(1,8))];b=[rng.randint(-9,9) for _ in range(rng.randint(1,8))]
            c=academy.discover_identity(a,b);self.assertEqual(c,studio.prove(a,b));c['product'][0]+=1;self.assertFalse(studio.verify_proof(c))
        for d in range(4):
            for _ in range(32):
                c=[rng.randint(-4,4) for i in range(d)]+[rng.choice([-3,-2,-1,1,2,3])];rows=[[x,sum(v*x**i for i,v in enumerate(c))] for x in range(-6,6)];r=academy.hypotheses(rows[:4],rows[4:8],rows[8:]);self.assertEqual(r['selected_degree'],d);self.assertEqual(r['holdout_correct'],4)
        with self.assertRaises(ValueError):academy.hypotheses([[1,1],[2,2],[3,3]],[[1,1],[5,5],[6,6]],[[7,7],[8,8],[9,9]])
    def test_profile(self):
        with tempfile.TemporaryDirectory() as td:
            path=pathlib.Path(td)/'new.skmind';pw='fixture-test-passphrase';w=aw.Workspace(path,pw,create=True);rng=random.Random(15007)
            for k in academy.METHODS:
                for _ in range(3):
                    t=w.apply(lambda p:aw.challenge(p,k,rng));self.assertTrue(w.apply(lambda p:aw.answer(p,academy.solve(t)))['correct'])
            t={'method':'gcd','args':[48,18]};self.assertFalse(w.apply(lambda p:aw.teach(p,t,7,'fixture',True))['verified']);self.assertTrue(w.apply(lambda p:aw.teach(p,t,6,'fixture',True))['verified'])
            w=aw.Workspace(path,pw);self.assertEqual(len(w.state['demonstrations']),1);self.assertTrue(all(r['level']==2 for r in aw.curriculum(w.state)))
            self.assertNotIn(b'fixture',path.read_bytes());
            with self.assertRaises(InvalidTag):aw.Workspace(path,'wrong-fixture-passphrase')
            old=aw.Workspace(path,pw);w.apply(lambda p:aw.challenge(p));
            with self.assertRaises(ValueError):old.apply(lambda p:aw.challenge(p))
    def test_offline_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            root=pathlib.Path(td);s=root/'source';s.mkdir();dest=root/'sealed'
            for name in offline_snapshot.REQUIRED:(s/name).write_text('synthetic integrity fixture; not model weights')
            self.assertEqual(offline_snapshot.seal(s,dest),str(dest));(dest/'model.safetensors').write_text('tampered')
            with self.assertRaises(ValueError):offline_snapshot.verify(dest)
    def test_media(self):
        import numpy as np
        from PIL import Image
        import local_media
        with tempfile.TemporaryDirectory() as td:
            root=pathlib.Path(td);img=root/'fixture.png';Image.new('RGB',(32,32),(255,0,0)).save(img);wav=root/'fixture.wav'
            with wave.open(str(wav),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes((np.sin(2*np.pi*440*np.arange(16000)/16000)*16000).astype('<i2').tobytes())
            p=aw.empty();
            with self.assertRaises(ValueError):local_media.attach(p['studio'],img,'i','g')
            for k,f in [('i',img),('a',wav)]:local_media.attach(p['studio'],f,k,'g',consent=True)
            restored=aw.decrypt(aw.encrypt(p,'fixture-test-passphrase'),'fixture-test-passphrase');self.assertEqual(len(restored['studio']['media']),2)
            modality,space,v,sha=local_media.describe(img);r=studio.search(restored['studio'],space,v);self.assertEqual(len(r['linked']),2);self.assertEqual(r['matched_id'],'i')
            self.assertEqual(restored['studio']['media'][0]['source'],'sha256:'+sha)
if __name__=='__main__':unittest.main()
