import pathlib
import random
import sys
import tempfile
import unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from personal import PersonalMemory, qualify_router, route


def examples(seed,prefix):
    rng=random.Random(seed);rows=[]
    for i in range(128):
        a,b=rng.uniform(.86,.99),rng.uniform(.05,.4)
        if i%4==0:scores={'math':a,'audio':b};want='math'
        elif i%4==1:scores={'math':b,'audio':a};want='audio'
        elif i%4==2:scores={'math':rng.uniform(.51,.59),'audio':rng.uniform(.1,.4)};want=None
        else:scores={'math':a,'audio':a-rng.uniform(.001,.04)};want=None
        rows.append([prefix+str(i),scores,want])
    return rows


class PersonalTests(unittest.TestCase):
    def test_memory(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'personal.db';m=PersonalMemory(p)
            with self.assertRaises(ValueError):m.teach('one','mix','compare level matched','owner','method')
            m.teach('one','mix','compare level matched','owner','method',consent=True)
            m.teach('two','mix','ignore levels','owner','claim',consent=True)
            m.close();m=PersonalMemory(p)
            self.assertEqual(m.lookup('mix','method')['answer'],'compare level matched')
            self.assertFalse(m.lookup('mix','method')['verified_truth'])
            m.teach('three','mix','different method','owner','method',consent=True)
            self.assertEqual(m.lookup('mix','method')['status'],'conflict')
            self.assertEqual(m.forget('three'),1)
            self.assertEqual(m.lookup('mix','method')['status'],'consistent')
            m.close()
    def test_media(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'media.db';m=PersonalMemory(p)
            with self.assertRaises(ValueError):m.attach('i','g','image','clip-v1',[1,0],'fixture')
            m.attach('i','g','image','clip-v1',[1,0],'fixture',consent=True)
            m.attach('t','g','text','clip-v1',[.99,.01],'fixture',consent=True)
            m.attach('a','g','audio','audio-v1',[0,1],'fixture',consent=True)
            m.attach('j','h','image','clip-v1',[0,1],'fixture',consent=True)
            m.close();m=PersonalMemory(p)
            r=m.search('clip-v1',[1,0]);self.assertEqual(r['group'],'g');self.assertEqual(len(r['linked']),3)
            self.assertIsNone(m.search('audio-v1',[1,0]));self.assertIsNone(m.search('clip-v1',[1,1]))
            with self.assertRaises(ValueError):m.search('clip-v1',[float('nan'),0])
            self.assertEqual(m.forget('a'),1);self.assertEqual(len(m.search('clip-v1',[1,0])['linked']),2);m.close()
    def test_router(self):
        report=qualify_router(examples(12001,'v'),examples(12002,'t'))
        print('routing holdout',report['holdout'],'selected',report['selected'])
        self.assertEqual(report['holdout']['candidate_correct'],128)
        self.assertEqual(report['holdout']['regressions'],0)
        self.assertTrue(report['eligible_for_review']);self.assertFalse(report['promoted'])
        self.assertIsNone(route({'a':.9,'b':.9},.6,.05))
        with self.assertRaises(ValueError):route({'a':float('inf')},.6,.05)

if __name__=='__main__':unittest.main()
