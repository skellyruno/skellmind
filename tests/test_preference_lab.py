import pathlib
import random
import sys
import unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from preference_lab import learn


def rows(seed,prefix,weights):
    rng=random.Random(seed);out=[]
    while len(out)<128:
        a=[rng.uniform(-1,1) for _ in weights];b=[rng.uniform(-1,1) for _ in weights]
        score=sum(w*(x-y) for w,x,y in zip(weights,a,b))
        if abs(score)<.45:continue
        out.append([prefix+str(len(out)),a,b,int(score>0)])
    return out


class PreferenceTests(unittest.TestCase):
    def test_isolated_profiles(self):
        baseline=[.5,.5,.5,.5];features=['quality','speed','simplicity','novelty']
        def run(seed,truth):return learn(features,baseline,rows(seed,'tr',truth),rows(seed+1,'va',truth),rows(seed+2,'te',truth),consent=True)
        first=run(12010,[.9,.6,.1,.1]);before=first['sha256'];second=run(12020,[.1,.1,.6,.9]);print('profile A',first['holdout'],'eligible',first['eligible_for_review']);print('profile B',second['holdout'],'eligible',second['eligible_for_review'])
        self.assertEqual(before,first['sha256']);self.assertEqual(first,run(12010,[.9,.6,.1,.1]));self.assertFalse(first['promoted']);self.assertFalse(second['promoted'])
        self.assertTrue(first['eligible_for_review']);self.assertTrue(second['eligible_for_review'])
        self.assertNotEqual(first['weights'],second['weights'])
    def test_guards(self):
        features=['a','b'];baseline=[.5,.5];tr=rows(1,'tr',[1,0]);va=rows(2,'va',[1,0]);te=rows(3,'te',[1,0])
        with self.assertRaises(ValueError):learn(features,baseline,tr,va,te)
        with self.assertRaises(ValueError):learn(features,baseline,tr,va,tr,consent=True)
        bad=list(te);bad[0]=['new',tr[0][2],tr[0][1],1-tr[0][3]]
        with self.assertRaises(ValueError):learn(features,baseline,tr,va,bad,consent=True)

if __name__=='__main__':unittest.main()
