import pathlib
import sys
import unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from fresh_benchmark import fixtures,compare
from language_benchmark import fixtures as old

class FreshTests(unittest.TestCase):
    def test_split(self):
        rows=fixtures();self.assertEqual(rows,fixtures());self.assertEqual(len(rows),64)
        self.assertFalse({q for _,q,_,_ in rows}&{q for q,_,_ in old()})
        for group,q,kind,want in rows:
            if group=='arithmetic':
                a,op,b=q.removeprefix('What is ').removesuffix('?').split();a,b=int(a),int(b)
                self.assertEqual(want,{'+':a+b,'-':a-b,'*':a*b}[op])
            elif group=='sequence':
                seq=[int(x) for x in q.removeprefix('What comes next: ').removesuffix('?').split(',')];self.assertEqual(want,2*seq[-1]-seq[-2])
        base={'fixtures':[{'group':g,'prompt':q,'kind':k,'expected':a,'model_match':True,'hybrid_match':True} for g,q,k,a in rows],'raw':64,'hybrid':64,'wall_seconds':1.}
        self.assertEqual(compare(base,base)['raw_regressions'],0)
        with self.assertRaises(ValueError):compare(base,dict(base,fixtures=base['fixtures'][:-1]))

if __name__=='__main__':unittest.main()
