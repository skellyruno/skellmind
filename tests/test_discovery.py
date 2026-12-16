import pathlib
import random
import sys
import unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from discovery import discover


class DiscoveryTests(unittest.TestCase):
    def test_polynomial(self):
        rng=random.Random(5110);baseline=0;selected=0
        for degree in range(1,5):
            for _ in range(256):
                coeff=[rng.randint(-9,9) for i in range(degree)]+[rng.choice([-3,-2,-1,1,2,3])]
                values=[sum(c*n**i for i,c in enumerate(coeff)) for n in range(16)]
                result=discover(values[:8],values[8:12],4)
                self.assertEqual(result['order'],degree)
                self.assertEqual(result['predictions'],values[12:])
                baseline+=values[12]==2*values[11]-values[10];selected+=1
        print(f'PASS {selected} discovered polynomial rules; first-difference baseline {baseline}/1024')

    def test_abstain(self):
        self.assertIsNone(discover([0,1,2,3,4,5],[6,7,9]))
        self.assertIsNone(discover([1,2,4,8,16,32,64,128],[256,512,1024]))
        with self.assertRaises(ValueError):discover([1,2],[3,4,5])
        with self.assertRaises(ValueError):discover([True,1,2,3,4,5],[6,7,8])

if __name__=='__main__':unittest.main()
