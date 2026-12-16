import pathlib
import sys
import unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from media_analysis import describe

class MediaTests(unittest.TestCase):
    def test_tone(self):
        for sr in (8000,16000,48000):
            t=np.arange(sr)/sr
            for f in (250,500,1000):
                r=describe(.5*np.sin(2*np.pi*f*t),sr)
                self.assertAlmostEqual(r['rms'],.5/np.sqrt(2),places=10)
                self.assertAlmostEqual(r['peak'],.5,places=8)
                self.assertLess(abs(r['mean_frame_spectral_centroid_hz']-f),1)
                self.assertEqual(r['duration_seconds'],1.)
        silent=describe(np.zeros(4096),16000);self.assertIsNone(silent['mean_frame_spectral_centroid_hz']);self.assertIsNone(silent['crest_factor'])
    def test_bounds(self):
        for y,sr in (([float('nan')],16000),([9.],16000),([],16000),([0.],1000),([[0.]],16000)):
            with self.assertRaises(ValueError):describe(y,sr)

if __name__=='__main__':unittest.main()
