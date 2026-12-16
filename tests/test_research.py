import pathlib
import sys
import tempfile
import unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from research import KnowledgeGraph, experiment, synthesize

class ResearchTests(unittest.TestCase):
    def test_graph(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'graph.db';g=KnowledgeGraph(p)
            g.add('a','contains','b','source-1');g.add('b','contains','c','source-2');g.add('c','contains','a','source-3');g.add('c','other','d','source-4');g.close()
            g=KnowledgeGraph(p);self.assertEqual(g.paths('a','c','contains'),[['a','contains','b','source-1'],['b','contains','c','source-2']]);self.assertIsNone(g.paths('a','d','contains'));self.assertIsNone(g.paths('a','c','contains',1));g.close()
    def test_synthesis(self):
        seq=[1,2]
        while len(seq)<20:seq.append(sum(seq[-2:]))
        self.assertEqual(synthesize(seq[:12],seq[12:16])['predictions'],seq[16:])
        self.assertIsNone(synthesize(seq[:12],[1,2,3,4]))
    def test_shards(self):
        r=experiment();print(r);self.assertEqual(r['cases'],512);self.assertEqual(r['matched']+r['abstained'],512);self.assertGreater(r['matched'],400)

if __name__=='__main__':unittest.main()
