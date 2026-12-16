import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from knowledge_cli import lookup
from research import KnowledgeGraph

class KnowledgeTests(unittest.TestCase):
    def test_restart_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'graph.db';g=KnowledgeGraph(p)
            self.assertEqual(lookup(g,'a','color')['status'],'unknown')
            g.add('a','color','green','fixture-1');g.add('a','color','green','fixture-2');g.close()
            g=KnowledgeGraph(p);result=lookup(g,'a','color');self.assertEqual(result['answer'],'green');self.assertEqual(len(result['evidence']),2);self.assertFalse(result['verified_truth'])
            g.add('a','color','blue','fixture-3');result=lookup(g,'a','color');self.assertEqual(result['status'],'conflict');self.assertIsNone(result['answer']);self.assertEqual(len(result['evidence']),3)
            with self.assertRaises(ValueError):lookup(g,'x'*257,'color')
            g.close()
    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'graph.db';tool=pathlib.Path(__file__).resolve().parents[1]/'tools/knowledge_cli.py'
            def run(*args):return json.loads(subprocess.check_output([sys.executable,str(tool),str(p),*args],text=True,timeout=5))
            self.assertTrue(run('add','first','contains','second','fixture')['stored_assertion'])
            self.assertEqual(run('lookup','first','contains')['answer'],'second')
            self.assertEqual(run('path','first','second','contains')['path'],[['first','contains','second','fixture']])

if __name__=='__main__':unittest.main()
