import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
from language_lab import propose, translate
from skellmind import ask


class LanguageTests(unittest.TestCase):
    def test_learning(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)/'pack.json'
            p.write_text(json.dumps({'revision':'fixture-v1','pairs':[['hello','zori']]}))
            original = p.read_bytes()
            observations = [['goodbye','lumi','s1'],['goodbye','lumi','s2'],['hello','bad','s1'],['unknown','x','s1']]
            result = propose(p, observations, [['hello','zori'],['goodbye','lumi']])
            self.assertTrue(result['eligible_for_review'])
            self.assertFalse(result['promoted'])
            self.assertEqual(result['added'], [['goodbye','lumi']])
            self.assertEqual(result['baseline_correct'], 1)
            self.assertEqual(result['candidate_correct'], 2)
            self.assertEqual(p.read_bytes(), original)
            self.assertFalse(propose(p, observations, [['hello','zori'],['goodbye','wrong']])['eligible_for_review'])
            self.assertFalse(propose(p, observations, [['hello','zori']])['eligible_for_review'])
            with self.assertRaises(ValueError): propose(p, observations + [observations[0]], [['hello','zori']])
            self.assertFalse(propose(p, [['hi','zori','s1'],['hi','zori','s2']], [['hi','zori']])['eligible_for_review'])
            self.assertFalse(propose(p, [['zori','new','s1'],['zori','new','s2']], [['zori','new']])['eligible_for_review'])
            with patch.dict(os.environ, {'SKELLMIND_LANGUAGE_PACK':str(p)}):
                self.assertEqual(ask('HELLO.','skellenese')['answer'],'zori')
                self.assertEqual(translate('zori',p)['answer'],'hello')
                with self.assertRaises(ValueError): ask('unknown','skellenese')


if __name__=='__main__': unittest.main()
