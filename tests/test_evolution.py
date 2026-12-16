import json
import pathlib
import sys
import unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from evolution import EvidenceMemory, GuardianRegistry, fingerprint, qualify


def experiment():
    words = ['orchard','telescope','volcano','sapphire','harbor','library','compass','pyramid',
             'lantern','canyon','meadow','glacier','circuit','archive','temple','forest']
    records = {str(i): word+' research collection' for i,word in enumerate(words)}
    memory = EvidenceMemory(records)
    def rows(start, end, prefix):
        result = []
        for i in range(start,end):
            w=words[i]
            result.append([prefix+str(i)+'a',w,str(i)])
            result.append([prefix+str(i)+'b',w[:-1]+'z',str(i)])
        result.extend([[prefix+'unknown',prefix+' unidentified',None],[prefix+'ambiguous','research '+prefix,None]])
        return result
    return qualify('overlap',['idf','idf-edit'],rows(0,8,'validation'),rows(8,16,'holdout'),memory.predict)


class EvolutionTests(unittest.TestCase):
    def test_selection(self):
        report=experiment()
        self.assertEqual(report['selected'],'idf-edit')
        self.assertEqual(report['holdout'],{'baseline_correct':10,'candidate_correct':18,'regressions':0,'cases':18})
        self.assertTrue(report['eligible_for_review']);self.assertFalse(report['promoted'])
        self.assertEqual(report,experiment())
        digest=report.pop('report_sha256');self.assertEqual(digest,fingerprint(report))

    def test_reject_regression(self):
        v=[[str(i),i,True] for i in range(8)]
        t=[[str(i),i,True] for i in range(8,16)]
        def predict(method,x):
            return x%2==0 if method=='base' else x<8
        r=qualify('base',['candidate'],v,t,predict)
        self.assertEqual(r['selected'],'candidate');self.assertFalse(r['eligible_for_review'])
        self.assertEqual(r['holdout']['regressions'],4)
        with self.assertRaises(ValueError):qualify('base',['candidate'],v,v,predict)
        with self.assertRaises(ValueError):qualify('base',['candidate'],v,[[str(i+10),i,True] for i in range(8)],predict)

    def test_activation_and_rollback(self):
        registry=GuardianRegistry("overlap");report=experiment()
        with self.assertRaises(ValueError):registry.activate(report)
        self.assertEqual(registry.active,"overlap")
        tampered=dict(report,selected="untrusted")
        with self.assertRaises(ValueError):registry.activate(tampered,approved=True)
        self.assertEqual(registry.activate(report,approved=True),"idf-edit")
        with self.assertRaises(ValueError):registry.activate(report,approved=True)
        self.assertEqual(registry.rollback(),"overlap")
        with self.assertRaises(ValueError):registry.rollback()

    def test_abstention(self):
        memory=EvidenceMemory({'a':'orchard','b':'orchard'})
        self.assertIsNone(memory.predict('idf-edit','orchard'))
        self.assertIsNone(memory.predict('idf-edit','unknown'))
        with self.assertRaises(ValueError):memory.predict('untrusted','orchard')


if __name__=='__main__':
    print(json.dumps(experiment(),indent=2))
    unittest.main()
