"""Actual executable qualification and unseen length-32 challenge generation."""
import json,pathlib,random,subprocess,sys,tempfile,unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from automata_lab import learn,equivalence,accepts,verify_certificate
from logic_challenges import fixtures

class DiscoveryTests(unittest.TestCase):
    def test_counterexample_refinement(self):
        target={'transitions':[[1,0],[2,0],[0,1]],'accepting':[False,False,True]}
        h,c,stats,_=learn(lambda w:accepts(target,w),lambda h:equivalence(target,h))
        self.assertTrue(verify_certificate(target,h,c));self.assertIsNone(equivalence(target,h)[0]);self.assertGreater(stats['membership_queries'],0)
        self.assertFalse(verify_certificate(target,h,[[0,0]]))
    def test_bad_oracle(self):
        with self.assertRaises(ValueError):learn(lambda w:1,lambda h:(None,[]))
        with self.assertRaises(ValueError):learn(lambda w:False,lambda h:('',None))
    def test_fixtures(self):
        rows=fixtures();self.assertEqual(len(rows),32);self.assertEqual(len({r['prompt'] for r in rows}),32)
        self.assertEqual(sum(r['answer'] for r in rows),16)

def executable_checks(exe,weights,fixture,out):
    exe=pathlib.Path(exe).resolve();weights=pathlib.Path(weights).resolve();fixture=pathlib.Path(fixture).resolve()
    run=lambda *args:subprocess.run([str(exe),str(weights),*map(str,args)],capture_output=True,text=True,timeout=10)
    verified=run('verify',fixture);assert verified.returncode==0,verified.stderr;print(verified.stdout.strip())
    rows=[]
    for r in fixtures():
        result=run('query',r['rule'],*r['tokens']);assert result.returncode==0,result.stderr
        obj=json.loads(result.stdout);assert obj['answer']==bool(r['answer']);rows.append({**r,'result':obj})
    for args in [('query',4,0),('query',0,8),('query',0,-1),('query',0),('query',0,*([0]*65))]:assert run(*args).returncode!=0
    with tempfile.TemporaryDirectory() as d:
        p=pathlib.Path(d)/'bad.weights'
        for raw in (b'2 1\n',b'1 1\nNaN',weights.read_bytes()[:-500],weights.read_bytes()+b'123\n'):
            p.write_bytes(raw);assert subprocess.run([str(exe),str(p),'query','0','0'],capture_output=True,timeout=10).returncode!=0
    report={'cases':len(rows),'symbolic_correct':len(rows),'neural_correct':sum(r['result']['agreement'] for r in rows),'rows':rows,'scope':'fresh length-32 challenge; neither model training nor selection used this length'}
    pathlib.Path(out).write_text(json.dumps(report,indent=2));print(f"PASS 32 additional length-32 symbolic queries, neural agreement {report['neural_correct']}/32; malformed model/query rejection")

if __name__=='__main__':
    if len(sys.argv)==5:executable_checks(*sys.argv[1:]);sys.argv=sys.argv[:1]
    unittest.main()
