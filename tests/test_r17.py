import copy, json, pathlib, random, sqlite3, subprocess, sys, tempfile, unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import academy_discovery as bridge
import continual_scheduler as cs
import recursive_discovery as rd
import r17_competition as competition

class ResearchTests(unittest.TestCase):
    def test_counterexample(self):
        train=[(0,0,0),(1,0,1)]
        challenge=[(1,1,2),(2,3,5),(-3,2,-1)]
        got=rd.cegis(train,challenge)
        self.assertTrue(got['qualified']);self.assertGreater(len(got['history']),1)
        self.assertEqual(rd.evaluate(got['expression'],7,8),15)
        with self.assertRaises(ValueError):rd.cegis(train,train)
    def test_external_observations(self):
        with tempfile.TemporaryDirectory() as td:
            td=pathlib.Path(td);f=td/'source.json';f.write_text(json.dumps({'train':[[0,0,0],[1,2,3]],'qualification':[[2,3,5],[-1,3,2]],'holdout':[[8,7,15],[-6,9,3]]}));r=rd.analyze_observations(f,td)
            self.assertEqual(r['holdout_correct'],2);self.assertFalse(r['promoted'])
    def test_academy(self):
        with tempfile.TemporaryDirectory() as td:
            report=json.loads(json.dumps(rd.experiment(td)));out=bridge.verified_lessons(report)
            self.assertEqual(out['accepted'],9);self.assertEqual(out['rejected'],['noisy_response']);self.assertEqual(len(out['lessons']),576)
            self.assertEqual(len({r['id'] for r in out['lessons']}),576)
            for row in out['lessons']:
                self.assertTrue(bridge.verify_lesson(row))
                bad=copy.deepcopy(row);bad['answer']+=1;self.assertFalse(bridge.verify_lesson(bad))
            bad=copy.deepcopy(report);bad['experiments'][0]['expression']=0
            self.assertEqual(bridge.verified_lessons(bad)['accepted'],8)
            bad=copy.deepcopy(report);bad['experiments'][0]['holdout'][0][2]+=1
            with self.assertRaises(ValueError):bridge.verified_lessons(bad)
    def test_competition(self):
        rows=competition.fixtures();self.assertEqual(len(rows),48);self.assertEqual(sum(r['answer'] for r in rows),24)
        a={'rows':[{**r,'correct':True} for r in rows],'correct':48};b=copy.deepcopy(a);b['rows'][0]['prompt']='tampered'
        with self.assertRaises(ValueError):competition.compare(a,b)

def qualify(binary,initial,fixture,out):
    binary,initial,fixture,out=map(lambda x:pathlib.Path(x).resolve(),(binary,initial,fixture,out))
    result=cs.invoke(binary,'gradcheck');print(result.strip())
    pool,val,test,ret,old=cs.datasets(fixture)
    keys=set()
    for rows in (pool,val,test,ret,old):
        current=set(map(cs.key,rows));assert len(current)==len(rows) and not keys&current;keys|=current
    probes=[(r['rule'],r['tokens'],r['answer']) for r in competition.fixtures()]
    assert not keys&set(map(cs.key,probes)), 'competition leakage'
    with tempfile.TemporaryDirectory() as td:
        td=pathlib.Path(td);bad=td/'bad.data';bad.write_text('1\n1 0 1 6\n')
        r=subprocess.run([str(binary),'score',str(initial),str(bad)],capture_output=True)
        assert r.returncode!=0
        bad.write_text('1\n65 0 0 '+'0 '*65+'\n');assert subprocess.run([str(binary),'score',str(initial),str(bad)],capture_output=True).returncode!=0
        data=cs.datafile(td/'probe.data',probes)
        score={}
        for name,path in [('r16',initial),('continued_mining',out/'continued_mining-2.weights')]:
            m,_=cs.metrics(probes,cs.score(binary,path,data,probes));score[name]=m
        print('R17 matched native competition (48 fresh)',json.dumps(score))
        cs.write_json(out/'matched-native.json',{'scores':score,'probes':competition.fixtures(),'scope':'model-only scores, exact verifier separate; fixed native specialist receives structured inputs'})
        # Verify persisted checkpoints and cache-only resume.
        before={p.name:cs.sha(p) for p in out.glob('*.weights')}
        resumed=cs.run(binary,initial,fixture,out)
        assert before=={p.name:cs.sha(p) for p in out.glob('*.weights')} and len(resumed['jobs'])==12
        guard=sqlite3.connect(out/'worker.sqlite');guard.execute('BEGIN IMMEDIATE')
        try:
            try:cs.run(binary,initial,fixture,out)
            except sqlite3.OperationalError:pass
            else:raise AssertionError('concurrent execution accepted')
        finally:guard.rollback();guard.close()
        target=out/'continued_random-1.weights';original=target.read_bytes()
        try:
            target.write_bytes(original+b'\n')
            try:cs.run(binary,initial,fixture,out)
            except ValueError as exc:assert 'integrity' in str(exc)
            else:raise AssertionError('tampered checkpoint accepted')
        finally:target.write_bytes(original)
        # Full optimizer updates, including block weights, not just output head.
        a=initial.read_text().splitlines()[1:];b=(out/'continued_mining-2.weights').read_text().splitlines()[1:]
        assert len(a)==len(b)==17 and all(x.split()!=y.split() for x,y in zip(a,b))
    print('PASS: disjoint data, malformed labels/lengths, 17 updated parameter blocks, cache-only resume, concurrent worker and tampered checkpoint rejection')
if __name__=='__main__':
    if len(sys.argv)==5:qualify(*sys.argv[1:]);sys.argv=sys.argv[:1]
    unittest.main()
