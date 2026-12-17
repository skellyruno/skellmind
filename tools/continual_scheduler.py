"""R17 bounded, resumable offline experimentation. No deployment or network calls."""
import argparse, hashlib, itertools, json, os, pathlib, random, sqlite3, subprocess, time
from collections import defaultdict
from pathlib import Path

SEED=17017
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
def ok(r,t):
    p,q,v=(t>>2)&1,(t>>1)&1,t&1
    return (not(p and q) or bool(v),(p^q)==v,not(p and q),(p|q)==v)[r]
def exact(r,t):
    # Independent bit-mask truth-table evaluation, not the generator.
    p,q,v=(sum(((x>>b)&1)<<i for i,x in enumerate(t)) for b in (2,1,0))
    return int((p&q&~v,p^q^v,p&q,(p|q)^v)[r]==0)
def key(e): return e[0],tuple(e[1])
def legacy_rows():
    rows=[]
    for p,q,r in itertools.product(range(16),repeat=3):
        t=[((p>>i)&1)*4+((q>>i)&1)*2+((r>>i)&1) for i in range(4)]
        rows.append((0,t,exact(0,t)))
    random.Random(15004).shuffle(rows)
    return rows
def make_split(seed,count,lengths,seen,legacy=False):
    rng=random.Random(seed); data=[]
    for rule in range(4):
        good=[i for i in range(8) if ok(rule,i)];bad=[i for i in range(8) if not ok(rule,i)]
        for n in lengths:
            for i in range(count):
                for _ in range(100000):
                    t=rng.choices(good,k=n);label=int(i%2==0)
                    if not label:
                        k=(1 if i%4==1 else rng.randint(1,n)) if legacy else (1 if i%8!=7 else rng.randint(1,n))
                        for pos in rng.sample(range(n),k):t[pos]=rng.choice(bad)
                    e=(rule,t,label)
                    if key(e) not in seen:break
                else:raise RuntimeError('split capacity')
                assert exact(rule,t)==label;seen.add(key(e));data.append(e)
    rng.shuffle(data)
    return data
def datasets(fixture):
    old=legacy_rows();seen=set(map(key,old))
    # Replay exactly the R16 split generator to prevent accidental reuse.
    for seed,n,lens in ((16002,320,(8,)),(16003,96,(8,))):
        make_split(seed,n,lens,seen,legacy=True)
    expected_ret=make_split(16004,192,(8,16),seen,legacy=True)+old[2560:]
    from logic_challenges import fixtures
    seen.update((r['rule'],tuple(r['tokens'])) for r in fixtures())
    lines=Path(fixture).read_text().splitlines();ret=[]
    if len(lines)!=1+int(lines[0]) or int(lines[0])!=3072:raise ValueError('R16 fixture count')
    for line in lines[1:]:
        parts=line.split();n,r=map(int,parts[:2]);t=list(map(int,parts[2:-2]))
        if n!=len(t) or (r,tuple(t)) not in seen:raise ValueError('unexpected R16 fixture row')
        ret.append((r,t,exact(r,t)))
    if len(set(map(key,ret)))!=3072 or set(map(key,ret))!=set(map(key,expected_ret)):raise ValueError('fixture identity mismatch')
    # No training example includes any prior validation/holdout or new validation/holdout key.
    pool=make_split(SEED,160,(8,12,24),seen)
    validation=make_split(SEED+1,48,(12,24,32),seen)
    holdout=make_split(SEED+2,64,(16,32,64),seen)
    oldval=old[2048:2560]
    return pool,validation+oldval,holdout,ret,old[:2048]
def datafile(path,rows):
    path=Path(path);path.write_text(str(len(rows))+'\n'+''.join(f'{len(t)} {r} {y} '+ ' '.join(map(str,t))+'\n' for r,t,y in rows));return path
def invoke(binary,*args):
    return subprocess.run([str(binary),*map(str,args)],check=True,text=True,capture_output=True,timeout=300).stdout
def score(binary,weight,path,rows):
    result=[(int(p),float(a),float(b)) for p,a,b in (line.split() for line in invoke(binary,'score',weight,path).splitlines())]
    if len(result)!=len(rows):raise RuntimeError('prediction count')
    return result
def metrics(rows,pred):
    groups=defaultdict(lambda:[0,0]); correct=[]
    for (r,t,y),(p,a,b) in zip(rows,pred):
        v=int(p==y);correct.append(v);g=groups[f'{r}/{len(t)}'];g[0]+=v;g[1]+=1
    return {'correct':sum(correct),'cases':len(rows),'groups':dict(sorted(groups.items()))},correct
def choose(pool,pred,rng,mining):
    groups=defaultdict(list)
    for i,(r,t,y) in enumerate(pool):
        p,a,b=pred[i];margin=(b-a)*(2*y-1)
        groups[r,len(t),y].append((margin,rng.random(),i))
    indices=[]
    for g in sorted(groups):
        group=groups[g]
        if mining:group.sort()
        else:group.sort(key=lambda x:x[1])
        indices.extend(i for _,_,i in group[:20])
    data=[pool[i] for i in indices];rng.shuffle(data)
    return data,sum(pred[i][0]!=pool[i][2] for i in indices)
def run(binary,initial,fixture,out,stop_after=None):
    binary,initial,fixture,out=map(lambda p:Path(p).resolve(),(binary,initial,fixture,out))
    out.mkdir(parents=True,exist_ok=True)
    config={'version':1,'seed':SEED,'initial_sha256':sha(initial),'binary_sha256':sha(binary),'fixture_sha256':sha(fixture),'scheduler_sha256':sha(__file__),'rounds':2,'epochs':2,'examples_per_round':960, 'optimizer':'Adam, reset each round; same sample/step budget; lengths matched across arms'}
    # A single durable SQLite lock on a separate DB prevents concurrent workers.
    # Progress commits survive interruption; incomplete jobs are retried from their predecessor.
    guard=sqlite3.connect(out/'worker.sqlite',timeout=0);guard.execute('CREATE TABLE IF NOT EXISTS worker(x INTEGER)');guard.commit();guard.execute('BEGIN IMMEDIATE')
    db=sqlite3.connect(out/'ledger.sqlite');db.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT)');db.execute('CREATE TABLE IF NOT EXISTS jobs(name TEXT PRIMARY KEY,record TEXT)');db.commit()
    try:
        old=db.execute("SELECT value FROM meta WHERE key='config'").fetchone()
        if old and json.loads(old[0])!=config:raise ValueError('resume identity mismatch')
        db.execute("INSERT OR IGNORE INTO meta VALUES ('config',?)",(json.dumps(config,sort_keys=True),));db.commit()
        pool,val,test,ret,oldtrain=datasets(fixture)
        paths={name:datafile(out/(name+'.data'),rows) for name,rows in [('pool',pool),('validation',val),('holdout',test),('retention',ret)]}
        # Evidence includes all splits; no hold-out score is accessed before selection.
        splits={name:sha(p) for name,p in paths.items()}
        old=db.execute("SELECT value FROM meta WHERE key='splits'").fetchone()
        if old and json.loads(old[0])!=splits:raise ValueError('split mismatch')
        db.execute("INSERT OR IGNORE INTO meta VALUES ('splits',?)",(json.dumps(splits,sort_keys=True),));db.commit()
        designs=[('continued_random',2,1,False,True),('continued_mining',2,1,True,True),('constructed_1head_max',1,1,True,False),('constructed_2head_max',2,1,True,False),('constructed_4head_max',4,1,True,False),('constructed_2head_mean',2,0,True,False)]
        records=[];finals={'r16':initial};completed=0
        for name,heads,poolmode,mining,warm in designs:
            parent=initial
            if not warm:
                parent=out/(name+'-init.weights');invoke(binary,'init',heads,poolmode,SEED+100,parent)
            for round_i in range(2):
                job=f'{name}-{round_i+1}';weight=out/(job+'.weights')
                cached=db.execute('SELECT record FROM jobs WHERE name=?',(job,)).fetchone()
                if cached:
                    record=json.loads(cached[0])
                    if sha(weight)!=record['weight_sha256'] or sha(parent)!=record['parent_sha256'] or sha(out/(job+'.data'))!=record['data_sha256']:raise ValueError('resume checkpoint integrity')
                else:
                    pred=score(binary,parent,paths['pool'],pool);rng=random.Random(SEED+10+round_i)
                    chosen,errors=choose(pool,pred,rng,mining)
                    # Rehearse identical legacy examples across arms; no old validation/test examples.
                    selected=chosen+random.Random(SEED+900+round_i).sample(oldtrain,480)
                    assert len(selected)==960 and len(set(map(key,selected)))==960
                    train=datafile(out/(job+'.data'),selected);tmp=weight.with_suffix('.tmp')
                    start=time.monotonic();log=invoke(binary,'fit',parent,train,tmp,2,SEED+40+round_i);elapsed=time.monotonic()-start
                    os.replace(tmp,weight);(out/(job+'.log')).write_text(log)
                    v,_=metrics(val,score(binary,weight,paths['validation'],val))
                    record={'job':job,'architecture':{'heads':heads,'pool':'max' if poolmode else 'mean'},'warm_start':warm,'mining':mining,'mined_errors_before_fit':errors,'training_examples':len(selected),'epochs':2,'optimizer_steps':60,'fit_seconds':elapsed,'parent_sha256':sha(parent),'weight_sha256':sha(weight),'data_sha256':sha(train),'validation':v}
                    db.execute('INSERT INTO jobs VALUES (?,?)',(job,json.dumps(record,sort_keys=True)));db.commit()
                    print(job,'counterexamples',errors,'validation',v['correct'],'/',v['cases'],'seconds',round(elapsed,2),flush=True)
                records.append(record);parent=weight;completed+=1
                if stop_after is not None and completed>=stop_after:return {'paused':True,'jobs':completed}
            finals[name]=parent
        # Frozen selection uses only validation accuracy and worst group accuracy; ties retain R16.
        v={name:metrics(val,score(binary,p,paths['validation'],val))[0] for name,p in finals.items()}
        def rank(name):return (v[name]['correct'],min(a/b for a,b in v[name]['groups'].values()))
        selected=max(finals,key=rank)
        write_json(out/'selection.json',{'selected':selected,'validation':v,'candidate_sha256':{n:sha(p) for n,p in finals.items()},'policy':'validation total, worst group, stable order (R16 first); no retrospective reselection'})
        references={}; correct={}
        for name,p in finals.items():
            a,ac=metrics(test,score(binary,p,paths['holdout'],test));b,bc=metrics(ret,score(binary,p,paths['retention'],ret));references[name]={'fresh':a,'retention':b};correct[name]=ac,bc
        for name in finals:
            references[name]['fresh_regressions']=sum(a and not b for a,b in zip(correct['r16'][0],correct[name][0]))
            references[name]['retention_regressions']=sum(a and not b for a,b in zip(correct['r16'][1],correct[name][1]))
        fresh_reg=references[selected]['fresh_regressions'];old_reg=references[selected]['retention_regressions']
        eligible=selected!='r16' and not fresh_reg and not old_reg and references[selected]['fresh']['correct']>references['r16']['fresh']['correct']
        report={'config':config,'splits':splits,'jobs':records,'validation_selected':selected,'competition':references,'fresh_regressions':fresh_reg,'retention_regressions':old_reg,'eligible_for_review':eligible,'promoted':False,'exact_symbolic_correct':sum(exact(r,t)==y for r,t,y in test+ret),'exact_symbolic_cases':len(test)+len(ret),'scope':'Structured four-rule specialist; same examples and optimizer steps per candidate, not equal FLOPs; new heldout lengths 16/32/64; all model results separate from exact verifier.'}
        write_json(out/'report.json',report);return report
    finally:
        db.close();guard.rollback();guard.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binary',required=True);p.add_argument('--initial',required=True);p.add_argument('--fixture',required=True);p.add_argument('--out',required=True);p.add_argument('--stop-after',type=int);a=p.parse_args()
    result=run(a.binary,a.initial,a.fixture,a.out,a.stop_after);print(json.dumps({k:v for k,v in result.items() if k!='jobs'},indent=2))
