"""Bounded discovery, graph memory, and reproducible process-sharded experiments."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import hashlib
import json
import multiprocessing
import random
import sqlite3


def synthesize(prefix, qualification, count=4):
    """Discover rational affine recurrences of order 1..3, then qualify unseen terms."""
    if not 10 <= len(prefix) <= 64 or not 3 <= len(qualification) <= 64 or not 1 <= count <= 16:
        raise ValueError('sequence bounds')
    if any(type(v) is not int or abs(v)>10**15 for v in (*prefix,*qualification)):
        raise ValueError('integer domain')
    for order in range(1,4):
        rows=[[Fraction(1), *map(Fraction,prefix[i-order:i]), Fraction(prefix[i])] for i in range(order,len(prefix))]
        n=order+1; pivot=0
        for col in range(n):
            p=next((j for j in range(pivot,len(rows)) if rows[j][col]),None)
            if p is None:break
            rows[pivot],rows[p]=rows[p],rows[pivot]
            scale=rows[pivot][col];rows[pivot]=[x/scale for x in rows[pivot]]
            for j in range(len(rows)):
                if j!=pivot:
                    scale=rows[j][col];rows[j]=[x-scale*y for x,y in zip(rows[j],rows[pivot])]
            pivot+=1
        if pivot!=n or any(not any(row[:-1]) and row[-1] for row in rows):continue
        coeff=[row[-1] for row in rows[:n]]
        if any(abs(c)>10**6 or c.denominator>10**6 for c in coeff):continue
        state=list(map(Fraction,prefix));pred=[]
        for _ in range(len(qualification)+count):
            value=coeff[0]+sum(c*x for c,x in zip(coeff[1:],state[-order:]))
            if value.denominator!=1 or abs(value)>10**18:break
            state.append(value);pred.append(int(value))
        if len(pred)==len(qualification)+count and pred[:len(qualification)]==list(qualification):
            return {'order':order,'coefficients':[str(x) for x in coeff],'predictions':pred[len(qualification):], 'assumption':'affine recurrence, not a unique rule'}
    return None


class KnowledgeGraph:
    """Local provenance graph. Relations are supplied assertions, not inferred facts."""
    def __init__(self,path):
        self.db=sqlite3.connect(path,timeout=5)
        self.db.execute('CREATE TABLE IF NOT EXISTS facts (subject TEXT, relation TEXT, object TEXT, source TEXT, PRIMARY KEY(subject,relation,object,source))')
    def add(self,subject,relation,obj,source):
        values=(subject,relation,obj,source)
        if any(not isinstance(x,str) or not 1<=len(x.encode())<=256 for x in values):raise ValueError('fact bounds')
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if self.db.execute('SELECT COUNT(*) FROM facts').fetchone()[0]>=4096 and not self.db.execute('SELECT 1 FROM facts WHERE subject=? AND relation=? AND object=? AND source=?',values).fetchone():raise ValueError('graph capacity')
            self.db.execute('INSERT OR IGNORE INTO facts VALUES (?,?,?,?)',values)
    def paths(self,start,end,relation,max_hops=4):
        if not 1<=max_hops<=8:raise ValueError('hop bound')
        # Only traverse one explicit relation; reachability is not a new asserted fact.
        edges={}
        for s,r,o,src in self.db.execute('SELECT subject,relation,object,source FROM facts WHERE relation=? ORDER BY subject,object,source',(relation,)):
            edges.setdefault(s,[]).append((o,src))
        queue=deque([(start,[])]);seen={start}
        while queue:
            node,path=queue.popleft()
            if node==end:return path
            if len(path)>=max_hops:continue
            for obj,src in edges.get(node,[]):
                if obj not in seen:
                    seen.add(obj);queue.append((obj,path+[[node,relation,obj,src]]))
        return None
    def close(self):self.db.close()


def _shard(job):
    seed,n=job;rng=random.Random(seed);matched=0;baseline=0;abstained=0
    for i in range(n):
        order=1+i%3;coeff=[rng.randint(-2,2) for _ in range(order)];coeff[0]=rng.choice([-2,-1,1,2]);bias=rng.randint(-4,4)
        seq=[rng.randint(-9,9) for _ in range(order)]
        while len(seq)<20:seq.append(bias+sum(a*b for a,b in zip(coeff,seq[-order:])))
        guess=synthesize(seq[:12],seq[12:16]);matched+=guess is not None and guess['predictions']==seq[16:]
        abstained+=guess is None;baseline+=all(seq[15]+i*(seq[15]-seq[14])==seq[15+i] for i in range(1,5))
    return {'seed':seed,'cases':n,'matched':matched,'abstained':abstained,'baseline_four_terms':baseline}


def experiment(seeds=(5301,5302,5303,5304),n=128,workers=2):
    if not 1<=len(seeds)<=16 or len(set(seeds))!=len(seeds) or not 1<=n<=256 or not 1<=workers<=4:raise ValueError('experiment budget')
    jobs=[(seed,n) for seed in seeds]
    reference=[_shard(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:results=list(pool.map(_shard,jobs))
    if results!=reference:raise RuntimeError('shard replay mismatch')
    report={'shards':results,'cases':sum(r['cases'] for r in results),'matched':sum(r['matched'] for r in results),'abstained':sum(r['abstained'] for r in results),'baseline_four_terms':sum(r['baseline_four_terms'] for r in results),'workers':workers,'promoted':False}
    report['sha256']=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()
    return report


if __name__=='__main__':print(json.dumps(experiment(),indent=2))
