"""Bounded L*-style finite-state discovery with exact equivalence certificates.
A known finite teacher provides membership and equivalence oracles. This is
not inference of arbitrary software or proof of unknown real-world laws.
"""
from collections import deque
import argparse,json,pathlib,random


def validate(dfa):
    if not isinstance(dfa,dict) or set(dfa)!={'transitions','accepting'}:raise ValueError('DFA schema')
    ts,accept=dfa['transitions'],dfa['accepting'];n=len(ts)
    if not 1<=n<=64 or len(accept)!=n or any(type(v) is not bool for v in accept):raise ValueError('state bounds')
    if any(not isinstance(row,list) or len(row)!=2 or any(type(x) is not int or not 0<=x<n for x in row) for row in ts):raise ValueError('transition bounds')
    return dfa


def accepts(dfa,word):
    if not isinstance(word,str) or len(word)>256 or any(c not in '01' for c in word):raise ValueError('word domain')
    s=0
    for c in word:s=dfa['transitions'][s][int(c)]
    return dfa['accepting'][s]


def equivalence(a,b):
    validate(a);validate(b);queue=deque([(0,0,'')]);seen={(0,0)}
    while queue:
        i,j,w=queue.popleft()
        if a['accepting'][i]!=b['accepting'][j]:return w,None
        for c in range(2):
            p=(a['transitions'][i][c],b['transitions'][j][c])
            if p not in seen:seen.add(p);queue.append((*p,w+str(c)))
    return None,sorted([i,j] for i,j in seen)


def verify_certificate(a,b,certificate):
    """Independent inductive invariant check: initial pair, outputs, closure."""
    validate(a);validate(b)
    if not isinstance(certificate,list) or not 1<=len(certificate)<=4096:return False
    pairs=set()
    for row in certificate:
        if not isinstance(row,list) or len(row)!=2 or any(type(x) is not int for x in row):return False
        i,j=row
        if not 0<=i<len(a['accepting']) or not 0<=j<len(b['accepting']) or (i,j) in pairs:return False
        pairs.add((i,j))
    if (0,0) not in pairs:return False
    return all(a['accepting'][i]==b['accepting'][j] and all((a['transitions'][i][c],b['transitions'][j][c]) in pairs for c in range(2)) for i,j in pairs)


def learn(membership,compare):
    # Observation table of prefix/suffix behaviors. Closure/consistency refine
    # state distinctions; equivalence counterexamples expose missing states.
    S=[''];E=[''];cache={};ce=[]
    def ask(word):
        if len(word)>256:raise RuntimeError('word budget')
        if word not in cache:
            if len(cache)>=50000:raise RuntimeError('membership budget')
            value=membership(word)
            if type(value) is not bool:raise ValueError('oracle answer')
            cache[word]=value
        return cache[word]
    def row(s):return tuple(ask(s+e) for e in E)
    for step in range(512):
        if len(S)>256 or len(E)>64:raise RuntimeError('table budget')
        known={row(s) for s in S};extra=next((s+c for s in S for c in '01' if row(s+c) not in known),None)
        if extra is not None:S.append(extra);continue
        suffix=None
        for i,s in enumerate(S):
            for t in S[i+1:]:
                if row(s)!=row(t):continue
                for c in '01':
                    rs,rt=row(s+c),row(t+c)
                    if rs!=rt:suffix=c+E[next(k for k,(a,b) in enumerate(zip(rs,rt)) if a!=b)];break
                if suffix is not None:break
            if suffix is not None:break
        if suffix is not None:
            if suffix in E:raise RuntimeError('consistency progress')
            E.append(suffix);continue
        reps={}
        for s in S:reps.setdefault(row(s),s)
        states=list(reps);index={r:i for i,r in enumerate(states)}
        candidate=validate({'transitions':[[index[row(reps[r]+c)] for c in '01'] for r in states],'accepting':[ask(reps[r]) for r in states]})
        counterexample,certificate=compare(candidate)
        if counterexample is None:return candidate,certificate,{'membership_queries':len(cache),'counterexamples':ce,'table_refinements':step,'prefixes':len(S),'suffixes':len(E)},set(cache)
        if type(counterexample) is not str or len(counterexample)>256 or any(c not in '01' for c in counterexample) or ask(counterexample)==accepts(candidate,counterexample):raise ValueError('invalid counterexample')
        ce.append(counterexample);before=len(S)
        for i in range(len(counterexample)+1):
            if counterexample[:i] not in S:S.append(counterexample[:i])
        if before==len(S):raise RuntimeError('no counterexample progress')
    raise RuntimeError('refinement budget')


def experiment(out):
    rng=random.Random(16061);records=[];total=0;queries=0;counterexamples=0;rejected=0
    for k in range(128):
        n=2+k%7
        # Reachable ring under 0, randomized second transition and nontrivial outputs.
        target=validate({'transitions':[[(i+1)%n,rng.randrange(n)] for i in range(n)],'accepting':[False,True]+[bool(rng.getrandbits(1)) for _ in range(n-2)]})
        hyp,cert,stats,used=learn(lambda w:accepts(target,w),lambda h:equivalence(target,h))
        assert verify_certificate(target,hyp,cert)
        # The empty/start pair is mandatory; deliberately altered proof fails.
        assert not verify_certificate(target,hyp,[p for p in cert if p!=[0,0]]);rejected+=1
        # An incorrect start-state output cannot satisfy the same certificate.
        wrong={'transitions':hyp['transitions'],'accepting':hyp['accepting'].copy()};wrong['accepting'][0]=not wrong['accepting'][0]
        assert not verify_certificate(target,wrong,cert);rejected+=1
        for _ in range(128):
            while True:
                w=''.join(rng.choices('01',k=rng.randint(12,64)))
                if w not in used:used.add(w);break
            assert accepts(target,w)==accepts(hyp,w);total+=1
        queries+=stats['membership_queries'];counterexamples+=len(stats['counterexamples']);records.append({'teacher':target,'candidate':hyp,'certificate':cert,'stats':stats})
    report={'seed':16061,'teachers':len(records),'certified':len(records),'fresh_word_checks':total,'rejected_altered_certificates':rejected,'membership_queries':queries,'counterexamples':counterexamples,'scope':'bounded binary deterministic finite automata with exact teacher equivalence oracle; certificate proves equality for all words for each supplied finite teacher','promoted':False}
    out.mkdir(parents=True,exist_ok=True);(out/'automata.json').write_text(json.dumps(report,indent=2));(out/'automata-certificates.json').write_text(json.dumps(records,separators=(',',':')));print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);experiment(p.parse_args().out)
