"""Opt-in pairwise preference learning. Numeric choices, not inferred intelligence or facts."""
import math
from evolution import fingerprint


def fit_python(baseline, tr, penalty):
    n=len(baseline)
    w=list(baseline)
    for _ in range(300):
        grad=[penalty*z for z in w]
        for x,y in tr:
            dot=max(-50.,min(50.,sum(a*b for a,b in zip(w,x))))
            error=(1/(1+math.exp(-dot))-y)/len(tr)
            for i in range(n):grad[i]+=error*x[i]
        w=[max(-8.,min(8.,a-.5*b)) for a,b in zip(w,grad)]
    return w

def learn(features, baseline, training, validation, holdout, *, consent=False, backend=None):
    if consent is not True:
        raise ValueError('explicit consent required')
    if not isinstance(features,list) or not 1<=len(features)<=32 or len(set(features))!=len(features) or any(not isinstance(f,str) or not 1<=len(f.encode())<=64 for f in features):
        raise ValueError('feature schema')
    n=len(features)
    def vector(v):
        if not isinstance(v,list) or len(v)!=n or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1 for x in v):raise ValueError('feature bounds')
        return v
    vector(baseline)
    ids=set();pairs=set()
    def check(rows):
        if not isinstance(rows,list) or not 16<=len(rows)<=1024:raise ValueError('split bounds')
        result=[]
        for row in rows:
            if not isinstance(row,list) or len(row)!=4:raise ValueError('feedback schema')
            key,a,b,label=row
            if not isinstance(key,str) or not 1<=len(key.encode())<=64 or key in ids or type(label) is not int or label not in (0,1):raise ValueError('feedback identity')
            vector(a);vector(b)
            # Reverse-order duplicates also invalidate split independence.
            pair=tuple(sorted((fingerprint([float(x) for x in a]),fingerprint([float(x) for x in b]))))
            if pair in pairs or a==b:raise ValueError('duplicate or tied alternatives')
            ids.add(key);pairs.add(pair);result.append(([x-y for x,y in zip(a,b)],label))
        return result
    tr,va,te=map(check,(training,validation,holdout))
    def fit(penalty):
        w=fit_python(baseline,tr,penalty) if backend is None else backend(baseline,tr,penalty)
        if not isinstance(w,list) or len(w)!=n or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>8 for x in w):raise ValueError('backend output')
        return w
    def assess(w,rows):
        return [int(sum(a*b for a,b in zip(w,x))>=0)==y for x,y in rows]
    def metrics(w,rows):
        a,b=assess(baseline,rows),assess(w,rows)
        return {'baseline_correct':sum(a),'candidate_correct':sum(b),'regressions':sum(x and not y for x,y in zip(a,b)),'cases':len(rows)}
    candidates=[]
    for penalty in (.001,.01,.1):
        w=fit(penalty);candidates.append({'penalty':penalty,'weights':w,**metrics(w,va)})
    eligible=[r for r in candidates if not r['regressions'] and r['candidate_correct']>r['baseline_correct']]
    winner=max(eligible,key=lambda r:(r['candidate_correct'],-r['penalty'])) if eligible else None
    selected=winner['weights'] if winner else list(baseline)
    test=metrics(selected,te)
    report={'features':features,'baseline':baseline,'weights':selected,'validation_candidates':candidates,'holdout':test,'eligible_for_review':bool(winner and not test['regressions'] and test['candidate_correct']>test['baseline_correct']),'training_sha256':fingerprint(training),'validation_sha256':fingerprint(validation),'holdout_sha256':fingerprint(holdout),'promoted':False,'meaning':'learned preferences, not verified facts'}
    return {**report,'sha256':fingerprint(report)}
