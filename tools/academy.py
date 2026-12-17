"""SkellMind R15: teacher-authored methods, independently verified demonstrations.
No free-form claim is assumed true. This is not unrestricted theorem proving.
"""
import itertools, math, random, json, hashlib
from fractions import Fraction
from functools import reduce
from pathlib import Path

METHODS={
 'gcd':('Euclidean reduction','Use gcd(a,b)=gcd(b,a mod b), terminating at b=0.'),
 'modular':('Modular reduction','Reduce the operands before multiplying; equivalent modulo m.'),
 'logic':('Exhaustive truth assignments','Check each assignment before claiming an implication is valid.'),
 'sorting':('Ordering and conservation','A sorted output must be ordered and preserve the input multiset.'),
 'probability':('Finite sample spaces','Count favorable outcomes and divide by total equally likely outcomes.'),
}

def integers(xs,n,lo,hi):
    if not isinstance(xs,list) or len(xs)!=n or any(type(x) is not int or not lo<=x<=hi for x in xs):raise ValueError('operand bounds')
    return xs

def validate(task):
    if not isinstance(task,dict) or set(task)!={'method','args'} or task['method'] not in METHODS:raise ValueError('task schema')
    k,a=task['method'],task['args']
    if k=='gcd':integers(a,2,1,256)
    elif k=='modular':
        integers(a,3,0,256)
        if a[2]<2:raise ValueError('modulus')
    elif k=='logic':integers(a,3,0,15) # masks of two-variable truth tables: (p & q) -> r
    elif k=='sorting':
        if not isinstance(a,list) or not 2<=len(a)<=12:raise ValueError('list size')
        integers(a,len(a),-100,100)
    else:
        integers(a,2,1,64)
        if a[0]>a[1]:raise ValueError('sample bounds')
    return k,a

def solve(task):
    k,a=validate(task)
    if k=='gcd':
        x,y=a
        while y:x,y=y,x%y
        return x
    if k=='modular':return (a[0]%a[2])*(a[1]%a[2])%a[2]
    if k=='logic':return (a[0]&a[1]&(~a[2]))==0
    if k=='sorting':
        result=[]
        for x in a:
            i=0
            while i<len(result) and result[i]<=x:i+=1
            result.insert(i,x)
        return result
    return str(Fraction(*a))

def verify(task,answer):
    k,a=validate(task)
    if k=='gcd':return type(answer) is int and answer==max(i for i in range(1,min(a)+1) if all(x%i==0 for x in a))
    if k=='modular':return type(answer) is int and 0<=answer<a[2] and (a[0]*a[1]-answer)%a[2]==0
    if k=='logic':return type(answer) is bool and answer==all(not ((a[0]>>i)&1 and (a[1]>>i)&1) or bool((a[2]>>i)&1) for i in range(4))
    if k=='sorting':
        from collections import Counter
        return isinstance(answer,list) and len(answer)==len(a) and all(type(x) is int for x in answer) and all(x<=y for x,y in zip(answer,answer[1:])) and Counter(a)==Counter(answer)
    if not isinstance(answer,str) or len(answer)>32:return False
    try:
        f=Fraction(answer);return f.numerator*a[1]==f.denominator*a[0]
    except (ValueError,ZeroDivisionError):return False

def generate(method,level,rng):
    if method not in METHODS or type(level) is not int or not 1<=level<=5:raise ValueError('curriculum bounds')
    n=level*12
    if method=='gcd':a=[rng.randint(1,n) for _ in range(2)]
    elif method=='modular':a=[rng.randint(0,n),rng.randint(0,n),rng.randint(2,n)]
    elif method=='logic':a=[rng.randrange(16) for _ in range(3)]
    elif method=='sorting':a=[rng.randint(-n,n) for _ in range(level+3)]
    else:
        b=rng.randint(2,n);a=[rng.randint(1,b),b]
    return {'method':method,'args':a}

def question(task):
    k,a=validate(task)
    if k=='gcd':return f'Find the greatest common divisor of {a[0]} and {a[1]}.'
    if k=='modular':return f'Find the remainder of {a[0]} × {a[1]} divided by {a[2]}.'
    if k=='logic':return f'Truth-table masks {a}: does (P AND Q) imply R? (bit i is truth on assignment i; answer true/false)'
    if k=='sorting':return f'Sort the following integers ascending: {a}'
    return f'{a[0]} of {a[1]} equally likely outcomes are favorable. Give the probability as a fraction.'

def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def lessons(seed,n=128,exclude=()):
    rng=random.Random(seed);seen=set(exclude);rows=[]
    for method in METHODS:
        for _ in range(n):
            for retry in range(10000):
                task=generate(method,rng.randint(2,5),rng);key=digest(task)
                if key not in seen:break
            else:raise RuntimeError('unique lesson budget exhausted')
            seen.add(key);answer=solve(task);assert verify(task,answer)
            rows.append({'id':key,'task':task,'answer':answer,'method':METHODS[method][0],'explanation':METHODS[method][1],'source':'SkellMind R15 assistant-authored curriculum; exact independent verifier'})
    return rows

def build_corpus(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);seen=set();report={}
    for split,seed,n in [('train',15001,128),('validation',15002,32),('holdout',15003,64)]:
        rows=lessons(seed,n,seen);seen.update(r['id'] for r in rows)
        data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode();(out/(split+'.jsonl')).write_bytes(data);report[split]={'cases':len(rows),'sha256':hashlib.sha256(data).hexdigest()}
    (out/'corpus.json').write_text(json.dumps(report,indent=2));return report

# Hypothesis generation: derive bounded integer polynomial identity by interpolation,
# then verify against unseen samples and a degree bound for the supplied expressions.
def discover_identity(a,b):
    from studio import polynomial,verify_proof
    a,b=polynomial(a),polynomial(b);d=len(a)+len(b)-2
    if d>16:raise ValueError('degree bound')
    def ev(p,x):return sum(c*x**i for i,c in enumerate(p))
    # Newton forward interpolation with exact rational basis; no convolution.
    dif=[ev(a,x)*ev(b,x) for x in range(d+1)];coeff=[Fraction(0)]*(d+1);basis=[Fraction(1)]
    for k in range(d+1):
        for i,v in enumerate(basis):coeff[i]+=dif[0]*v
        dif=[y-x for x,y in zip(dif,dif[1:])]
        if k<d:
            nb=[Fraction(0)]*(len(basis)+1)
            for i,v in enumerate(basis):nb[i]-=k*v/(k+1);nb[i+1]+=v/(k+1)
            basis=nb
    if any(x.denominator!=1 for x in coeff):raise RuntimeError('noninteger product')
    cert={'rule':'integer_polynomial_product_v1','a':a,'b':b,'product':polynomial([int(x) for x in coeff])}
    if not verify_proof(cert):raise RuntimeError('identity proof failed')
    if any(ev(a,x)*ev(b,x)!=ev(cert['product'],x) for x in (-3,-2,-1,d+1,d+2)):raise RuntimeError('independent checks failed')
    return cert

# Discrete hypothesis competition: choose only using validation, then evaluate holdout.
def hypotheses(train,validation,holdout):
    if any(not isinstance(s,list) or not 3<=len(s)<=128 or any(not isinstance(r,list) or len(r)!=2 or any(type(x) is not int or abs(x)>10**6 for x in r) for r in s) for s in (train,validation,holdout)):raise ValueError('observations')
    if len({r[0] for s in (train,validation,holdout) for r in s})!=sum(map(len,(train,validation,holdout))):raise ValueError('overlap')
    # Candidate functions: constant, linear, quadratic, cubic. Exact interpolation.
    def fit(degree):
        points=train[:degree+1];coef=[Fraction(0)]*(degree+1)
        for i,(x,y) in enumerate(points):
            p=[Fraction(y)]
            for j,(z,_) in enumerate(points):
                if i==j:continue
                q=[Fraction(0)]*(len(p)+1)
                for k,v in enumerate(p):q[k]-=v*z/(x-z);q[k+1]+=v/(x-z)
                p=q
            for k,v in enumerate(p):coef[k]+=v
        return coef
    def pred(c,x):return sum(v*x**i for i,v in enumerate(c))
    candidates=[]
    for d in range(min(3,len(train)-1)+1):
        c=fit(d);tr=sum(pred(c,x)==y for x,y in train);va=sum(pred(c,x)==y for x,y in validation)
        candidates.append((tr,va,d,c))
    eligible=[r for r in candidates if r[0]==len(train) and r[1]==len(validation)]
    winner=min(eligible,key=lambda r:r[2]) if eligible else None
    return {'candidates':[{'degree':d,'train_correct':tr,'validation_correct':va} for tr,va,d,_ in candidates],'selected_degree':winner[2] if winner else None,'coefficients':[str(c) for c in winner[3]] if winner else None,'holdout_correct':sum(pred(winner[3],x)==y for x,y in holdout) if winner else 0,'holdout_cases':len(holdout),'promoted':False,'assumption':'polynomial family only; observations do not prove causation'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--discovery-report',type=Path);a=p.parse_args()
    if a.discovery_report:
        from academy_discovery import export
        print(json.dumps(export(a.discovery_report,a.output),indent=2))
    else:print(json.dumps(build_corpus(a.output),indent=2))
