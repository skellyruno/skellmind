"""R17: bounded counterexample-guided expression synthesis from observations.

The solver has no access to a target implementation. A separate fixture harness
supplies finite observation sets; certificates do not assert unbounded truth.
"""
import argparse, itertools, json, random, time
from fractions import Fraction
from pathlib import Path

TERMS=('x','y',0,1,2,3,5)
OPS=('+','-','*','min','max','mod')
COMMUTATIVE={'+','*','min','max'}
MAX_VALUE=10**12
def operation(op,a,b):
    if op=='+':return a+b
    if op=='-':return a-b
    if op=='*':return a*b
    if op=='min':return min(a,b)
    if op=='max':return max(a,b)
    if op=='mod':return a%b if b else None
    raise ValueError('unknown operation')
def evaluate(expr,x,y,depth=0):
    if depth>6:raise ValueError('expression depth')
    if type(expr) is int and expr in TERMS:return expr
    if expr=='x':return x
    if expr=='y':return y
    if not isinstance(expr,(tuple,list)) or len(expr)!=3 or expr[0] not in OPS:raise ValueError('expression schema')
    a,b=evaluate(expr[1],x,y,depth+1),evaluate(expr[2],x,y,depth+1)
    if a is None or b is None:return None
    result=operation(expr[0],a,b)
    return result if result is not None and abs(result)<=MAX_VALUE else None
def normalize_rows(rows):
    if not isinstance(rows,list) or not 1<=len(rows)<=2000:raise ValueError('observation count')
    if any(not isinstance(r,(list,tuple)) or len(r)!=3 or any(type(i) is not int for i in r) or abs(r[0])>1000 or abs(r[1])>1000 or abs(r[2])>MAX_VALUE for r in rows):raise ValueError('observation bounds')
    if len({(x,y) for x,y,z in rows})!=len(rows):raise ValueError('duplicate observations')
    return [tuple(r) for r in rows]
def synthesize(rows,budget=200000,max_nodes=7):
    rows=normalize_rows(rows)
    if len(rows)>80 or type(budget) is not int or not 7<=budget<=200000 or max_nodes not in (1,3,5,7):raise ValueError('search resource bounds')
    target=tuple(z for _,_,z in rows);seen=set();levels={};attempts=0
    def offer(expr,signature,level):
        nonlocal attempts
        attempts+=1
        if signature in seen:return False
        seen.add(signature);levels.setdefault(level,[]).append((expr,signature))
        return signature==target
    for t in TERMS:
        if offer(t,tuple(evaluate(t,x,y) for x,y,_ in rows),1):return t,attempts
    for size in range(3,max_nodes+1,2):
        for leftsize in range(1,size-1,2):
            rightsize=size-1-leftsize
            for a,sa in levels.get(leftsize,()):
                for b,sb in levels.get(rightsize,()):
                    for op in OPS:
                        if attempts>=budget:return None,attempts
                        if op in COMMUTATIVE and (leftsize>rightsize or (leftsize==rightsize and repr(a)>repr(b))):continue
                        values=[]
                        for x,y in zip(sa,sb):
                            z=operation(op,x,y) if x is not None and y is not None else None
                            values.append(z if z is not None and abs(z)<=MAX_VALUE else None)
                        expr=(op,a,b)
                        if offer(expr,tuple(values),size):return expr,attempts
    return None,attempts
def cegis(train,challenge,budget=600000,max_rounds=10):
    train,challenge=normalize_rows(train),normalize_rows(challenge)
    if len(train)>64 or type(max_rounds) is not int or not 1<=max_rounds<=10 or type(budget) is not int or not 7<=budget<=600000:raise ValueError('refinement bounds')
    if {(x,y) for x,y,_ in train}&{(x,y) for x,y,_ in challenge}:raise ValueError('training/challenge overlap')
    history=[];used=0;working=train.copy();remaining=challenge.copy()
    for _ in range(max_rounds):
        expr,tries=synthesize(working,min(200000,budget-used));used+=tries
        if expr is None:
            history.append({'candidate':None,'attempts':tries,'counterexample':None});break
        counter=next((r for r in remaining if evaluate(expr,*r[:2])!=r[2]),None)
        history.append({'candidate':expr,'attempts':tries,'counterexample':counter})
        if counter is None:return {'expression':expr,'history':history,'evaluations':used,'qualified':True}
        working.append(counter);remaining.remove(counter)
        if budget-used<7:break
    return {'expression':None,'history':history,'evaluations':used,'qualified':False}
def polynomial_fit(rows,degree):
    """Exact Gaussian elimination for a polynomial baseline, trained on initial samples."""
    terms=[(i,j) for i in range(degree+1) for j in range(degree+1-i)]
    a=[[Fraction(x**i*y**j) for i,j in terms]+[Fraction(z)] for x,y,z in rows]
    pivot=0;pivots=[]
    for col in range(len(terms)):
        k=next((k for k in range(pivot,len(a)) if a[k][col]),None)
        if k is None:continue
        a[pivot],a[k]=a[k],a[pivot];v=a[pivot][col];a[pivot]=[x/v for x in a[pivot]]
        for i in range(len(a)):
            if i!=pivot:
                v=a[i][col];a[i]=[x-v*y for x,y in zip(a[i],a[pivot])]
        pivots.append(col);pivot+=1
    if any(not any(row[:-1]) and row[-1] for row in a):return None
    coef=[Fraction(0)]*len(terms)
    for j,k in enumerate(pivots):coef[k]=a[j][-1]
    return lambda x,y:sum(c*x**i*y**j for c,(i,j) in zip(coef,terms))
def baseline(train,validation):
    for degree in range(3):
        f=polynomial_fit(train,degree)
        if f is not None and all(f(x,y)==z for x,y,z in validation):return f,degree
    return None,None
def fixtures():
    # Independent target implementations and domain choices; none passed to synthesis.
    # Holdout includes extrapolation beyond the finite qualification grid.
    return [
        ('arithmetic','square_difference',lambda x,y:x*x-y*y),
        ('arithmetic','bilinear_shift',lambda x,y:(x+1)*(y-2)),
        ('modular','modular_product',lambda x,y:(x*y)%5),
        ('modular','cyclic_sum',lambda x,y:(x+y)%3),
        ('lattice','distance',lambda x,y:abs(x-y)),
        ('lattice','saturating_sum',lambda x,y:min(5,x+y)),
        ('science_synthetic','force_like',lambda x,y:x*y),
        ('science_synthetic','kinetic_proxy',lambda x,y:x*y*y),
        ('science_synthetic','offset_response',lambda x,y:2*x+y),
        ('science_synthetic','noisy_response',lambda x,y:2*x+y+((x*19+y*13)%3-1)),
    ]
def experiment(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);report=[]
    for i,(domain,name,target) in enumerate(fixtures()):
        rng=random.Random(17071+i)
        points=list(itertools.product(range(-3,5),repeat=2));rng.shuffle(points)
        # Initial observations deliberately sparse; counterexamples expand them.
        train=[(x,y,target(x,y)) for x,y in points[:5]]
        challenge=[(x,y,target(x,y)) for x,y in points[5:]]
        test=[(x,y,target(x,y)) for x,y in itertools.product(range(-9,10),repeat=2) if (x,y) not in points]
        start=time.monotonic();result=cegis(train,challenge);elapsed=time.monotonic()-start
        expr=result['expression'];f,d=baseline(train,challenge)
        held=sum(evaluate(expr,x,y)==z for x,y,z in test) if expr is not None else 0
        # Avoid overclaim: test may reject a candidate that fits all qualification observations.
        r={'domain':domain,'name':name,'seed':17071+i,'train':train,'qualification':challenge,'holdout':test,**result,'heldout_correct':held,'heldout_cases':len(test),'polynomial_degree':d,'polynomial_correct':sum(f(x,y)==z for x,y,z in test) if f else 0,'elapsed_seconds':elapsed}
        r['qualified_for_academy']=bool(result['qualified'] and held==len(test));report.append(r)
        print(name,'expression',expr,'counterexamples',sum(x['counterexample'] is not None for x in result['history']),'holdout',held,'/',len(test),flush=True)
    payload={'schema':'r17_observation_discovery_v1','scope':'Exact synthetic observations; finite agreement, not a proof of causality or universal identity. Generic grammar fixed before execution.','experiments':report}
    (out/'discovery.json').write_text(json.dumps(payload,indent=2,allow_nan=False));return payload
def analyze_observations(path,out):
    """Research on user-supplied bounded integer observations; no teacher or code execution."""
    path=Path(path);out=Path(out)
    if path.stat().st_size>256*1024:raise ValueError('observation file capacity')
    data=json.loads(path.read_text())
    if not isinstance(data,dict) or set(data)!={'train','qualification','holdout'}:raise ValueError('observation schema')
    train,qual,hold=[normalize_rows(data[k]) for k in ('train','qualification','holdout')]
    if len({(x,y) for split in (train,qual,hold) for x,y,_ in split})!=sum(map(len,(train,qual,hold))):raise ValueError('split overlap')
    result=cegis(train,qual);expr=result['expression'];f,d=baseline(train,qual)
    correct=sum(evaluate(expr,x,y)==z for x,y,z in hold) if expr is not None else 0
    report={'schema':'r17_external_observations_v1',**result,'holdout_correct':correct,'holdout_cases':len(hold),'polynomial_degree':d,'polynomial_correct':sum(f(x,y)==z for x,y,z in hold) if f else 0,'promoted':False,'scope':'Finite supplied observations only; no causal or universal claims, no automatic Academy import.'}
    out.mkdir(parents=True,exist_ok=True);(out/'external-observation-report.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--observations');a=p.parse_args()
    if a.observations:print(json.dumps(analyze_observations(a.observations,a.out),indent=2))
    else:experiment(a.out)
