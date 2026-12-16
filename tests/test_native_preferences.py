import hashlib
import pathlib
import random
import statistics
import sys
import time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
from native_preferences import NativePreferences
from preference_lab import fit_python,learn
from test_preference_lab import rows

path=pathlib.Path(sys.argv[1]);backend=NativePreferences(path,hashlib.sha256(path.read_bytes()).hexdigest())
rng=random.Random(13004);err=0.;cases=0
for d in (1,4,16,32):
    for seed in range(4):
        baseline=[rng.random() for _ in range(d)];training=[([rng.uniform(-2,2) for _ in range(d)],rng.randrange(2)) for _ in range(64)]
        for penalty in (.001,.01,.1):
            expected=fit_python(baseline,training,penalty);actual=backend(baseline,training,penalty)
            err=max(err,max(abs(a-b) for a,b in zip(actual,expected)));cases+=d
assert err<1e-10
for seed,truth in ((12010,[.9,.6,.1,.1]),(12020,[.1,.1,.6,.9])):
    args=(['quality','speed','simplicity','novelty'],[.5]*4,rows(seed,'tr',truth),rows(seed+1,'va',truth),rows(seed+2,'te',truth))
    a=learn(*args,consent=True);b=learn(*args,consent=True,backend=backend)
    assert a['holdout']==b['holdout'] and a['eligible_for_review']==b['eligible_for_review']
try:NativePreferences(path,'0'*64)([.5], [([1],1)]*16,.1)
except ValueError:pass
else:raise AssertionError('bad runner hash')
print(f'PASS {cases} native trained weight comparisons; maximum absolute difference {err:.3g}; both profile qualification results match')
if '--bench' in sys.argv:
    d=32;baseline=[.5]*d;training=[([rng.uniform(-2,2) for _ in range(d)],rng.randrange(2)) for _ in range(1024)]
    times=[[],[]]
    for i in range(5):
        for idx in ((0,1) if i%2==0 else (1,0)):
            f=(fit_python,backend)[idx];start=time.perf_counter();out=f(baseline,training,.01);elapsed=time.perf_counter()-start
            if i:times[idx].append(elapsed)
    a,b=map(statistics.median,times);print(f'Python={a:.6f}s native={b:.6f}s ratio={a/b:.2f}x (includes process startup and text transfer)')
