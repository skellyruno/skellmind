"""Independent NumPy reference and finite differences; native process qualification."""
import numpy as np
import pathlib
import subprocess
import sys
import time
rng=np.random.default_rng(14003)
exe=pathlib.Path(sys.argv[1]).resolve()

def native(x,y,w,h,steps,lr):
    n,d=x.shape;k=y.shape[1];data=f'{d} {h} {k} {n} {steps} {lr}\n'+' '.join(format(float(v),'.17g') for v in np.concatenate([w,x.ravel(),y.ravel()]))+'\n'
    result=subprocess.check_output([str(exe)],input=data,text=True,timeout=15).splitlines()
    return float(result[0]),np.fromstring(result[1],sep=' '),np.fromstring(result[2],sep=' ')

def forward(x,w,h,k):
    d=x.shape[1];a=w[:h*(d+1)].reshape(h,d+1);b=w[h*(d+1):].reshape(k,h+1)
    z=np.tanh(x@a[:,:d].T+a[:,d]);return z@b[:,:h].T+b[:,h],z,b

def gradient(x,y,w,h):
    o,z,b=forward(x,w,h,y.shape[1]);e=o-y;delta=(e@b[:,:h])*(1-z*z)
    g=np.concatenate([np.column_stack([delta.T@x,delta.sum(0)]).ravel(),np.column_stack([e.T@z,e.sum(0)]).ravel()])/len(x)
    return float(.5*np.sum(e*e)/len(x)),g

checks=0;maxerr=0
for d,h,k,n in [(2,3,1,7),(5,7,3,19),(9,13,4,37)]:
    x=rng.uniform(-1,1,(n,d));y=rng.uniform(-1,1,(n,k));w=rng.uniform(-.3,.3,h*(d+1)+k*(h+1))
    loss,got,g=native(x,y,w,h,0,.05);want,ref=gradient(x,y,w,h)
    assert abs(loss-want)<1e-12 and np.max(abs(g-ref))<1e-12
    for j in range(len(w)):
        a=w.copy();b=w.copy();a[j]+=1e-5;b[j]-=1e-5
        assert abs((gradient(x,y,a,h)[0]-gradient(x,y,b,h)[0])/2e-5-g[j])<1e-8;checks+=1
    refw=w.copy()
    for _ in range(100):refw-=.05*gradient(x,y,refw,h)[1]
    _,got,_=native(x,y,w,h,100,.05);maxerr=max(maxerr,float(np.max(abs(got-refw))));assert np.max(abs(got-refw))<1e-11
    checks+=len(w)
# Train on XOR quadrants with disjoint held-out samples and margin.
def xor(n):
    x=rng.uniform(.2,1,(n,2))*rng.choice([-1,1],(n,2));return x,np.where(x[:,0]*x[:,1]>0,1.,-1.)[:,None]
x,y=xor(256);v,t=xor(512);h=8;w=rng.uniform(-.5,.5,h*3+9)
initial=gradient(x,y,w,h)[0];loss,trained,_=native(x,y,w,h,800,.1)
score=int(np.sum((forward(v,trained,h,1)[0]>0)==(t>0)));assert loss<initial and score>=500
# Fair linear least-squares comparator on the same training examples.
linear=np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]),y,rcond=None)[0];baseline=int(np.sum((np.column_stack([v,np.ones(len(v))])@linear>0)==(t>0)))
assert subprocess.run([str(exe)],input='999999 1 1 1 1 .01\n',text=True,capture_output=True).returncode!=0
print(f'PASS {checks} gradient and trained-weight comparisons, max weight error {maxerr:.3g}; XOR holdout {score}/512 vs linear {baseline}/512, loss {initial:.6f} -> {loss:.6f}')
