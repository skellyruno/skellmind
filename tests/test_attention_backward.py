import pathlib,sys,subprocess
import numpy as np
import torch

def run(exe):
    rng=np.random.default_rng(15005);torch.set_num_threads(2);count=0;error=0.
    for n in (1,2,7,16,32,64):
        for d in (1,3,8,16,32):
            arr=[rng.normal(size=(n,d)) for _ in range(4)]
            payload=f'{n} {d}\n'+' '.join(format(x,'.17g') for a in arr for x in a.ravel())
            result=subprocess.check_output([str(exe)],input=payload,text=True,timeout=5)
            actual=np.fromstring(result,sep=' ').reshape(4,n,d)
            q,k,v=[torch.tensor(a,requires_grad=True,dtype=torch.float64) for a in arr[:3]];g=torch.tensor(arr[3],dtype=torch.float64)
            score=q@k.T/(d**.5);score=score.masked_fill(torch.triu(torch.ones(n,n,dtype=torch.bool),1),-torch.inf)
            out=torch.softmax(score,dim=-1)@v;(out*g).sum().backward()
            expected=np.stack([a.detach().numpy() for a in (out,q.grad,k.grad,v.grad)])
            error=max(error,float(np.max(np.abs(actual-expected))));count+=actual.size
            np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-11)
    for bad in ('0 1','129 1','1 1 nan 0 0 0','1 1 1 2 3 4 5'):
        assert subprocess.run([str(exe)],input=bad,text=True,capture_output=True,timeout=5).returncode!=0
    print(f'PASS {count} forward/backward values against PyTorch autograd; max error {error:.17g}; invalid input rejected')
if __name__=='__main__':run(pathlib.Path(sys.argv[1]).resolve())
