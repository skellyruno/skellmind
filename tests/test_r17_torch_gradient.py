"""Independent PyTorch FP64 autograd parity (runs in existing CPU Academy CI)."""
import pathlib,subprocess,sys,tempfile
import torch
from torch import nn
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from continual_scheduler import datafile,exact
ORDER=['embedding.weight','rule.weight','position','layer.self_attn.in_proj_weight','layer.self_attn.in_proj_bias','layer.self_attn.out_proj.weight','layer.self_attn.out_proj.bias','layer.linear1.weight','layer.linear1.bias','layer.linear2.weight','layer.linear2.bias','layer.norm1.weight','layer.norm1.bias','layer.norm2.weight','layer.norm2.bias','head.weight','head.bias']
class Model(nn.Module):
    def __init__(self,heads,pool):
        super().__init__();self.pool=pool;self.embedding=nn.Embedding(8,16);self.rule=nn.Embedding(4,16);self.position=nn.Parameter(torch.zeros(4,16));self.layer=nn.TransformerEncoderLayer(16,heads,32,dropout=0,batch_first=True,norm_first=False);self.head=nn.Linear(16,2)
    def forward(self,t,r):
        x=self.layer(self.embedding(t)+self.rule(r)[:,None,:]+self.position[torch.arange(t.shape[1])%4])
        return self.head(x.amax(1) if self.pool else x.mean(1))
def run(binary):
    torch.set_num_threads(1);worst=0.;n=0
    with tempfile.TemporaryDirectory() as td:
        td=pathlib.Path(td)
        rows=[(r,t,exact(r,t)) for r,t in enumerate(([0,6,1,4,3],[7,1,2,5,0],[3,4,6,7,2],[5,2,1,0,7]))];ds=datafile(td/'data',rows)
        for heads in (1,2,4):
            for pool in (0,1):
                w=td/'weights';subprocess.run([binary,'init',str(heads),str(pool),'17001',str(w)],check=True)
                lines=w.read_text().splitlines()[1:];m=Model(heads,pool).double();state=m.state_dict()
                for k,line in zip(ORDER,lines):state[k]=torch.tensor([float(v) for v in line.split()],dtype=torch.float64).reshape(state[k].shape)
                m.load_state_dict(state);loss=nn.functional.cross_entropy(m(torch.tensor([t for r,t,y in rows]),torch.tensor([r for r,t,y in rows])),torch.tensor([y for r,t,y in rows]),reduction='sum');loss.backward()
                got=subprocess.check_output([binary,'gradient',str(w),str(ds)],text=True).splitlines();assert abs(float(got[0])-loss.item())<1e-10
                grads=dict(m.named_parameters())
                for k,line in zip(ORDER,got[1:]):
                    native=torch.tensor([float(v) for v in line.split()],dtype=torch.float64);ref=grads[k].grad.flatten();assert native.shape==ref.shape
                    worst=max(worst,(native-ref).abs().max().item());n+=native.numel()
    print('PASS PyTorch independent all-parameter gradient parity',n,'max absolute error',worst);assert worst<1e-10
if __name__=='__main__':run(sys.argv[1])
