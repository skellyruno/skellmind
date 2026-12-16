"""Offline toy transformer learning from verified formal-logic demonstrations."""
import argparse,json,random,pathlib,hashlib
import numpy as np
import torch
from torch import nn
from academy import verify,solve
SEED=15004
class LogicTransformer(nn.Module):
    def __init__(self):
        super().__init__();self.embedding=nn.Embedding(8,16);self.position=nn.Parameter(torch.zeros(4,16));self.layer=nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True,norm_first=False);self.head=nn.Linear(16,2)
    def forward(self,x):return self.head(self.layer(self.embedding(x)+self.position).mean(1))
def rows():
    data=[]
    for p in range(16):
        for q in range(16):
            for r in range(16):
                task={'method':'logic','args':[p,q,r]};answer=solve(task);assert verify(task,answer)
                tokens=[((p>>i)&1)*4+((q>>i)&1)*2+((r>>i)&1) for i in range(4)]
                data.append((tokens,int(answer)))
    random.Random(SEED).shuffle(data);return torch.tensor([r[0] for r in data]),torch.tensor([r[1] for r in data])
def run(out):
    torch.set_num_threads(2);torch.manual_seed(SEED);x,y=rows();tr=slice(0,2048);va=slice(2048,2560);te=slice(2560,4096)
    model=LogicTransformer();model.eval();opt=torch.optim.AdamW(model.parameters(),lr=.003);gen=torch.Generator().manual_seed(SEED+1)
    def evaluate(s):
        with torch.no_grad():return int((model(x[s]).argmax(1)==y[s]).sum())
    before=evaluate(te);best=-1;beststate=None;history=[]
    for epoch in range(12):
        model.train()
        for idx in torch.randperm(2048,generator=gen).split(64):
            loss=nn.functional.cross_entropy(model(x[idx]),y[idx]);opt.zero_grad();loss.backward();opt.step()
        model.eval();score=evaluate(va);history.append(score)
        if score>best:best=score;beststate={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(beststate);model.eval();after=evaluate(te)
    majority=int(y[tr].float().mean()>=.5);baseline=int((y[te]==majority).sum())
    exact=int(((x[te]!=6).all(1).long()==y[te]).sum())
    out.mkdir(parents=True,exist_ok=True);np.savez(out/'logic-transformer.npz',**{k:v.numpy() for k,v in beststate.items()})
    restored=LogicTransformer().eval()
    with np.load(out/'logic-transformer.npz',allow_pickle=False) as f:restored.load_state_dict({k:torch.from_numpy(f[k].copy()) for k in f.files})
    with torch.no_grad():assert torch.equal(model(x[te]),restored(x[te]))
    report={'seed':SEED,'parameters':sum(p.numel() for p in model.parameters()),'train_cases':2048,'validation_cases':512,'holdout_cases':1536,'untrained_correct':before,'majority_correct':baseline,'trained_correct':after,'exact_verifier_correct':exact,'validation_history':history,'weights_sha256':hashlib.sha256((out/'logic-transformer.npz').read_bytes()).hexdigest(),'promoted':False,'scope':'all 4096 possible two-variable truth-table triples randomly split; symbolic verifier remains authoritative'}
    (out/'teacher-training.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    assert exact==1536 and after>baseline
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);run(p.parse_args().out)
