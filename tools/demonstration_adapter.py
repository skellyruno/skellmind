"""Task-scoped in-transformer low-rank adaptation on verified correction demonstrations.
Only generated public research fixtures in CI; private workspaces are never read.
"""
import argparse
import hashlib
import json
import pathlib
import random
import torch
from torch import nn
from studio import correction

SEED=14004

class LowRank(nn.Module):
    def __init__(self, base, rank=4):
        super().__init__();self.base=base.requires_grad_(False)
        self.down=nn.Linear(base.in_features,rank,bias=False);self.up=nn.Linear(rank,base.out_features,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):return self.base(x)+self.up(self.down(x))


def fixtures(seed,low,high,n):
    rng=random.Random(seed);rows=[];seen=set()
    while len(rows)<n:
        a,b=rng.randint(low,high),rng.randint(low,high);op=rng.choice(['+','-','times'])
        if (a,op,b) in seen:continue
        seen.add((a,op,b));want=a+b if op=='+' else a-b if op=='-' else a*b
        correct=len(rows)%2==0;answer=want if correct else want+rng.choice([-3,-2,-1,1,2,3])
        text=f'Correction: {a} {op} {b} = {answer}';r=correction(text)
        assert r['verified']==correct
        rows.append((text+'\nIs the correction true? A=yes, B=no. Answer:',0 if correct else 1))
    return rows


def self_test():
    torch.manual_seed(SEED);torch.set_num_threads(2)
    base=nn.Linear(8,4);before=[p.detach().clone() for p in base.parameters()];adapter=LowRank(base,2)
    x=torch.randn(32,8);target=torch.randn(32,4);opt=torch.optim.AdamW([*adapter.down.parameters(),*adapter.up.parameters()],lr=.03)
    initial=nn.functional.mse_loss(adapter(x),target).item()
    for _ in range(40):
        loss=nn.functional.mse_loss(adapter(x),target);opt.zero_grad();loss.backward();opt.step()
    assert nn.functional.mse_loss(adapter(x),target).item()<initial
    assert all(torch.equal(a,b) and b.grad is None for a,b in zip(before,base.parameters()))
    sets=[fixtures(SEED+i,2+i*20,19+i*20,32) for i in range(3)];assert len({t for rows in sets for t,_ in rows})==96
    print('PASS low-rank projection gradients, unchanged frozen weights and 96 verified labeled demonstrations')


def run(out, snapshot=None):
    import numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from open_adaptation import MODEL, REVISION
    torch.manual_seed(SEED);torch.set_num_threads(2)
    if snapshot is not None:
        from offline_snapshot import verify
        location=verify(snapshot); options={'local_files_only':True,'trust_remote_code':False}
    else:
        location=MODEL; options={'revision':REVISION,'trust_remote_code':False}
    tok=AutoTokenizer.from_pretrained(location,**options);tok.pad_token=tok.eos_token;tok.padding_side='right'
    model=AutoModelForCausalLM.from_pretrained(location,**options,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    parent=model.model.layers[-1].self_attn;original=parent.v_proj
    labels=[tok.encode(' A',add_special_tokens=False),tok.encode(' B',add_special_tokens=False)]
    if any(len(t)!=1 for t in labels):raise RuntimeError('label tokenizer mismatch')
    labels=[t[0] for t in labels]
    train,validation,holdout=[fixtures(SEED+i,2+i*20,19+i*20,n) for i,n in enumerate((96,32,48))]
    def batch(rows):
        b=tok([t for t,_ in rows],padding=True,return_tensors='pt');return b,torch.tensor([y for _,y in rows])
    def logits(b):
        # Only final hidden projection and two label logits used for loss.
        h=model.model(**b,use_cache=False).last_hidden_state
        last=h[torch.arange(len(h)),b['attention_mask'].sum(1)-1]
        return nn.functional.linear(last,model.get_output_embeddings().weight[labels])
    def predict(rows):
        with torch.no_grad():return torch.cat([logits(batch(rows[i:i+8])[0]).argmax(1) for i in range(0,len(rows),8)]).tolist()
    def snapshot():
        h=hashlib.sha256()
        for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    before=snapshot();baseline_v=predict(validation);baseline_t=predict(holdout)
    report={'model':MODEL,'revision':REVISION,'seed':SEED,'train_cases':len(train),'validation_cases':len(validation),'holdout_cases':len(holdout),'baseline_validation_correct':sum(a==b for a,(_,b) in zip(baseline_v,validation)),'baseline_holdout_correct':sum(a==b for a,(_,b) in zip(baseline_t,holdout)),'candidates':[],'selected':None,'promoted':False}
    out.mkdir(parents=True,exist_ok=True);states=[]
    for rank in (2,4):
        torch.manual_seed(SEED+rank);adapter=LowRank(original,rank);parent.v_proj=adapter
        opt=torch.optim.AdamW([*adapter.down.parameters(),*adapter.up.parameters()],lr=.003)
        rng=random.Random(SEED)
        for _ in range(32):
            b,y=batch(rng.sample(train,8));loss=nn.functional.cross_entropy(logits(b),y);opt.zero_grad();loss.backward();opt.step()
        pred=predict(validation);correct=sum(a==b for a,(_,b) in zip(pred,validation));regressions=sum(a==y and b!=y for a,b,(_,y) in zip(baseline_v,pred,validation))
        report['candidates'].append({'rank':rank,'validation_correct':correct,'regressions':regressions})
        state={'down':adapter.down.weight.detach().numpy().copy(),'up':adapter.up.weight.detach().numpy().copy()};states.append(state);np.savez(out/f'projection-rank{rank}.npz',**state)
        parent.v_proj=original
    eligible=[i for i,r in enumerate(report['candidates']) if not r['regressions'] and r['validation_correct']>report['baseline_validation_correct']]
    if eligible:
        i=max(eligible,key=lambda j:report['candidates'][j]['validation_correct']);rank=report['candidates'][i]['rank'];report['selected']=rank
        adapter=LowRank(original,rank)
        with np.load(out/f'projection-rank{rank}.npz',allow_pickle=False) as f:
            with torch.no_grad():adapter.down.weight.copy_(torch.from_numpy(f['down']));adapter.up.weight.copy_(torch.from_numpy(f['up']))
        parent.v_proj=adapter;pred=predict(holdout);parent.v_proj=original
        report['holdout_correct']=sum(a==b for a,(_,b) in zip(pred,holdout));report['holdout_regressions']=sum(a==y and b!=y for a,b,(_,y) in zip(baseline_t,pred,holdout))
    report['base_unchanged']=snapshot()==before and predict(holdout)==baseline_t
    assert report['base_unchanged'] and all(p.grad is None for p in model.parameters())
    report['eligible_for_review']=report['selected'] is not None and report['holdout_correct']>report['baseline_holdout_correct'] and report['holdout_regressions']==0
    (out/'demonstration-adaptation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('research-evidence'));p.add_argument('--offline-snapshot',type=pathlib.Path);a=p.parse_args();self_test() if a.self_test else run(a.out,a.offline_snapshot)
