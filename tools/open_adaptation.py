"""Bounded low-rank adaptation of a frozen pretrained language model's final hidden state."""
import argparse
import json
import pathlib
import numpy as np
import torch
from torch import nn

MODEL='HuggingFaceTB/SmolLM2-135M'
REVISION='4e53f736cbb20a9a0f56b4c4bf378d9f306ff915'
SEED=5220

class ResidualAdapter(nn.Module):
    def __init__(self, width, rank):
        super().__init__();self.down=nn.Linear(width,rank,bias=False);self.up=nn.Linear(rank,width,bias=False);nn.init.zeros_(self.up.weight)
    def forward(self,x):
        return x+self.up(self.down(x))


def fit(x,y,head,rank,steps=80):
    torch.manual_seed(SEED+rank);adapter=ResidualAdapter(x.shape[1],rank)
    opt=torch.optim.AdamW(adapter.parameters(),lr=.003)
    rng=torch.Generator().manual_seed(SEED)
    for _ in range(steps):
        ids=torch.randint(len(x),(8,),generator=rng)
        loss=nn.functional.cross_entropy(head(adapter(x[ids])),y[ids]);opt.zero_grad();loss.backward();opt.step()
    return adapter.eval()


def measure(x,y,head,adapter=None):
    with torch.no_grad():
        logits=head(x if adapter is None else adapter(x));pred=logits.argmax(1)
        return {'correct':int((pred==y).sum()),'cases':len(y),'loss':float(nn.functional.cross_entropy(logits,y)), 'predictions':pred.tolist()}


def self_test():
    torch.manual_seed(SEED);x=torch.randn(64,16);head=nn.Linear(16,8,bias=False).requires_grad_(False);y=(x[:,0]>0).long()
    a=fit(x[:48],y[:48],head,4,40)
    assert all(torch.isfinite(v).all() for v in a.parameters())
    assert measure(x[48:],y[48:],head,a)['cases']==16
    assert all(p.grad is None for p in head.parameters())
    print('PASS low-rank training, finite weights and frozen output projection fixture')


def run(out):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(SEED);torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    tok.pad_token=tok.eos_token;tok.padding_side='right';head=model.get_output_embeddings()
    labels=[tok.encode(' A',add_special_tokens=False),tok.encode(' B',add_special_tokens=False)]
    if any(len(t)!=1 for t in labels):raise RuntimeError('label tokenizer mismatch')
    # Disjoint vocabulary and templates. This is a narrow synthetic sentiment task.
    splits=[('good wonderful pleasant enjoyable excellent delightful lovely superb'.split(),'bad awful terrible dreadful poor unpleasant horrible miserable'.split(),['Review: The experience was {}. Sentiment (A positive, B negative):','Review: I found it {}. Sentiment (A positive, B negative):']),('great fantastic nice impressive'.split(),'lousy disappointing ugly upsetting'.split(),['My opinion is {}. Sentiment (A positive, B negative):']),('amazing brilliant splendid satisfying'.split(),'abysmal atrocious appalling frustrating'.split(),['The customer described it as {}. Sentiment (A positive, B negative):'])]
    def examples(spec):
        pos,neg,templates=spec;return [(t.format(word),labels[label][0]) for label,words in enumerate((pos,neg)) for word in words for t in templates]
    def encode(rows):
        zs=[]
        with torch.no_grad():
            for i in range(0,len(rows),8):
                batch=tok([p for p,_ in rows[i:i+8]],padding=True,return_tensors='pt');h=model.model(**batch).last_hidden_state
                zs.append(h[torch.arange(len(h)),batch['attention_mask'].sum(1)-1].clone())
        return torch.cat(zs),torch.tensor([y for _,y in rows])
    tr,va,te=[encode(examples(s)) for s in splits]
    retention_text=['The sun rises in the','Water freezes at','Two plus two equals','The capital of France is','A cat is an','The sky is usually','A week has seven','The opposite of hot is']
    rx,_=encode([(p,0) for p in retention_text]);base_ret=head(rx).detach().argmax(1)
    base=measure(*va,head);candidates={};reports={}
    for rank in (4,8,16):
        a=fit(*tr,head,rank);candidates[rank]=a;reports[rank]=measure(*va,head,a)
    selected=min(reports,key=lambda r:(-reports[r]['correct'],reports[r]['loss'],r));adapter=candidates[selected]
    baseline_test=measure(*te,head);candidate_test=measure(*te,head,adapter)
    with torch.no_grad():retained=int((head(adapter(rx)).argmax(1)==base_ret).sum())
    regressions=sum(a==y and b!=y for a,b,y in zip(baseline_test['predictions'],candidate_test['predictions'],te[1].tolist()))
    # Preserve all candidates as data, not executable model files. No deployment.
    out.mkdir(parents=True,exist_ok=True)
    for rank,a in candidates.items():np.savez(out/f'adapter-rank{rank}.npz',**{k:v.detach().numpy() for k,v in a.state_dict().items()})
    restored=ResidualAdapter(te[0].shape[1],selected)
    with np.load(out/f'adapter-rank{selected}.npz',allow_pickle=False) as f:restored.load_state_dict({k:torch.from_numpy(f[k].copy()) for k in f.files})
    assert measure(*te,head,restored)==candidate_test
    report={'model':MODEL,'revision':REVISION,'seed':SEED,'train_examples':len(tr[1]),'validation':base,'candidates':reports,'selected_rank':selected,'baseline_test':baseline_test,'candidate_test':candidate_test,'regressions':regressions,'retained_baseline_next_tokens':retained,'retention_cases':len(retention_text),'eligible_for_review':candidate_test['correct']>baseline_test['correct'] and regressions==0 and retained==len(retention_text),'promoted':False,'torch':torch.__version__}
    (out/'adaptation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('adaptation-evidence'));a=p.parse_args();self_test() if a.self_test else run(a.out)
