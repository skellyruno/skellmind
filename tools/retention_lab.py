"""Frozen pretrained backbone, low-rank adaptation with independent retention anchors."""
import argparse
import json
import pathlib
import numpy as np
import torch
from torch import nn
from open_adaptation import MODEL, REVISION, ResidualAdapter, measure

SEED=5310


def fit(x,y,anchors,head,rank,penalty,steps=100):
    torch.manual_seed(SEED+rank);adapter=ResidualAdapter(x.shape[1],rank)
    opt=torch.optim.AdamW(adapter.parameters(),lr=.003);rng=torch.Generator().manual_seed(SEED)
    for _ in range(steps):
        ids=torch.randint(len(x),(8,),generator=rng);idx=torch.randint(len(anchors),(8,),generator=rng)
        logits=head(adapter(x[ids]));a=anchors[idx]
        loss=nn.functional.cross_entropy(logits,y[ids])+penalty*nn.functional.mse_loss(adapter(a),a)
        opt.zero_grad();loss.backward();opt.step()
    return adapter.eval()


def compare(x,y,anchors,head,adapter):
    with torch.no_grad():
        base=head(x);new=head(adapter(x));old=base.argmax(1);pred=new.argmax(1)
        retained=int((head(anchors).argmax(1)==head(adapter(anchors)).argmax(1)).sum())
        return {'baseline_correct':int((old==y).sum()),'correct':int((pred==y).sum()),'cases':len(y),'regressions':int(((old==y)&(pred!=y)).sum()),'retained':retained,'retention_cases':len(anchors),'loss':float(nn.functional.cross_entropy(new,y))}


def self_test():
    torch.manual_seed(SEED);torch.set_num_threads(2);x=torch.randn(100,16);head=nn.Linear(16,8,bias=False).requires_grad_(False);y=(x[:,0]>0).long()
    a=fit(x[:48],y[:48],x[48:64],head,4,10.,steps=40);m=compare(x[64:80],y[64:80],x[80:],head,a)
    assert m['cases']==16 and m['retention_cases']==20 and all(p.grad is None for p in head.parameters())
    print('PASS retention-aware adapter fixture, frozen head and distinct anchor split')


def run(out):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2);tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False);head=model.get_output_embeddings()
    tok.pad_token=tok.eos_token;tok.padding_side='right'
    labels=[tok.encode(' A',add_special_tokens=False),tok.encode(' B',add_special_tokens=False)]
    if any(len(t)!=1 for t in labels):raise RuntimeError('label tokenizer mismatch')
    labels=[t[0] for t in labels]
    words=[('good wonderful pleasant enjoyable excellent delightful lovely superb','bad awful terrible dreadful poor unpleasant horrible miserable'),('great fantastic nice impressive','lousy disappointing ugly upsetting'),('amazing brilliant splendid satisfying charming admirable terrific exceptional','abysmal atrocious appalling frustrating dismal pathetic disastrous unsatisfactory')]
    templates=[['Review: The experience was {}. Sentiment (A positive, B negative):','Review: I found it {}. Sentiment (A positive, B negative):'],['My opinion is {}. Sentiment (A positive, B negative):'],['The customer described it as {}. Sentiment (A positive, B negative):','Their verdict was {}. Sentiment (A positive, B negative):']]
    def rows(i):return [(t.format(word),labels[label]) for label,words_ in enumerate(words[i]) for word in words_.split() for t in templates[i]]
    def encode(rows):
        zs=[]
        with torch.no_grad():
            for i in range(0,len(rows),8):
                batch=tok([p for p,_ in rows[i:i+8]],padding=True,return_tensors='pt');h=model.model(**batch).last_hidden_state;zs.append(h[torch.arange(len(h)),batch['attention_mask'].sum(1)-1].clone())
        return torch.cat(zs),torch.tensor([y for _,y in rows])
    anchor_splits=[['The moon orbits the','Birds have two','Bread is made from','A square has four','The largest ocean is the','Rain falls from','The Earth is a','Winter is usually'],['A dog is an','Ice is frozen','One plus one equals','A triangle has three','A year has twelve','The opposite of dark is','Fish live in','A book contains'],['The sun rises in the','Water freezes at','Two plus two equals','The capital of France is','A cat is an','The sky is usually','A week has seven','The opposite of hot is','A bicycle has two','A minute has sixty','Plants need light and','The color of grass is']]
    tr,va,te=[encode(rows(i)) for i in range(3)];ar,av,at=[encode([(p,0) for p in s])[0] for s in anchor_splits]
    configurations=[(4,0.),(4,1.),(4,10.),(4,100.)];models=[];reports=[]
    # Generate second-generation candidates around the best qualified validation penalty.
    for rank,penalty in configurations:
        a=fit(*tr,ar,head,rank,penalty);models.append(a);reports.append({'rank':rank,'penalty':penalty,**compare(*va,av,head,a)})
    def select():
        eligible=[i for i,r in enumerate(reports) if r['retained']==r['retention_cases'] and not r['regressions'] and r['correct']>r['baseline_correct']]
        return min(eligible,key=lambda i:(-reports[i]['correct'],reports[i]['loss'],reports[i]['rank'])) if eligible else None
    first=select()
    penalty=reports[first]['penalty'] if first is not None else 100.
    for rank in (2,8):
        a=fit(*tr,ar,head,rank,penalty);models.append(a);reports.append({'rank':rank,'penalty':penalty,**compare(*va,av,head,a)})
    selected=select();out.mkdir(parents=True,exist_ok=True)
    for i,a in enumerate(models):np.savez(out/f'retention-{i}.npz',**{k:v.detach().numpy() for k,v in a.state_dict().items()})
    result={'model':MODEL,'revision':REVISION,'seed':SEED,'training_cases':len(tr[1]),'validation_candidates':reports,'selected':selected,'promoted':False,'eligible_for_review':False}
    with torch.no_grad():
        base_logits=head(te[0]);result['baseline_restricted_label_correct']=int((torch.tensor(labels)[base_logits[:,labels].argmax(1)]==te[1]).sum())
    if selected is not None:
        a=models[selected];test=compare(*te,at,head,a);result['holdout']=test;result['eligible_for_review']=test['correct']>test['baseline_correct'] and not test['regressions'] and test['retained']==test['retention_cases']
        restored=ResidualAdapter(te[0].shape[1],reports[selected]['rank'])
        with np.load(out/f'retention-{selected}.npz',allow_pickle=False) as f:restored.load_state_dict({k:torch.from_numpy(f[k].copy()) for k in f.files})
        assert compare(*te,at,head,restored)==test
    else:result['holdout']=None
    (out/'retention.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('research-evidence'));a=p.parse_args();self_test() if a.self_test else run(a.out)
