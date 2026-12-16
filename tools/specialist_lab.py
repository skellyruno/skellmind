"""Task-scoped neural heads: no changes to the general model's parameters or route."""
import argparse
import hashlib
import json
import pathlib
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split

SEED = 5411
DATASET = 'PolyAI/banking77'
REVISION = '0b62e79500b84f0fff5a36a4404028f48fbc8621'


def train_heads(x, y, tr, va, te, out, lexical=None):
    torch.set_num_threads(2)
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    if any(set(a) & set(b) for a,b in ((tr,va),(tr,te),(va,te))):
        raise ValueError('overlapping splits')
    d=x.shape[1]; k=int(y.max())+1
    mean=x[tr].mean(0); scale=np.maximum(x[tr].std(0),.01)
    z=torch.tensor((x-mean)/scale,dtype=torch.float32); labels=torch.tensor(y)
    heads={}; reports={}
    def fit(width):
        torch.manual_seed(SEED+width)
        head=nn.Linear(d,k) if width==0 else nn.Sequential(nn.Linear(d,width),nn.ReLU(),nn.Linear(width,k))
        opt=torch.optim.AdamW(head.parameters(),lr=.003); rng=torch.Generator().manual_seed(SEED)
        for _ in range(240):
            ids=tr[torch.randint(len(tr),(64,),generator=rng).numpy()]
            loss=nn.functional.cross_entropy(head(z[ids]),labels[ids]);opt.zero_grad();loss.backward();opt.step()
        return head.eval()
    def predict(head,ids):
        with torch.no_grad():return head(z[ids]).argmax(1).numpy()
    for width in (0,16,32):
        heads[width]=fit(width); reports[width]=int((predict(heads[width],va)==y[va]).sum())
    # Second generation uses only validation results, not the test set.
    first=max(reports,key=lambda w:(reports[w],-w)); second=64 if first==32 else 8
    heads[second]=fit(second);reports[second]=int((predict(heads[second],va)==y[va]).sum())
    chosen=max(reports,key=lambda w:(reports[w],-w));model=heads[chosen]
    base=predict(heads[0],te);candidate=predict(model,te);truth=y[te]
    result={'validation_cases':len(va),'validation_correct':reports,'selected_width':chosen,'test_cases':len(te),'linear_correct':int((base==truth).sum()),'selected_correct':int((candidate==truth).sum()),'regressions_vs_linear':int(((base==truth)&(candidate!=truth)).sum()),'promoted':False}
    if lexical is not None:
        result['lexical_validation_correct']=int((lexical[0]==y[va]).sum());result['lexical_test_correct']=int((lexical[1]==truth).sum())
    result['eligible_for_review']=result['selected_correct']>max(result['linear_correct'],result.get('lexical_test_correct',0)) and result['regressions_vs_linear']==0
    # Fold train-only standardization into first affine projection for native inference.
    first=model if chosen==0 else model[0]; w=first.weight.detach().numpy().astype(np.float64);b=first.bias.detach().numpy().astype(np.float64)
    w=w/scale;b=b-w@mean
    w2=model[2].weight.detach().numpy().astype(np.float64) if chosen else np.empty(0);b2=model[2].bias.detach().numpy().astype(np.float64) if chosen else np.empty(0)
    raw=x[te];scores=raw@w.T+b
    if chosen:scores=np.maximum(scores,0)@w2.T+b2
    assert np.array_equal(scores.argmax(1),candidate)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'specialist.weights').open('w') as f:
        f.write(f'1 {d} {chosen} {k}\n')
        for a in (w,b,w2,b2):f.write(' '.join(format(v,'.17g') for v in a.ravel())+'\n')
    with (out/'specialist.fixture').open('w') as f:
        f.write(f'{len(raw)}\n')
        for a,b in zip(raw,scores):f.write(' '.join(format(v,'.17g') for v in np.concatenate((a,b)))+'\n')
    (out/'specialist.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));return result


def local(out):
    from sklearn.datasets import load_digits
    ds=load_digits();ids=np.arange(len(ds.target));tr,rest=train_test_split(ids,test_size=.4,stratify=ds.target,random_state=SEED);va,te=train_test_split(rest,test_size=.5,stratify=ds.target[rest],random_state=SEED+1)
    train_heads(ds.data/16,ds.target,tr,va,te,out)


def pretrained(out):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from open_adaptation import MODEL, REVISION as MODEL_REVISION
    torch.set_num_threads(2)
    # Fixed eight-class subset; cap compute, remove exact normalized overlap.
    def load(split):
        path=hf_hub_download(DATASET,f'data/{split}-00000-of-00001.parquet',repo_type='dataset',revision=REVISION)
        table=pq.read_table(path,columns=['text','label']).to_pydict()
        return [(t,int(y)) for t,y in zip(table['text'],table['label']) if 0<=int(y)<8]
    rng=np.random.default_rng(SEED); seen=set()
    def select(rows,cap):
        result=[];counts={}
        for i in rng.permutation(len(rows)):
            t,y=rows[i];key=' '.join(t.casefold().split())
            if key in seen or counts.get(y,0)>=cap:continue
            seen.add(key);counts[y]=counts.get(y,0)+1;result.append((t,y))
        return result
    training=select(load('train'),80);test=select(load('test'),40)
    tr,va=train_test_split(np.arange(len(training)),test_size=.25,stratify=[y for _,y in training],random_state=SEED)
    rows=training+test;te=np.arange(len(training),len(rows));texts=[t for t,_ in rows];y=np.array([y for _,y in rows])
    assert len(set(y[tr]))==len(set(y[va]))==len(set(y[te]))==8
    vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True);v=vectorizer.fit_transform([texts[i] for i in tr]);lr=LogisticRegression(max_iter=500).fit(v,y[tr])
    lexical=tuple(lr.predict(vectorizer.transform([texts[i] for i in ids])) for ids in (va,te))
    tok=AutoTokenizer.from_pretrained(MODEL,revision=MODEL_REVISION,trust_remote_code=False);tok.pad_token=tok.eos_token;tok.padding_side='right'
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=MODEL_REVISION,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    def snapshot():
        h=hashlib.sha256()
        for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    before=snapshot();features=[]
    with torch.no_grad():
        for i in range(0,len(texts),16):
            batch=tok(texts[i:i+16],padding=True,truncation=True,max_length=96,return_tensors='pt');h=model.model(**batch).last_hidden_state
            features.append(h[torch.arange(len(h)),batch['attention_mask'].sum(1)-1].numpy())
    result=train_heads(np.concatenate(features),y,tr,va,te,out,lexical)
    assert snapshot()==before and all(p.grad is None for p in model.parameters())
    result.update({'dataset':DATASET,'dataset_revision':REVISION,'dataset_license':'CC-BY-4.0','model':MODEL,'model_revision':MODEL_REVISION,'frozen_model_sha256':before,'base_parameters_unchanged':True,'train_cases':len(tr),'task_scope':'explicit eight-class intent classification only','attribution':'Casanueva et al. (2020), Efficient Intent Detection with Dual Sentence Encoders, https://arxiv.org/abs/2003.04807'})
    (out/'specialist.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pretrained',action='store_true');p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();pretrained(a.out) if a.pretrained else local(a.out)
