"""R16: multi-rule transfer, frozen teacher, held-out length shift."""
import argparse,hashlib,json,pathlib,random
import numpy as np
import torch
from torch import nn
from teacher_transformer import LogicTransformer,rows
SEED=16001
RULES=('implication','xor_equivalence','disjoint','or_equivalence')
def token_ok(rule,t):
    p,q,r=(t>>2)&1,(t>>1)&1,t&1
    return (not(p and q) or bool(r),(p^q)==r,not(p and q),(p|q)==r)[rule]
def verify(rule,tokens):
    p,q,r=(sum(((t>>j)&1)<<i for i,t in enumerate(tokens)) for j in (2,1,0))
    return ((p&q&(~r),p^q^r,p&q,(p|q)^r)[rule]&((1<<len(tokens))-1))==0

def make_split(seed,count,lengths,seen):
    rng=random.Random(seed);data=[]
    for rule in range(4):
        good=[i for i in range(8) if token_ok(rule,i)];bad=[i for i in range(8) if not token_ok(rule,i)]
        for length in lengths:
            for index in range(count):
                for _ in range(100000):
                    t=rng.choices(good,k=length);label=index%2==0
                    if not label:
                        for pos in rng.sample(range(length),1 if index%4==1 else rng.randint(1,length)):t[pos]=rng.choice(bad)
                    key=(rule,tuple(t))
                    if key not in seen:break
                else:raise RuntimeError('split capacity')
                seen.add(key);assert label==verify(rule,t);data.append((rule,t,int(label)))
    rng.shuffle(data);return data

class TransferTransformer(nn.Module):
    def __init__(self,pool):
        super().__init__();self.pool=pool;self.embedding=nn.Embedding(8,16);self.rule=nn.Embedding(4,16);self.position=nn.Parameter(torch.zeros(4,16));self.layer=nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True,norm_first=False);self.head=nn.Linear(16,2)
    def forward(self,x,r):
        p=self.position[torch.arange(x.shape[1],device=x.device)%4];y=self.layer(self.embedding(x)+p+self.rule(r)[:,None,:]);return self.head(y.mean(1) if self.pool=='mean' else y.amax(1))
    def transfer(self,teacher):
        self.load_state_dict(teacher.state_dict(),strict=False)
        with torch.no_grad():self.rule.weight.zero_()
def batches(data,size=64):
    for length in sorted({len(t) for _,t,_ in data}):
        rs=[(r,t,y) for r,t,y in data if len(t)==length]
        for i in range(0,len(rs),size):
            b=rs[i:i+size];yield torch.tensor([t for _,t,_ in b]),torch.tensor([r for r,_,_ in b]),torch.tensor([y for _,_,y in b])
def metrics(model,data):
    out={};model.eval()
    with torch.no_grad():
        for x,r,y in batches(data):
            p=model(x,r).argmax(1)
            for j in range(len(y)):
                key=f'{RULES[int(r[j])]}_{x.shape[1]}';m=out.setdefault(key,[0,0]);m[0]+=int(p[j]==y[j]);m[1]+=1
    return {'groups':out,'correct':sum(v[0] for v in out.values()),'cases':sum(v[1] for v in out.values())}
def run(teacher_file,out):
    torch.set_num_threads(2);torch.manual_seed(SEED);teacher=LogicTransformer().eval()
    with np.load(teacher_file,allow_pickle=False) as f:teacher.load_state_dict({k:torch.from_numpy(f[k].copy()) for k in f.files})
    x,y=rows();old_val=[(0,t.tolist(),int(z)) for t,z in zip(x[2048:2560],y[2048:2560])];old_test=[(0,t.tolist(),int(z)) for t,z in zip(x[2560:],y[2560:])]
    seen={(0,tuple(t)) for t in x.tolist()};train=make_split(SEED+1,320,(8,),seen);val=make_split(SEED+2,96,(8,),seen);test=make_split(SEED+3,192,(8,16),seen)
    teacher.requires_grad_(False);models={};reports=[]
    with torch.no_grad():soft=teacher(x[:2048]).softmax(1)
    for name,pool,transfer,rehearsal in [('scratch_max','max',False,True),('transfer_mean','mean',True,True),('transfer_max','max',True,True),('recent_only','max',True,False)]:
        torch.manual_seed(SEED+5);model=TransferTransformer(pool)
        if transfer:model.transfer(teacher)
        opt=torch.optim.AdamW(model.parameters(),lr=.003);best=None;bestscore=(-1,-1);history=[]
        for epoch in range(14):
            model.train();data=train.copy();random.Random(SEED+epoch).shuffle(data)
            for i,(a,r,b) in enumerate(batches(data)):
                loss=nn.functional.cross_entropy(model(a,r),b)
                if rehearsal:
                    ids=torch.tensor(random.Random(SEED+epoch*1000+i).sample(range(2048),64));z=model(x[ids],torch.zeros(64,dtype=torch.long));loss=loss+nn.functional.cross_entropy(z,y[ids])+.5*nn.functional.kl_div(z.log_softmax(1),soft[ids],reduction='batchmean')
                opt.zero_grad();loss.backward();opt.step()
            nv=metrics(model,val)['correct'];ov=metrics(model,old_val)['correct'];history.append([nv,ov]);score=(nv+ov,ov)
            if score>bestscore:bestscore=score;best={k:v.detach().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(best);models[name]=model;reports.append({'name':name,'pool':pool,'transfer':transfer,'rehearsal':rehearsal,'validation_new':metrics(model,val),'validation_retention':metrics(model,old_val),'history':history});print(name,reports[-1]['validation_new']['correct'],reports[-1]['validation_retention']['correct'],flush=True)
    eligible=[r for r in reports[:3] if r['validation_retention']['correct']==len(old_val)];selected=max(eligible or reports[:3],key=lambda r:(r['validation_new']['correct'],r['validation_retention']['correct']))['name']
    for r in reports:r['heldout_new']=metrics(models[r['name']],test);r['heldout_retention']=metrics(models[r['name']],old_test)
    candidate=models[selected].eval();out.mkdir(parents=True,exist_ok=True)
    for name,m in models.items():np.savez(out/(name+'.npz'),**{k:v.detach().numpy() for k,v in m.state_dict().items()})
    restored=TransferTransformer(candidate.pool).eval()
    with np.load(out/(selected+'.npz'),allow_pickle=False) as f:restored.load_state_dict({k:torch.from_numpy(f[k].copy()) for k in f.files})
    with torch.no_grad():
        for a,r,_ in batches(test+old_test):assert torch.equal(candidate(a,r),restored(a,r))
    model=restored.double();state=model.state_dict();order=['embedding.weight','rule.weight','position','layer.self_attn.in_proj_weight','layer.self_attn.in_proj_bias','layer.self_attn.out_proj.weight','layer.self_attn.out_proj.bias','layer.linear1.weight','layer.linear1.bias','layer.linear2.weight','layer.linear2.bias','layer.norm1.weight','layer.norm1.bias','layer.norm2.weight','layer.norm2.bias','head.weight','head.bias']
    with (out/'native.weights').open('w') as f:
        f.write('1 '+str(int(candidate.pool=='max'))+'\n')
        for k in order:f.write(' '.join(format(v,'.17g') for v in state[k].numpy().ravel())+'\n')
    with (out/'native.fixture').open('w') as f:
        f.write(str(len(test)+len(old_test))+'\n')
        with torch.no_grad():
            for a,r,y in batches(test+old_test):
                for t,rule,score in zip(a,r,model(a,r)):f.write(' '.join(map(str,[len(t),int(rule),*t.tolist()]))+' '+' '.join(format(float(v),'.17g') for v in score)+'\n')
    sr=next(r for r in reports if r['name']==selected);report={'teacher_sha256':hashlib.sha256(teacher_file.read_bytes()).hexdigest(),'seed':SEED,'train_cases':len(train),'validation_cases':len(val),'heldout_new_cases':len(test),'old_training_cases':2048,'old_test_cases':len(old_test),'selected':selected,'candidates':reports,'exact_correct':sum(verify(r,t)==bool(y) for r,t,y in test+old_test),'eligible_for_review':sr['heldout_retention']['correct']==len(old_test) and sr['heldout_new']['correct']==len(test),'promoted':False,'scope':'synthetic truth-table rules; train length 8, test lengths 8 and unseen 16; exact verifier retained. Equal optimizer steps, not equal compute: rehearsal adds teacher-supervised examples.'}
    (out/'transfer.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--teacher',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();run(a.teacher,a.out)
