"""Bounded perception research: public handwritten digits and synthetic audio tones."""
import copy
import json
import pathlib
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn


def fit_select(x, y, splits, seed):
    tr, va, te = splits
    x = torch.tensor(x, dtype=torch.float32); y = torch.tensor(y, dtype=torch.long)
    mean = x[tr].mean(0); scale = x[tr].std(0).clamp_min(.01)
    x = (x-mean)/scale
    classes = int(y.max())+1
    def score(model, ids):
        with torch.no_grad():
            return int((model(x[ids]).argmax(1)==y[ids]).sum())
    models = {}; validation = {}; params = {}
    for width in (0, 32, 64):
        torch.manual_seed(seed)
        model = nn.Linear(x.shape[1],classes) if width==0 else nn.Sequential(nn.Linear(x.shape[1],width),nn.ReLU(),nn.Linear(width,classes))
        opt = torch.optim.AdamW(model.parameters(),lr=.01)
        gen = torch.Generator().manual_seed(seed+1)
        for _ in range(240):
            idx=tr[torch.randint(len(tr),(64,),generator=gen).numpy()]
            loss=nn.functional.cross_entropy(model(x[idx]),y[idx]);opt.zero_grad();loss.backward();opt.step()
        models[width]=model;validation[width]=score(model,va);params[width]=sum(p.numel() for p in model.parameters())
    selected=max(validation,key=lambda k:(validation[k],-params[k]))
    baseline=score(models[0],te);candidate=score(models[selected],te)
    return {'validation_correct':validation,'validation_cases':len(va),'selected_width':selected,'parameters':params,'test_cases':len(te),'baseline_correct':baseline,'selected_correct':candidate,'promoted':False}


def run(out):
    torch.set_num_threads(2)
    digits=load_digits();ids=np.arange(len(digits.target));tr,remain=train_test_split(ids,test_size=.4,random_state=5102,stratify=digits.target);va,te=train_test_split(remain,test_size=.5,random_state=5103,stratify=digits.target[remain])
    vision=fit_select(digits.data/16,digits.target,(tr,va,te),5104)
    # Separate frequency ranges, phases, and random seeds for each split.
    audio=[];labels=[];splits=[]
    for seed,n,shift in [(5105,512,0),(5106,160,7),(5107,192,-7)]:
        rng=np.random.default_rng(seed);start=len(audio)
        for i in range(n):
            label=i%4;freq=180+label*240+shift+rng.uniform(-18,18);t=np.arange(1024)/8000
            signal=rng.uniform(.2,1)*np.sin(2*np.pi*freq*t+rng.uniform(0,6.28))+rng.normal(0,.12,len(t))
            fft=np.abs(np.fft.rfft(signal*np.hanning(len(t))))[:160]
            audio.append(np.log1p(fft));labels.append(label)
        splits.append(np.arange(start,len(audio)))
    ears=fit_select(np.asarray(audio),np.asarray(labels),splits,5108)
    report={'vision':vision,'ears':ears,'vision_dataset':'sklearn load_digits (8x8 handwritten digits)','ears_dataset':'four synthetic frequency bands, held-out seeds and offsets','training_steps_each':240,'torch':torch.__version__}
    out.mkdir(parents=True,exist_ok=True);(out/'perception.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    assert vision['selected_correct']/vision['test_cases']>.85 and ears['selected_correct']/ears['test_cases']>.9

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('perception-evidence'));run(p.parse_args().out)
