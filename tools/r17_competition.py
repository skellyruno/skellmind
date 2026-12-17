"""Fresh matched semantic probes for existing pinned 0.6B/1.7B live model arms."""
import json, random, pathlib
from logic_challenges import RULES
from continual_scheduler import exact

def fixtures():
    rng=random.Random(17199);rows=[]
    for r,description in enumerate(RULES):
        good=[t for t in range(8) if exact(r,[t])];bad=[t for t in range(8) if not exact(r,[t])]
        for n in (16,32,64):
            for i in range(4):
                t=rng.choices(good,k=n)
                if i%2:t[rng.randrange(n)]=rng.choice(bad)
                prompt=f'Each binary triple is P,Q,R in that order. Rule: {description}. Do ALL {n} rows satisfy the rule? Return integer 1 for yes, 0 for no. Rows: '+' '.join(format(v,'03b') for v in t)
                rows.append({'rule':r,'length':n,'tokens':t,'prompt':prompt,'answer':exact(r,t)})
    assert len({(r['rule'],tuple(r['tokens'])) for r in rows})==48 and sum(r['answer'] for r in rows)==24
    return rows
def run(port,out):
    from structured_model import structured_chat
    rows=[]
    for r in fixtures():
        try:answer=structured_chat(r['prompt'],'integer',port);error=None
        except (ValueError,RuntimeError,KeyError,IndexError,OSError) as e:answer=None;error=str(e)
        rows.append({**r,'model_answer':answer,'correct':type(answer) is int and answer==r['answer'],'error':error})
    result={'cases':len(rows),'correct':sum(r['correct'] for r in rows),'rows':rows,'scope':'Pinned models solve new matched semantic truth-table problems; not a general-intelligence benchmark.'}
    pathlib.Path(out).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}));return result
def compare(a,b):
    aa,bb=a['rows'],b['rows']
    if len(aa)!=48 or len(bb)!=48 or any((x['prompt'],x['answer'])!=(y['prompt'],y['answer']) for x,y in zip(aa,bb)):raise ValueError('mismatched fixture')
    return {'baseline':a['correct'],'candidate':b['correct'],'cases':48,'regressions':sum(x['correct'] and not y['correct'] for x,y in zip(aa,bb)),'promoted':False}
