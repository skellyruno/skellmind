"""Frozen new 32-row truth-table probes, same semantic problem for every model."""
import json,random,pathlib
RULES=('If P and Q are both 1, R must be 1','R must equal P XOR Q','P and Q must not both be 1','R must equal P OR Q')
def fixtures():
    rng=random.Random(16087);rows=[];seen=set()
    for rule,description in enumerate(RULES):
        def ok(t):
            p,q,r=(t>>2)&1,(t>>1)&1,t&1
            return (not(p and q) or bool(r),(p^q)==r,not(p and q),(p|q)==r)[rule]
        good=[t for t in range(8) if ok(t)];bad=[t for t in range(8) if not ok(t)]
        for i in range(8):
            t=rng.choices(good,k=32)
            if i%2:t[rng.randrange(32)]=rng.choice(bad)
            key=(rule,tuple(t));assert key not in seen;seen.add(key)
            answer=int(all(ok(v) for v in t));assert answer==(1-i%2)
            prompt='Each three-digit binary row below represents P,Q,R respectively. Rule: '+description+'. Do ALL 32 rows satisfy this rule? Return integer 1 for yes, 0 for no. Rows: '+' '.join(format(v,'03b') for v in t)
            rows.append({'rule':rule,'tokens':t,'prompt':prompt,'answer':answer})
    return rows

def run(port,out):
    from structured_model import structured_chat
    rows=[]
    for r in fixtures():
        try:value=structured_chat(r['prompt'],'integer',port);error=None
        except (ValueError,RuntimeError,KeyError,IndexError,OSError) as exc:value=None;error=str(exc)
        rows.append({**r,'model_answer':value,'error':error,'correct':type(value) is int and value==r['answer']})
    report={'cases':len(rows),'correct':sum(r['correct'] for r in rows),'scope':'fixed length-32 synthetic truth-table challenge, not general intelligence benchmark','rows':rows}
    pathlib.Path(out).write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2));return report
