"""Frozen R13 probes; distinct from R10's 40 prompts. No model answers in schema."""
import json
import random
import time


def fixtures():
    rng=random.Random(13005);rows=[]
    for i in range(16):
        a,b=rng.randrange(101,999),rng.randrange(101,999);op=('+','-','*')[i%3]
        rows.append(('arithmetic',f'What is {a} {op} {b}?','integer',a+b if op=='+' else a-b if op=='-' else a*b))
    for _ in range(16):
        a=rng.randrange(-500,500);d=rng.choice([-19,-13,-11,12,17,23]);rows.append(('sequence',f'What comes next: {a}, {a+d}, {a+2*d}, {a+3*d}?','integer',a+4*d))
    for _ in range(16):
        a,b,c=rng.sample(range(10,100),3);rows.append(('deduction',f'A box holds {a} red balls and {b} blue balls. Add {c} red balls. How many red balls are now in the box?','integer',a+c))
    for q,a in [('What is the chemical symbol for silver?','Ag'),('What is the chemical symbol for sodium?','Na'),('What is the capital of Norway?','Oslo'),('What is the capital of Argentina?','Buenos Aires'),('What is the capital of New Zealand?','Wellington'),('Which planet is famous for its prominent ring system?','Saturn'),('What is the largest ocean on Earth?','Pacific Ocean'),('What is the plural of tooth?','teeth'),('What is the past tense of swim?','swam'),('What is the opposite of empty?','full'),('What gas do plants absorb for photosynthesis?','carbon dioxide'),('What is the main language of Austria?','German'),('What is the smallest prime number?','2'),('What is the freezing point of water in Fahrenheit at standard pressure?','32'),('What is the chemical symbol for potassium?','K'),('What is the capital of Portugal?','Lisbon')]:
        rows.append(('facts',q,'string',a))
    assert len(rows)==64 and len({q for _,q,_,_ in rows})==64
    return rows


def run(port,out):
    from reasoning import exact
    from structured_model import structured_chat
    start=time.monotonic();rows=[]
    def match(value,want):return type(value) is int and value==want if type(want) is int else isinstance(value,str) and value.strip().casefold()==want.casefold()
    for group,prompt,kind,want in fixtures():
        value=None;error=None
        try:value=structured_chat(prompt,kind,port)
        except (ValueError,RuntimeError,KeyError,IndexError,OSError) as exc:error=str(exc)
        solved=exact(prompt) if kind=='integer' else None;hybrid=solved['answer'] if solved else value
        rows.append({'group':group,'prompt':prompt,'kind':kind,'expected':want,'model':value,'error':error,'hybrid':hybrid,'model_match':match(value,want),'hybrid_match':match(hybrid,want)})
    groups={g:{'cases':sum(r['group']==g for r in rows),'raw':sum(r['group']==g and r['model_match'] for r in rows),'hybrid':sum(r['group']==g and r['hybrid_match'] for r in rows)} for g in ('arithmetic','sequence','deduction','facts')}
    report={'cases':len(rows),'raw':sum(r['model_match'] for r in rows),'hybrid':sum(r['hybrid_match'] for r in rows),'groups':groups,'wall_seconds':time.monotonic()-start,'fixtures':rows,'note':'New seeded/authored prompts; not a standardized or pretraining-disjoint dataset.'}
    out.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='fixtures'},indent=2));return report


def compare(base,candidate):
    if len(base['fixtures'])!=64 or len(candidate['fixtures'])!=64:raise ValueError('fixture count')
    pairs=list(zip(base['fixtures'],candidate['fixtures']))
    if any((a['group'],a['prompt'],a['kind'],a['expected'])!=(b['group'],b['prompt'],b['kind'],b['expected']) for a,b in pairs):raise ValueError('fixture mismatch')
    return {'baseline_raw':base['raw'],'candidate_raw':candidate['raw'],'baseline_hybrid':base['hybrid'],'candidate_hybrid':candidate['hybrid'],'raw_regressions':sum(a['model_match'] and not b['model_match'] for a,b in pairs),'hybrid_regressions':sum(a['hybrid_match'] and not b['hybrid_match'] for a,b in pairs),'baseline_seconds':base['wall_seconds'],'candidate_seconds':candidate['wall_seconds'],'promoted':False}
