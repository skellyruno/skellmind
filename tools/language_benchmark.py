"""Frozen, answer-free typed prompts; separate model and exact-route results."""
import json
import random


def fixtures():
    rng=random.Random(5313);rows=[]
    for op in ('+','-','*'):
        for _ in range(6):
            a,b=rng.randint(11,99),rng.randint(11,99)
            want=a+b if op=='+' else a-b if op=='-' else a*b
            rows.append((f'What is {a} {op} {b}?','integer',want))
    for _ in range(8):
        a,d=rng.randint(-30,50),rng.choice([-9,-7,-3,2,4,6,11])
        rows.append((f'What comes next: {a}, {a+d}, {a+2*d}?','integer',a+3*d))
    rows.extend((q,'string',a) for q,a in [
        ('What is the chemical symbol for gold?','Au'),('What is the chemical symbol for iron?','Fe'),
        ('What is the capital of Canada?','Ottawa'),('What is the capital of Kenya?','Nairobi'),
        ('Which planet is closest to the Sun?','Mercury'),('Which planet is largest?','Jupiter'),
        ('What is the opposite of north?','south'),('What is the plural of mouse?','mice'),
        ('What is the past tense of go?','went'),('What is the opposite of early?','late'),
        ('What is the main language of Brazil?','Portuguese'),('Which organ pumps blood?','heart'),
        ('What is H2O commonly called?','water'),('What is the name of the star in our solar system?','Sun')])
    assert len(rows)==40 and len({q for q,_,_ in rows})==40
    return rows


def benchmark(port,out):
    from reasoning import exact
    from structured_model import structured_chat
    rows=[]
    def same(value,want):return type(value) is int and value==want if type(want) is int else isinstance(value,str) and value.strip().casefold()==want.casefold()
    for prompt,kind,want in fixtures():
        model=None;error=None
        try:model=structured_chat(prompt,kind,port)
        except (ValueError,RuntimeError,KeyError,IndexError,OSError) as exc:error=str(exc)
        result=exact(prompt) if kind=='integer' else None
        hybrid=result['answer'] if result else model
        rows.append({'prompt':prompt,'kind':kind,'expected':want,'model':model,'error':error,'hybrid':hybrid,'engine':result['engine'] if result else 'model_unverified','model_match':same(model,want),'hybrid_match':same(hybrid,want)})
    report={'cases':len(rows),'model_correct':sum(r['model_match'] for r in rows),'hybrid_correct':sum(r['hybrid_match'] for r in rows),'fixtures':rows,'note':'handwritten basic factual and seeded math probes; not a public standardized benchmark or proof of generalization'}
    out.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='fixtures'},indent=2))
    return report

if __name__=='__main__':print(json.dumps(fixtures(),indent=2))
