"""Verified R17 discovery-to-Academy bridge. Never trusts report success flags."""
import json, hashlib, random
from pathlib import Path
from recursive_discovery import evaluate, fixtures, normalize_rows

def canonical(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load_report(path):
    p=Path(path)
    if p.stat().st_size>2*1024*1024:raise ValueError('report size')
    data=json.loads(p.read_text())
    if not isinstance(data,dict) or data.get('schema')!='r17_observation_discovery_v1' or not isinstance(data.get('experiments'),list) or len(data['experiments'])!=len(fixtures()):raise ValueError('report schema')
    return data
def verified_lessons(report):
    """Rebuild deterministic teacher observations; reject tampering and false claims.
    Holdout rows are used only to validate the expression, never emitted as lessons.
    """
    targets={name:(i,domain,f) for i,(domain,name,f) in enumerate(fixtures())};seen=set();lessons=[];rejected=[]
    for case in report['experiments']:
        name=case['name']
        if name not in targets or name in seen:raise ValueError('experiment identity')
        seen.add(name);i,domain,target=targets[name]
        if case['domain']!=domain:raise ValueError('experiment domain')
        points=[(x,y) for x in range(-3,5) for y in range(-3,5)];random.Random(17071+i).shuffle(points)
        expected_train=[(x,y,target(x,y)) for x,y in points[:5]]
        expected_qual=[(x,y,target(x,y)) for x,y in points[5:]]
        expected_hold=[(x,y,target(x,y)) for x in range(-9,10) for y in range(-9,10) if (x,y) not in points]
        for key,expected in [('train',expected_train),('qualification',expected_qual),('holdout',expected_hold)]:
            if normalize_rows(case[key])!=expected:raise ValueError('observation integrity '+name)
        expr=case['expression']
        if expr is None:
            rejected.append(name);continue
        try:valid=all(evaluate(expr,x,y)==z for x,y,z in expected_train+expected_qual+expected_hold)
        except (TypeError,ValueError):valid=False
        if not valid:
            rejected.append(name);continue
        proof=canonical({'fixture':name,'expression':expr,'observations':expected_train+expected_qual+expected_hold})
        for x,y,z in expected_train+expected_qual:
            task={'method':'discovery_expression','fixture':name,'args':[x,y],'proof_sha256':proof}
            lessons.append({'id':canonical(task),'task':task,'answer':z,'expression':expr,'source':'R17 finite synthetic discovery; independently checked against reference observations'})
    return {'lessons':lessons,'accepted':len(seen)-len(rejected),'rejected':rejected}
def verify_lesson(row):
    if not isinstance(row,dict) or not isinstance(row.get('task'),dict):return False
    task=row['task'];targets={name:(i,domain,f) for i,(domain,name,f) in enumerate(fixtures())}
    if set(task)!={'method','fixture','args','proof_sha256'} or task['method']!='discovery_expression' or task['fixture'] not in targets:return False
    args=task['args']
    if not isinstance(args,list) or len(args)!=2 or any(type(x) is not int or not -3<=x<=4 for x in args):return False
    try:
        i,_,target=targets[task['fixture']];points=[(x,y) for x in range(-3,5) for y in range(-3,5)];random.Random(17071+i).shuffle(points)
        truth=[(x,y,target(x,y)) for x,y in points]+[(x,y,target(x,y)) for x in range(-9,10) for y in range(-9,10) if (x,y) not in points]
        expr=row['expression'];proof=canonical({'fixture':task['fixture'],'expression':expr,'observations':truth})
        return (row['id']==canonical(task) and task['proof_sha256']==proof and type(row['answer']) is int and row['answer']==target(*args) and all(evaluate(expr,x,y)==z for x,y,z in truth))
    except (TypeError,ValueError,KeyError):return False
def export(path,out):
    result=verified_lessons(load_report(path))
    out=Path(out);out.mkdir(parents=True,exist_ok=True);data=out/'discovery-lessons.jsonl'
    data.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in result['lessons']))
    summary={'accepted':result['accepted'],'rejected':result['rejected'],'lessons':len(result['lessons']),'sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'holdout_exported':False,'workspace_changed':False}
    (out/'discovery-corpus.json').write_text(json.dumps(summary,indent=2));return summary
