"""SkellMind R14 local learning studio. Verified bounded methods, not general truth."""
import argparse
import getpass
import hashlib
import json
import os
import pathlib
import re
import secrets
import tempfile
from fractions import Fraction
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag
import coach
from discovery import discover
from research import synthesize
from personal import PersonalMemory

MAGIC=b'SKMIND14'
LIMIT=2*1024*1024

def empty():
    return {'version':1,'coach':coach.empty(),'corrections':[],'methods':[],'media':[],'experiments':[]}


def bounded(s,n):
    if not isinstance(s,str) or not 1<=len(s.encode('utf-8'))<=n:raise ValueError('text bounds')
    return s

# Limited natural-language grammar. No model or arbitrary expression evaluation.
CORRECTION=re.compile(r'(?:actually,?\s+|correction:\s*)?([+-]?\d{1,8})\s*(\+|-|\*|times)\s*([+-]?\d{1,8})\s*(?:=|is)\s*([+-]?\d{1,18})[.!]?',re.I|re.ASCII)
def correction(text):
    m=CORRECTION.fullmatch(bounded(text,256).strip())
    if not m:raise ValueError('supported correction: Actually, 12 times 4 is 48.')
    a,op,b,c=m.groups();a,b,c=map(int,(a,b,c));op='*' if op.lower()=='times' else op
    expected=a+b if op=='+' else a-b if op=='-' else a*b
    return {'a':a,'op':op,'b':b,'answer':c,'verified':c==expected,'expected':expected}


def teach(p,text,source,*,consent=False):
    if consent is not True:raise ValueError('consent required')
    source=bounded(source,128);r=correction(text)
    if not r['verified']:return r
    row={'text':text,'source':source,'result':r}
    if row not in p['corrections']:
        if len(p['corrections'])>=1024:raise ValueError('capacity')
        p['corrections'].append(row)
    return r

# Prove a polynomial product identity by exact coefficient convolution.
def polynomial(a):
    if not isinstance(a,list) or not 1<=len(a)<=17 or any(type(v) is not int or abs(v)>10**9 for v in a):raise ValueError('polynomial bounds')
    a=a[:]
    while len(a)>1 and a[-1]==0:a.pop()
    return a


def prove(a,b):
    a,b=polynomial(a),polynomial(b)
    if len(a)+len(b)>18:raise ValueError('degree bound')
    result=[sum(a[i]*b[k-i] for i in range(len(a)) if 0<=k-i<len(b)) for k in range(len(a)+len(b)-1)]
    return {'rule':'integer_polynomial_product_v1','a':a,'b':b,'product':polynomial(result)}


def verify_proof(c):
    if not isinstance(c,dict) or set(c)!={'rule','a','b','product'} or c['rule']!='integer_polynomial_product_v1':return False
    try:
        a,b,p=map(polynomial,(c['a'],c['b'],c['product']))
        if len(a)+len(b)>18:return False
        # Independent exact verification: a nonzero polynomial of degree d has at most d roots.
        def horner(v,x):
            r=0
            for k in reversed(v):r=r*x+k
            return r
        d=max(len(p)-1,len(a)+len(b)-2)
        return all(horner(a,x)*horner(b,x)==horner(p,x) for x in range(d+1))
    except ValueError:return False


def remember_method(p,name,certificate,source,*,consent=False):
    if consent is not True or not verify_proof(certificate):raise ValueError('consent and valid proof required')
    row={'name':bounded(name,64),'proof':certificate,'source':bounded(source,128)}
    if row not in p['methods']:
        if len(p['methods'])>=256:raise ValueError('capacity')
        p['methods'].append(row)


def curriculum(p):
    stats=coach.stats(p['coach']);tasks=[]
    for topic,s in stats.items():
        n=s['recent_cases'];correct=s['recent_correct']
        # No attempts means unknown, never a diagnosed weakness.
        status='unassessed' if n==0 else 'practice' if correct<n else 'advance'
        priority=(0 if n==0 else 1 if correct<n else 2, s['next_level'],s['attempts'],topic)
        tasks.append((priority,{'topic':topic,'status':status,'level':s['next_level'],'recent_correct':correct,'recent_cases':n}))
    return [t for _,t in sorted(tasks,key=lambda x:x[0])]


def experiment(prefix,qualification,holdout):
    if not 3<=len(holdout)<=16 or any(type(v) is not int or abs(v)>10**15 for v in holdout):raise ValueError('holdout bounds')
    # Choose from fixed order by qualification, never by holdout.
    candidates=[('finite_difference',discover(prefix,qualification,len(holdout))),('affine_recurrence',synthesize(prefix,qualification,len(holdout)))]
    selected=next(((name,r) for name,r in candidates if r is not None),None)
    predicted=selected[1]['predictions'] if selected else None
    slope=qualification[-1]-qualification[-2];baseline=[qualification[-1]+(i+1)*slope for i in range(len(holdout))]
    return {'method':selected[0] if selected else None,'prediction':predicted,'baseline':baseline,'holdout':holdout,'correct':predicted==holdout,'baseline_correct':baseline==holdout,'promoted':False}


def attach(p,key,group,modality,space,values,source,*,consent=False):
    if consent is not True or modality not in ('text','audio','image'):raise ValueError('consent or modality')
    row={'id':bounded(key,64),'group':bounded(group,64),'modality':modality,'space':bounded(space,128),'vector':PersonalMemory.vector(values),'source':bounded(source,128)}
    if any(x['id']==key for x in p['media']) or len(p['media'])>=128:raise ValueError('media id or capacity')
    p['media'].append(row)


def search(p,space,values):
    bounded(space,128);q=PersonalMemory.vector(values);groups={}
    for row in p['media']:
        v=row['vector']
        if row['space']!=space or len(v)!=len(q):continue
        score=sum(a*b for a,b in zip(v,q));g=row['group']
        if g not in groups or score>groups[g][0]:groups[g]=(score,row['id'])
    order=sorted(groups.items(),key=lambda x:(-x[1][0],x[0]))
    if not order or order[0][1][0]<.75 or (len(order)>1 and order[0][1][0]-order[1][1][0]<=.05):return None
    group,(score,key)=order[0]
    return {'group':group,'matched_id':key,'score':score,'linked':[{k:v for k,v in r.items() if k!='vector'} for r in p['media'] if r['group']==group],'verified_truth':False}


def validate(p):
    if not isinstance(p,dict) or set(p)!=set(empty()) or type(p['version']) is not int or p['version']!=1:raise ValueError('workspace schema')
    coach.stats(p['coach'])
    for name,cap in [('corrections',1024),('methods',256),('media',128),('experiments',256)]:
        if not isinstance(p[name],list) or len(p[name])>cap:raise ValueError('workspace capacity')
    for r in p['corrections']:
        if set(r)!={'text','source','result'} or correction(r['text'])!=r['result'] or not r['result']['verified']:raise ValueError('correction evidence')
        bounded(r['source'],128)
    for r in p['methods']:
        if set(r)!={'name','proof','source'} or not verify_proof(r['proof']):raise ValueError('method evidence')
        bounded(r['name'],64);bounded(r['source'],128)
    seen=set()
    for r in p['media']:
        if set(r)!={'id','group','modality','space','vector','source'} or r['modality'] not in ('text','image','audio') or r['id'] in seen:raise ValueError('media schema')
        for k,n in [('id',64),('group',64),('space',128),('source',128)]:bounded(r[k],n)
        v=PersonalMemory.vector(r['vector'])
        if max(abs(a-b) for a,b in zip(v,r['vector']))>1e-10:raise ValueError('vector normalization')
        seen.add(r['id'])
    for r in p['experiments']:
        if set(r)!={'prefix','qualification','holdout','report'} or experiment(r['prefix'],r['qualification'],r['holdout'])!=r['report']:raise ValueError('experiment evidence')
    return p


def encrypt(p,password):
    validate(p);raw=json.dumps(p,allow_nan=False,separators=(',',':')).encode()
    if len(raw)>LIMIT:raise ValueError('workspace size')
    salt,nonce=os.urandom(16),os.urandom(12);header=MAGIC+salt+nonce
    return header+AESGCM(coach.key(password,salt)).encrypt(nonce,raw,header)


def decrypt(blob,password):
    if not 52<=len(blob)<=LIMIT+52 or blob[:8]!=MAGIC:raise ValueError('workspace format')
    header=blob[:36];return validate(json.loads(AESGCM(coach.key(password,header[8:24])).decrypt(header[24:36],blob[36:],header)))


def save(path,p,password,expected):
    if (hashlib.sha256(coach.read(path)).digest() if path.exists() else None)!=expected:raise ValueError('stale workspace')
    blob=encrypt(p,password);fd,name=tempfile.mkstemp(prefix='.studio-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def dispatch(p,action,args):
    if action=='status':return {'curriculum':curriculum(p),'corrections':len(p['corrections']),'methods':len(p['methods']),'media':len(p['media']),'experiments':len(p['experiments'])}
    if action=='challenge':return {'question':coach.prompt(coach.challenge(p['coach'],args.get('topic') or curriculum(p)[0]['topic']))}
    if action=='answer':return coach.respond(p['coach'],args['answer'])
    if action=='teach':return teach(p,args['text'],args['source'],consent=args.get('consent'))
    if action=='prove':
        cert=prove(args['a'],args['b']);assert verify_proof(cert)
        if args.get('consent'):remember_method(p,args['name'],cert,args['source'],consent=True)
        return cert
    if action=='methods':return p['methods']
    if action=='experiment':
        report=experiment(args['prefix'],args['qualification'],args['holdout'])
        if args.get('consent') is True:
            if len(p['experiments'])>=256:raise ValueError('capacity')
            p['experiments'].append({k:args[k] for k in ('prefix','qualification','holdout')}|{'report':report})
        return report
    if action=='attach':attach(p,args['key'],args['group'],args['modality'],args['space'],args['values'],args['source'],consent=args.get('consent'));return {'stored':True}
    if action=='search':return search(p,args['space'],args['values'])
    if action=='forget':
        field=args['field'];key=args['key'];bounded(key,256)
        if field not in ('media','methods','corrections'):raise ValueError('field')
        attr={'media':'id','methods':'name','corrections':'text'}[field];n=len(p[field]);p[field]=[r for r in p[field] if r[attr]!=key];return {'removed':n-len(p[field])}
    if action=='ask':
        from skellmind import ask
        # The workspace is not sent to the model.
        return ask(args['prompt'],args.get('mode','auto'),args.get('model_port'))
    if action=='learn':return coach.train_profile(p['coach'],args['feedback'],consent=args.get('consent'))
    if action=='activate':coach.activate(p['coach'],args['digest'],approved=args.get('approve'));return {'active':True}
    if action=='rollback':
        if p['coach']['preference'] is None:raise ValueError('no preference report')
        p['coach']['preference']['active']=False;return {'active':False}
    if action=='rank':return coach.rank(p['coach'],args['alternatives'])
    raise ValueError('unknown action')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('workspace',type=pathlib.Path);parser.add_argument('--init',action='store_true');parser.add_argument('--import-coach',type=pathlib.Path);a=parser.parse_args()
    password=getpass.getpass('Workspace passphrase: ')
    if a.init:
        if a.workspace.exists() or getpass.getpass('Repeat passphrase: ')!=password:raise ValueError('existing file or passphrase mismatch')
        p=empty();expected=None
        if a.import_coach:p['coach']=coach.decrypt(coach.read(a.import_coach),password)
        save(a.workspace,p,password,expected)
    elif a.import_coach:raise ValueError('import only during initialization')
    raw=coach.read(a.workspace);expected=hashlib.sha256(raw).digest();p=decrypt(raw,password)
    print('SKELLMIND // R14 LOCAL STUDIO\nActions: status, challenge, answer, teach, prove, methods, experiment, attach, search, forget, ask, learn, activate, rollback, rank, exit')
    while True:
        try:line=input('skellmind> ')
        except EOFError:break
        if line.strip()=='exit':break
        try:
            if len(line.encode())>LIMIT:raise ValueError('request size')
            action,_,payload=line.partition(' ');args=json.loads(payload or '{}')
            if not isinstance(args,dict):raise ValueError('arguments object required')
            # Commit only a valid complete candidate; failed operations leave current state untouched.
            candidate=json.loads(json.dumps(p));result=dispatch(candidate,action,args)
            if candidate!=p:
                save(a.workspace,candidate,password,expected);expected=hashlib.sha256(coach.read(a.workspace)).digest();p=candidate
            print(json.dumps(result,ensure_ascii=False))
        except (ValueError,KeyError,TypeError,OverflowError,OSError,RuntimeError) as exc:print(json.dumps({'error':str(exc)}))

if __name__=='__main__':
    try:main()
    except (ValueError,OSError,InvalidTag) as exc:raise SystemExit('SkellMind Studio: '+('invalid encrypted workspace or passphrase' if isinstance(exc,InvalidTag) else str(exc)))
