"""Encrypted R15 academy workspace. R14 import is copy-only; no automatic uploads."""
import copy, hashlib, json, os, pathlib, secrets, tempfile
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import academy, coach, studio
MAGIC=b'SKMIND15'
LIMIT=studio.LIMIT

def empty():return {'version':1,'studio':studio.empty(),'practice':[],'pending':None,'demonstrations':[]}

def validate(p):
    if not isinstance(p,dict) or set(p)!=set(empty()) or type(p['version']) is not int or p['version']!=1:raise ValueError('academy schema')
    studio.validate(p['studio'])
    for k,cap in [('practice',2048),('demonstrations',512)]:
        if not isinstance(p[k],list) or len(p[k])>cap:raise ValueError('academy record capacity')
        for row in p[k]:
            fields={'task','answer','correct'} if k=='practice' else {'task','answer','correct','source'}
            if not isinstance(row,dict) or set(row)!=fields or type(row['correct']) is not bool or academy.verify(row['task'],row['answer'])!=row['correct']:raise ValueError('invalid learning record')
            if k=='demonstrations':
                if not row['correct']:raise ValueError('unverified demonstration')
                studio.bounded(row['source'],128)
    if p['pending'] is not None:academy.validate(p['pending'])
    return p

def curriculum(p):
    rows=[]
    for k in academy.METHODS:
        answers=[r['correct'] for r in p['practice'] if r['task']['method']==k];level=1;streak=0
        for correct in answers:
            streak=streak+1 if correct else 0
            if streak==3:level=min(5,level+1);streak=0
            if not correct:level=max(1,level-1)
        recent=answers[-5:];status='unassessed' if not recent else 'review' if not all(recent) else 'advance'
        rows.append({'method':k,'level':level,'attempts':len(answers),'recent_correct':sum(recent),'recent_cases':len(recent),'status':status})
    return sorted(rows,key=lambda r:({'unassessed':0,'review':1,'advance':2}[r['status']],r['level'],r['attempts'],r['method']))

def challenge(p,method=None,rng=None):
    if p['pending'] is not None:return p['pending']
    rows=curriculum(p);method=method or rows[0]['method'];selected=next((r for r in rows if r['method']==method),None)
    if selected is None:raise ValueError('unknown method')
    p['pending']=academy.generate(method,selected['level'],rng or secrets.SystemRandom());return p['pending']

def answer(p,value):
    task=p['pending']
    if task is None:raise ValueError('no pending lesson')
    if len(p['practice'])>=2048:raise ValueError('practice capacity')
    ok=academy.verify(task,value);p['practice'].append({'task':task,'answer':value,'correct':ok});p['pending']=None
    return {'correct':ok,'solution':academy.solve(task),'strategy':academy.METHODS[task['method']][1]}

def teach(p,task,value,source,consent=False):
    if consent is not True:raise ValueError('explicit teaching consent required')
    studio.bounded(source,128);ok=academy.verify(task,value)
    if ok:
        row={'task':task,'answer':value,'correct':True,'source':source}
        if row not in p['demonstrations']:
            if len(p['demonstrations'])>=512:raise ValueError('demonstration capacity')
            p['demonstrations'].append(row)
    return {'verified':ok,'expected':academy.solve(task),'strategy':academy.METHODS[task['method']][1]}

def encrypt(p,password):
    validate(p);raw=json.dumps(p,separators=(',',':'),allow_nan=False).encode()
    if len(raw)>LIMIT:raise ValueError('workspace capacity')
    salt,nonce=os.urandom(16),os.urandom(12);header=MAGIC+salt+nonce
    return header+AESGCM(coach.key(password,salt)).encrypt(nonce,raw,header)

def decrypt(blob,password):
    if not 52<=len(blob)<=LIMIT+52 or blob[:8]!=MAGIC:raise ValueError('R15 workspace format')
    header=blob[:36];return validate(json.loads(AESGCM(coach.key(password,header[8:24])).decrypt(header[24:36],blob[36:],header)))

class Workspace:
    def __init__(self,path,password,*,create=False,import_r14=None):
        self.path=pathlib.Path(path);self.password=password
        if create:
            if self.path.exists():raise ValueError('workspace exists')
            p=empty()
            if import_r14:p['studio']=studio.decrypt(coach.read(pathlib.Path(import_r14)),password)
            self.expected=None;self.state=p;self.commit(p)
        else:
            raw=coach.read(self.path);self.state=decrypt(raw,password);self.expected=hashlib.sha256(raw).digest()
    def commit(self,p):
        actual=hashlib.sha256(coach.read(self.path)).digest() if self.path.exists() else None
        if actual!=self.expected:raise ValueError('workspace modified by another writer')
        blob=encrypt(p,self.password);fd,name=tempfile.mkstemp(prefix='.academy-',dir=self.path.parent)
        try:
            with os.fdopen(fd,'wb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
            os.replace(name,self.path)
        finally:
            if os.path.exists(name):os.unlink(name)
        self.expected=hashlib.sha256(blob).digest();self.state=p
    def apply(self,fn):
        candidate=copy.deepcopy(self.state);result=fn(candidate)
        if candidate!=self.state:self.commit(candidate)
        return result
