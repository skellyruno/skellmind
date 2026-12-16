"""Opt-in, encrypted local practice profiles. Skill evidence, not an IQ measure."""
import argparse
import getpass
import hashlib
import json
import os
import pathlib
import secrets
import re
import tempfile
from fractions import Fraction
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from discovery import discover
from preference_lab import learn
from evolution import fingerprint

MAGIC = b'SKCOACH1'
TOPICS = ('addition', 'multiplication', 'fractions', 'linear')
LIMIT = 2 * 1024 * 1024


def problem(topic, level, rng):
    if topic not in TOPICS or type(level) is not int or not 1 <= level <= 5:
        raise ValueError('problem domain')
    n = 4 * level
    a,b,c = (rng.randint(1,n) for _ in range(3))
    return [topic,level,a,b,c]


def unpack(p):
    if not isinstance(p,list) or len(p)!=5 or p[0] not in TOPICS or any(type(v) is not int for v in p[1:]):
        raise ValueError('problem schema')
    topic,l,a,b,c=p
    if not 1<=l<=5 or not all(1<=v<=4*l for v in (a,b,c)):
        raise ValueError('problem bounds')
    return topic,l,a,b,c


def prompt(p):
    topic,_,a,b,c=unpack(p)
    return {'addition':f'{a} + {b}', 'multiplication':f'{a} * {b}',
            'fractions':f'{a}/{b} + {c}/{a}', 'linear':f'{a}x + {b} = {a*c+b}'}[topic]


def solution(p):
    topic,_,a,b,c=unpack(p)
    return str({'addition':Fraction(a+b),'multiplication':Fraction(a*b),
                'fractions':Fraction(a,b)+Fraction(c,a),'linear':Fraction(c)}[topic])


def verify(p, answer):
    topic,_,a,b,c=unpack(p)
    if not isinstance(answer,str) or not re.fullmatch(r'[+-]?[0-9]{1,18}(?:/[1-9][0-9]{0,17})?',answer):
        raise ValueError('answer bounds')
    v=Fraction(answer);n,d=v.numerator,v.denominator
    if topic=='addition':return n-b*d==a*d
    if topic=='multiplication':return n==a*b*d
    if topic=='fractions':return n*a*b==d*(a*a+b*c)
    return a*n+b*d==(a*c+b)*d


def empty():return {'version':1,'attempts':[],'demonstrations':[],'pending':None,'preference':None}


def validate(profile):
    if not isinstance(profile,dict) or set(profile)!=set(empty()) or type(profile['version']) is not int or profile['version']!=1:
        raise ValueError('profile schema')
    for field in ('attempts','demonstrations'):
        rows=profile[field]
        if not isinstance(rows,list) or len(rows)>4096:raise ValueError('record capacity')
        for row in rows:
            if not isinstance(row,list) or len(row)!=3 or type(row[2]) is not bool or verify(row[0],row[1])!=row[2] or (field=='demonstrations' and not row[2]):
                raise ValueError('invalid evidence')
    if profile['pending'] is not None:unpack(profile['pending'])
    record=profile['preference']
    if record is not None:
        if not isinstance(record,dict) or set(record)!={'report','active'} or type(record['active']) is not bool:raise ValueError('preference schema')
        r=dict(record['report']);digest=r.pop('sha256',None)
        if fingerprint(r)!=digest or r.get('promoted') is not False or (record['active'] and r.get('eligible_for_review') is not True):raise ValueError('preference evidence')
        for name in ('baseline','weights'):
            w=r[name]
            if not isinstance(w,list) or not 1<=len(w)<=32 or len(w)!=len(r['features']) or any(type(x) not in (int,float) or not -8<=x<=8 for x in w):raise ValueError('preference weights')
    return profile


def stats(profile):
    validate(profile);out={}
    for topic in TOPICS:
        rows=[r for r in profile['attempts'] if r[0][0]==topic]
        level=1
        streak=0
        for p,_,ok in rows:
            if p[1]!=level:raise ValueError('inconsistent practice history')
            streak=streak+1 if ok else 0
            if streak==3 and level<5:level+=1;streak=0
            if not ok and level>1:level-=1
        out[topic]={'attempts':len(rows),'correct':sum(r[2] for r in rows),'next_level':level,
                    'recent_correct':sum(r[2] for r in rows[-5:]),'recent_cases':len(rows[-5:])}
    return out


def challenge(profile, topic=None, rng=None):
    if profile['pending'] is not None:return profile['pending']
    s=stats(profile)
    if topic is None:
        topic=min(TOPICS,key=lambda t:(s[t]['next_level'],s[t]['attempts'],t))
    if topic not in TOPICS:raise ValueError('topic')
    p=problem(topic,s[topic]['next_level'],rng or secrets.SystemRandom())
    profile['pending']=p;return p


def respond(profile,answer):
    p=profile['pending']
    if p is None:raise ValueError('no pending challenge')
    if len(profile['attempts'])>=4096:raise ValueError('attempt capacity')
    ok=verify(p,answer);profile['attempts'].append([p,answer,ok]);profile['pending']=None
    return {'correct':ok,'solution':solution(p),'skill':p[0],'next':stats(profile)[p[0]]}


def teach(profile,p,answer,*,consent=False):
    if consent is not True:raise ValueError('explicit consent required')
    if not verify(p,answer):return {'accepted':False,'independent_solution':solution(p)}
    if len(profile['demonstrations'])>=4096:raise ValueError('demonstration capacity')
    profile['demonstrations'].append([p,answer,True]);return {'accepted':True,'scope':'verified mathematical example, not model retraining'}


def train_profile(profile,data,*,consent=False,backend=None):
    if profile['preference'] is not None and profile['preference']['active']:raise ValueError('rollback active candidate before retraining')
    if not isinstance(data,dict) or set(data)!={'features','baseline','training','validation','holdout'}:raise ValueError('feedback schema')
    r=learn(**data,consent=consent,backend=backend)
    profile['preference']={'report':r,'active':False}
    return {'eligible_for_review':r['eligible_for_review'],'holdout':r['holdout'],'report_sha256':r['sha256'],'active':False}


def activate(profile,digest,*,approved=False):
    validate(profile);r=profile['preference']
    if approved is not True or r is None or r['report']['sha256']!=digest or r['report']['eligible_for_review'] is not True:
        raise ValueError('matching qualified report and explicit approval required')
    r['active']=True


def rank(profile,alternatives):
    validate(profile);r=profile['preference']
    if r is None:raise ValueError('no preference report')
    report=r['report'];w=report['weights'] if r['active'] else report['baseline']
    if not isinstance(alternatives,list) or not 2<=len(alternatives)<=64:raise ValueError('alternative bounds')
    if any(not isinstance(a,list) or len(a)!=len(w) or any(type(x) not in (int,float) or not -1<=x<=1 for x in a) for a in alternatives):raise ValueError('feature domain')
    scores=[sum(x*y for x,y in zip(a,w)) for a in alternatives]
    order=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
    return {'best_index':order[0] if scores[order[0]]-scores[order[1]]>1e-12 else None,'scores':scores,'features':report['features'],'personalized':r['active'],'verified_truth':False}


def key(password,salt):
    if not isinstance(password,str) or not 12<=len(password.encode('utf-8'))<=1024:raise ValueError('passphrase must have 12–1024 UTF-8 bytes')
    return Scrypt(salt=salt,length=32,n=2**15,r=8,p=1).derive(password.encode())


def encrypt(profile,password):
    stats(profile)
    raw=json.dumps(profile,separators=(',',':'),allow_nan=False).encode()
    if len(raw)>LIMIT:raise ValueError('profile size')
    salt,nonce=os.urandom(16),os.urandom(12);header=MAGIC+salt+nonce
    return header+AESGCM(key(password,salt)).encrypt(nonce,raw,header)


def decrypt(blob,password):
    if len(blob)>LIMIT+52 or len(blob)<52 or blob[:8]!=MAGIC:raise ValueError('encrypted profile format')
    header=blob[:36];raw=AESGCM(key(password,header[8:24])).decrypt(header[24:36],blob[36:],header)
    obj=json.loads(raw);stats(obj);return obj


def read(path):
    with path.open('rb') as f:return f.read(LIMIT+53)


def save(path,profile,password,expected):
    # Single-writer CLI. Detect ordinary stale edits; not a concurrent-writer lock.
    if (hashlib.sha256(read(path)).digest() if path.exists() else None)!=expected:raise ValueError('profile changed since load')
    blob=encrypt(profile,password)
    fd,name=tempfile.mkstemp(prefix='.coach-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('profile',type=pathlib.Path)
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('init');sub.add_parser('status')
    c=sub.add_parser('challenge');c.add_argument('--topic',choices=TOPICS)
    a=sub.add_parser('answer');a.add_argument('value')
    t=sub.add_parser('teach');t.add_argument('topic',choices=TOPICS);t.add_argument('level',type=int);t.add_argument('a',type=int);t.add_argument('b',type=int);t.add_argument('c',type=int);t.add_argument('value');t.add_argument('--consent',action='store_true',required=True)
    d=sub.add_parser('discover');d.add_argument('prefix',help='comma-separated integers');d.add_argument('qualification',help='independent comma-separated terms')
    l=sub.add_parser('learn');l.add_argument('feedback',type=pathlib.Path);l.add_argument('--consent',action='store_true',required=True);l.add_argument('--native',type=pathlib.Path);l.add_argument('--sha256')
    a=sub.add_parser('activate');a.add_argument('digest');a.add_argument('--approve',action='store_true',required=True)
    sub.add_parser('rollback')
    r=sub.add_parser('rank');r.add_argument('alternatives',help='JSON numeric feature vectors')
    args=p.parse_args()
    if args.action=='discover':
        print(json.dumps(discover([int(x) for x in args.prefix.split(',')],[int(x) for x in args.qualification.split(',')],4)));return
    password=getpass.getpass('Profile passphrase: ')
    if args.action=='init':
        if args.profile.exists():p.error('profile already exists')
        if getpass.getpass('Repeat passphrase: ')!=password:p.error('passphrases differ')
        profile=empty();expected=None;result={'initialized':True}
    else:
        raw=read(args.profile);expected=hashlib.sha256(raw).digest();profile=decrypt(raw,password)
        if args.action=='status':print(json.dumps({'skills':stats(profile),'preference':profile['preference']},indent=2));return
        if args.action=='challenge':result={'challenge':prompt(challenge(profile,args.topic))}
        elif args.action=='answer':result=respond(profile,args.value)
        elif args.action=='teach':result=teach(profile,[args.topic,args.level,args.a,args.b,args.c],args.value,consent=args.consent)
        elif args.action=='learn':
            from native_preferences import NativePreferences
            if bool(args.native)!=bool(args.sha256):raise ValueError('native path and digest required together')
            data=read(args.feedback)
            if len(data)>LIMIT:raise ValueError('feedback file size')
            result=train_profile(profile,json.loads(data),consent=args.consent,backend=NativePreferences(args.native,args.sha256) if args.native else None)
        elif args.action=='activate':activate(profile,args.digest,approved=args.approve);result={'active':True}
        elif args.action=='rollback':
            if profile['preference'] is None:raise ValueError('no preference report')
            profile['preference']['active']=False;result={'active':False}
        else:print(json.dumps(rank(profile,json.loads(args.alternatives)),indent=2));return
    save(args.profile,profile,password,expected);print(json.dumps(result,indent=2))

if __name__=='__main__':
    try:main()
    except (ValueError,OSError,InvalidTag) as exc:raise SystemExit('SkellCoach: '+('invalid passphrase or encrypted profile' if isinstance(exc,InvalidTag) else str(exc)))
