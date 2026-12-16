"""Local opt-in personal knowledge and multimodal evidence, never executable instructions."""
import argparse
import json
import math
import sqlite3
from pathlib import Path
from evolution import qualify


def bounded(value, size):
    if not isinstance(value, str) or not 1 <= len(value.encode('utf-8')) <= size:
        raise ValueError('text bounds')
    return value


class PersonalMemory:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=5)
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.execute('PRAGMA secure_delete=ON')
        self.db.executescript('''CREATE TABLE IF NOT EXISTS observations(id TEXT PRIMARY KEY, topic TEXT NOT NULL, value TEXT NOT NULL, source TEXT NOT NULL, kind TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS media(id TEXT PRIMARY KEY, group_id TEXT NOT NULL, modality TEXT NOT NULL, space TEXT NOT NULL, vector TEXT NOT NULL, source TEXT NOT NULL);''')

    def close(self):
        self.db.close()

    def teach(self, key, topic, value, source, kind, *, consent=False):
        if consent is not True or kind not in ('preference', 'method', 'claim'):
            raise ValueError('explicit consent and valid category required')
        row = (bounded(key,64), bounded(topic,128), bounded(value,4096), bounded(source,256),kind)
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if self.db.execute('SELECT COUNT(*) FROM observations').fetchone()[0]>=4096:
                raise ValueError('observation capacity')
            self.db.execute('INSERT INTO observations VALUES (?,?,?,?,?)',row)

    def lookup(self, topic, kind):
        bounded(topic,128)
        if kind not in ('preference','method','claim'):raise ValueError('category')
        rows=self.db.execute('SELECT id,value,source FROM observations WHERE topic=? AND kind=? ORDER BY id',(topic,kind)).fetchall()
        values={r[1] for r in rows}
        return {'answer':next(iter(values)) if len(values)==1 else None,'status':'consistent' if len(values)==1 else 'conflict' if rows else 'unknown','kind':kind,'verified_truth':False,'evidence':[{'id':i,'value':v,'source':s} for i,v,s in rows]}

    @staticmethod
    def vector(values):
        if not isinstance(values,(list,tuple)) or not 1<=len(values)<=2048 or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e6 for x in values):raise ValueError('vector bounds')
        norm=math.sqrt(sum(x*x for x in values))
        if norm<=1e-12:raise ValueError('zero vector')
        return [x/norm for x in values]

    def attach(self,key,group,modality,space,values,source,*,consent=False):
        if consent is not True or modality not in ('text','image','audio'):raise ValueError('consent or modality')
        row=(bounded(key,64),bounded(group,64),modality,bounded(space,128),json.dumps(self.vector(values)),bounded(source,256))
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if self.db.execute('SELECT COUNT(*) FROM media').fetchone()[0]>=1024:raise ValueError('media capacity')
            self.db.execute('INSERT INTO media VALUES (?,?,?,?,?,?)',row)

    def search(self,space,values,*,minimum=.75,margin=.05):
        bounded(space,128);q=self.vector(values)
        if not 0<=minimum<=1 or not 0<=margin<=1:raise ValueError('score bounds')
        rows=[]
        for key,group,modality,vec,source in self.db.execute('SELECT id,group_id,modality,vector,source FROM media WHERE space=? ORDER BY id',(space,)):
            v=json.loads(vec)
            if len(v)!=len(q):continue
            rows.append((sum(a*b for a,b in zip(q,v)),key,group,modality,source))
        # Compare distinct evidence groups, not duplicate records of one group.
        groups={}
        for row in sorted(rows,key=lambda r:(-r[0],r[1])):groups.setdefault(row[2],row)
        scores=sorted(groups.values(),key=lambda r:(-r[0],r[1]))
        if not scores or scores[0][0]<minimum or (len(scores)>1 and scores[0][0]-scores[1][0]<=margin):return None
        score,key,group,modality,source=scores[0]
        linked=[{'id':i,'modality':m,'source':s,'space':sp} for i,m,s,sp in self.db.execute('SELECT id,modality,source,space FROM media WHERE group_id=? ORDER BY id',(group,))]
        return {'group':group,'matched_id':key,'score':score,'linked':linked,'verified_truth':False}

    def forget(self,key):
        bounded(key,64)
        with self.db:
            a=self.db.execute('DELETE FROM observations WHERE id=?',(key,)).rowcount
            b=self.db.execute('DELETE FROM media WHERE id=?',(key,)).rowcount
        return a+b


def route(scores,threshold,margin):
    if not 0<=threshold<=1 or not 0<=margin<=1 or not isinstance(scores,dict) or not 1<=len(scores)<=32:raise ValueError('router bounds')
    for key,value in scores.items():
        bounded(key,64)
        if type(value) not in (float,int) or not math.isfinite(value) or not 0<=value<=1:raise ValueError('score bounds')
    ordered=sorted(scores.items(),key=lambda r:(-r[1],r[0]))
    if ordered[0][1]<threshold or (len(ordered)>1 and ordered[0][1]-ordered[1][1]<=margin):return None
    return ordered[0][0]


def qualify_router(validation,holdout):
    # Caller supplies independent, labeled route confidence examples. No model actions.
    baseline={'threshold':.5,'margin':0.}
    candidates=[{'threshold':t,'margin':m} for t in (.6,.7,.8,.9) for m in (.05,.1,.2)]
    return qualify(baseline,candidates,validation,holdout,lambda config,scores:route(scores,**config))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('database',type=Path)
    sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('teach');a.add_argument('key');a.add_argument('topic');a.add_argument('value');a.add_argument('source');a.add_argument('kind',choices=['preference','method','claim']);a.add_argument('--consent',action='store_true',required=True)
    a=sub.add_parser('lookup');a.add_argument('topic');a.add_argument('kind',choices=['preference','method','claim'])
    a=sub.add_parser('forget');a.add_argument('key')
    args=p.parse_args();memory=PersonalMemory(args.database)
    try:
        if args.action=='teach':memory.teach(args.key,args.topic,args.value,args.source,args.kind,consent=args.consent);result={'stored':True,'verified_truth':False}
        elif args.action=='lookup':result=memory.lookup(args.topic,args.kind)
        else:result={'removed_records':memory.forget(args.key)}
        print(json.dumps(result,ensure_ascii=False))
    finally:memory.close()
