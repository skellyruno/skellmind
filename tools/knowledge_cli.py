"""Explicit local knowledge retrieval, with provenance and conflict abstention."""
import argparse
import json
import pathlib
from research import KnowledgeGraph


def lookup(graph, subject, relation):
    for value in (subject,relation):
        if not isinstance(value,str) or not 1<=len(value.encode('utf-8'))<=256:
            raise ValueError('query bounds')
    rows=graph.db.execute('SELECT object,source FROM facts WHERE subject=? AND relation=? ORDER BY object,source',(subject,relation)).fetchall()
    evidence=[{'subject':subject,'relation':relation,'object':obj,'source':src} for obj,src in rows]
    objects=sorted({row['object'] for row in evidence})
    return {'answer':objects[0] if len(objects)==1 else None,'engine':'local_assertions','status':'unique_assertion' if len(objects)==1 else 'conflict' if objects else 'unknown','evidence':evidence,'verified_truth':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('database',type=pathlib.Path)
    sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('add');a.add_argument('subject');a.add_argument('relation');a.add_argument('object');a.add_argument('source')
    q=sub.add_parser('lookup');q.add_argument('subject');q.add_argument('relation')
    a=sub.add_parser('path');a.add_argument('start');a.add_argument('end');a.add_argument('relation');a.add_argument('--hops',type=int,default=4)
    args=p.parse_args();g=KnowledgeGraph(args.database)
    try:
        if args.action=='add':g.add(args.subject,args.relation,args.object,args.source);result={'stored_assertion':True,'verified_truth':False}
        elif args.action=='lookup':result=lookup(g,args.subject,args.relation)
        else:result={'path':g.paths(args.start,args.end,args.relation,args.hops),'engine':'local_assertion_path','verified_truth':False}
        print(json.dumps(result,ensure_ascii=False))
    finally:g.close()

if __name__=='__main__':main()
