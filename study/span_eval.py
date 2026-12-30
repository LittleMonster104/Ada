"""Evaluate frozen tree predictions, with a matched panel and a separate unfiltered draw."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import set_eval as prev
from set_eval import d,e,items,read,readers,rp
from set_report import DIGESTS

ARMS=('set','no_path','size','rank','local','no_tree','no_span','title','uniform','tree')
PANELS={'answers':ARMS,'sample':('set','tree')}


def align(plan,routes):
    d.require(routes['plan']==d.digest(plan) and plan['reference']==prev.PLAN,'tree decision rule')
    d.require(all(d.sha(HERE/name)==h for name,h in plan['sources'].items()),'source drift')
    baseline=read(HERE/'set_routes.json')
    d.require(d.digest(baseline)==prev.ROUTES,'reference predictions')
    slates={}
    for row,b in zip(routes['rows'],baseline['rows'],strict=True):
        uid=row['uid']
        p=row['sets']
        d.require(uid==b['uid'] and row['n']==b['n'] and uid not in slates,'input drift')
        d.require(set(p)==set(ARMS) and all(p[k]==b['sets'][k] for k in ('set','no_path')),'reference drift')
        for a,v in p.items():
            size=len(p['set' if a in ('rank','set','no_path') else 'tree'])
            d.require(v==sorted(set(v)) and 2<=len(v)==size<=4 and 0<=v[0]<=v[-1]<row['n'],'subset or count')
        if len(p['set'])==len(p['tree']):
            d.require(p['set']==p['size'] and p['tree']==p['rank'],'matched ranking')
        slates[uid]=p
    d.require(len(slates)==2417,'coverage')
    return slates


def panel(slates,tag,frozen):
    prior=read(HERE/'set_answers.json')
    other=read(HERE/'set_changed.json')
    d.require(d.digest(prior)==DIGESTS['answers'] and d.digest(other)==DIGESTS['changed'],'panel history')
    ids=[r['uid'] for r in prior['rows']]
    if tag=='sample':
        used=set(ids)|{r['uid'] for r in other['rows']}
        d.require(len(used)==192,'previous panels')
        ids=sorted(slates.keys()-used,key=lambda uid:d.digest(['tree-sample',uid]))[:128]
    arms=PANELS[tag]
    inputs={uid:{a:slates[uid][a] for a in arms} for uid in ids}
    policy=dict(panel=tag,predictions=frozen,prior=DIGESTS['answers'] if tag=='answers' else None,
                readers=list(arms),questions=d.digest(ids),inputs=d.digest(inputs),models=e.MODELS,options=e.OPTIONS,
                endpoint='Mean paired answer F1, Tree minus Set')
    return inputs,policy,prior['trace'] if tag=='answers' else None


def evaluate(dev,keys,slates,frozen,arms=ARMS):
    gold=rp.h.validation.dev_labels(dev,{key.split(':',1)[1] for key in keys.values()})
    rows=[]
    for uid,sets in slates.items():
        support=gold[keys[uid].split(':',1)[1]].support
        scores={a:[int(set(v)==support),2*len(support.intersection(v))/(len(v)+len(support))] for a,v in sets.items()}
        rows.append(dict(uid=uid,size=len(support),scores=scores))
    for a in arms:
        print(a,*[np.round(100*np.mean([r['scores'][a] for r in rows if not k or r['size']==k],axis=0),4) for k in (0,2,3,4)])
    return dict(frozen=frozen,rows=rows)


def answers(args,keys,inputs,policy,trace):
    docs={keys[uid]:x for uid,x in items(args.dev,False) if uid in inputs}
    ids=[keys[uid] for uid in inputs]
    for uid,v in inputs.items():
        for slate in v.values():
            e.prompt(next(iter(e.MODELS)),docs[keys[uid]],slate)
    d.require(args.cache is not None and (not args.resume or args.live),'reader cache')
    d.require(not args.prior or trace is not None,'prior panel')
    if args.live and not args.resume:
        args.cache.mkdir(mode=0o700,exist_ok=False)
    e.seal(args.cache,'policy',policy,args.live and not args.resume)
    print('locked reader inputs',d.digest(policy),flush=True)
    idx,signature=readers({'eval':{'mus':ids}},docs,inputs,args.cache/'calls',args.live,args.prior,
                          policy['readers'],len(ids),trace,resume=args.resume)
    gold=rp.h.validation.dev_labels(args.dev,{key.split(':',1)[1] for key in ids})
    rows=[]
    for uid,arms in inputs.items():
        scores={}
        for a in arms:
            scores[a]={}
            for m in e.MODELS:
                text,info=idx[uid,m,a]
                em,f1=e.grade('mus',text,gold[keys[uid].split(':',1)[1]].refs)
                scores[a][m]=dict(info,em=em,f1=f1)
        rows.append(dict(uid=uid,scores=scores))
    return dict(policy=policy,trace=signature,rows=rows)


def main(align,panel,arms):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('support',*PANELS))
    for k in ('dev','plan','routes','out'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--cache',type=Path)
    cli.add_argument('--prior',type=Path)
    cli.add_argument('--live',action='store_true')
    cli.add_argument('--resume',action='store_true')
    args=cli.parse_args()
    routes=read(args.routes)
    slates=align(read(args.plan),routes)
    frozen=d.digest(routes)
    d.require(d.sha(args.dev)==rp.h.validation.DEV,'source')
    with args.dev.open() as f:
        keys={d.digest('musdev:'+r['id']):'musdev:'+r['id'] for r in map(json.loads,f)}
    d.require(list(keys)==list(slates),'development alignment')
    if args.action=='support':
        result=evaluate(args.dev,keys,slates,frozen,arms)
    else:
        result=answers(args,keys,*panel(slates,args.action,frozen))
    e.save(args.out,result)
    print(args.action,d.digest(result),flush=True)


if __name__=='__main__':
    main(align,panel,ARMS)
