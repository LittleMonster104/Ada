"""Score locked MuSiQue sets and run two separate, paired reader panels."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from chain_eval import items,rp,readers,e,read,d,N
from chain_report import DIGESTS

PLAN='b2365ae1f02c79fa7febfbc8fe3a1a64ea895e6d2fc086ff21dc331b5ae22d51'
ROUTES='4bdd18e22de9223a07f52c93db89e53eaac00c84ca190f2c885c1a597a653833'
EFFECT='e315c1f5085ea5ea6118ae2a227dc26946bcf78455ae85d208d3e8f751c3357a'
ARMS=('chain','size','rank','joint','uniform','no_pair','no_path','pure_rank','neural','set')
PANELS={'answers':(ARMS,'chain_answers',DIGESTS['answers']),'changed':(('chain','set'),'chain_effect',EFFECT)}


def align(plan,routes):
    d.require(d.digest(plan)==routes['plan']==PLAN and d.digest(routes)==ROUTES,'set rankings drift')
    chain=read(HERE/'chain_routes.json')
    d.require(d.digest(chain)==DIGESTS['routes'],'chain drift')
    slates={}
    for x,b in zip(routes['rows'],chain['rows'],strict=True):
        uid=x['uid']
        s=x['sets']
        d.require(uid==b['uid'] and x['n']==b['n'] and uid not in slates,'question alignment')
        d.require(set(s)==set(ARMS) and s['chain']==sorted(b['paths']['chain']),'baseline')
        for a,v in s.items():
            d.require(v==sorted(set(v)) and 2<=len(v)<=4 and 0<=v[0]<=v[-1]<x['n'],'invalid set')
            if a!='neural':
                ref='chain' if a in ('chain','rank','joint') else 'set'
                d.require(len(v)==len(s[ref]),'count control')
        if len(s['chain'])==len(s['set']):
            d.require(s['chain']==s['size'] and s['rank']==s['set'] and s['joint']==s['pure_rank'],'fixed-size ranking')
        slates[uid]=s
    d.require(len(slates)==2417,'development size')
    return slates


def panel(slates,tag):
    arms,name,expected=PANELS[tag]
    prior=read(HERE/(name+'.json'))
    d.require(d.digest(prior)==expected,'prior reader scores')
    if tag=='answers':
        ids=[x['uid'] for x in prior['rows']]
        d.require(len(set(ids))==N,'reader panel')
    else:
        changed=[uid for uid,v in slates.items() if v['chain']!=v['set']]
        d.require(len(changed)==903,'active population')
        ids=sorted(changed,key=lambda uid:d.digest(['set-delta',uid]))[:128]
    inputs={uid:{a:slates[uid][a] for a in arms} for uid in ids}
    policy=dict(panel=tag,predictions=ROUTES,prior=expected,readers=list(arms),questions=d.digest(ids),inputs=d.digest(inputs),
                endpoint='Mean paired answer F1, Set minus Chain',models=e.MODELS,options=e.OPTIONS)
    return inputs,policy,prior['trace']


def evaluate(dev,keys,slates):
    gold=rp.h.validation.dev_labels(dev,{key.split(':',1)[1] for key in keys.values()})
    rows=[]
    for uid,sets in slates.items():
        support=gold[keys[uid].split(':',1)[1]].support
        scores={a:[int(set(s)==support),2*len(support.intersection(s))/(len(s)+len(support))] for a,s in sets.items()}
        rows.append(dict(uid=uid,size=len(support),scores=scores))
    for a in ARMS:
        print(a,*[np.round(100*np.mean([r['scores'][a] for r in rows if not k or r['size']==k],axis=0),3) for k in (0,2,3,4)])
    return dict(frozen=ROUTES,rows=rows)


def answers(args,keys,slates):
    inputs,policy,trace=panel(slates,args.action)
    docs={keys[uid]:x for uid,x in items(args.dev,False) if uid in inputs}
    ids=[keys[uid] for uid in inputs]
    for uid,v in inputs.items():
        for s in v.values():
            e.prompt(next(iter(e.MODELS)),docs[keys[uid]],s)
    d.require(not args.resume or args.live,'resume requires live inference')
    d.require(args.cache is not None,'reader cache')
    if args.live and not args.resume:
        args.cache.mkdir(mode=0o700,exist_ok=False)
    e.seal(args.cache,'policy',policy,args.live and not args.resume)
    print('frozen',args.action,d.digest(policy),flush=True)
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


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('support',*PANELS))
    for k in ('dev','plan','routes','output'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--cache',type=Path)
    cli.add_argument('--prior',type=Path)
    cli.add_argument('--live',action='store_true')
    cli.add_argument('--resume',action='store_true')
    args=cli.parse_args()
    slates=align(read(args.plan),read(args.routes))
    d.require(d.sha(args.dev)==rp.h.validation.DEV,'development source')
    with args.dev.open() as f:
        keys={d.digest('musdev:'+r['id']):'musdev:'+r['id'] for r in map(json.loads,f)}
    d.require(list(keys)==list(slates),'development order')
    result=evaluate(args.dev,keys,slates) if args.action=='support' else answers(args,keys,slates)
    e.save(args.output,result)
    print(args.action,d.digest(result),flush=True)
