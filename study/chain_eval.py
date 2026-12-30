"""Score frozen passage paths and compare variable-size inputs with the original readers."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from main_panel import BASE,N,FROZEN,d,e,read,readers,rp
from chain_encode import items

LENGTH='a01b68cfc526a5fd2cf2171bf9f8e5b5ea59761b6725b120695b85680c5fce26'
ARMS=('local','standalone','fixed','greedy','beam','chain')
READ=('bridge','greedy','fixed','beam','chain')


def align(dev,plan,paths,old):
    d.require(d.digest(plan)==paths['plan'] and d.digest(old)==LENGTH,'ranking drift')
    rankings={}
    docs={}
    with dev.open() as handle:
        keys=['musdev:'+r['id'] for r in map(json.loads,handle)]
    for (uid,item),key,row,b in zip(items(dev,False),keys,paths['rows'],old,strict=True):
        d.require(d.digest(key)==uid==row['uid']==b['uid'] and row['k']==b['k'],'alignment')
        d.require(row['n']==len(item.docs) and set(row['paths'])==set(ARMS),'input drift')
        pred={'bridge':sorted(b['ranked']['bridge'][:b['k']])}
        for a,s in row['paths'].items():
            d.require(len(set(s))==len(s) and 2<=len(s)<=4 and 0<=min(s)<=max(s)<row['n'],'bad evidence')
            d.require(a=='chain' or len(s)==row['k'],'count drift')
            pred[a]=sorted(s)
        rankings[uid]=pred
        docs[key]=item
    d.require(len(rankings)==len(docs)==2417,'development size')
    return rankings,docs


def evaluate(dev,paths,rankings,docs):
    gold=rp.h.validation.dev_labels(dev,{key.split(':',1)[1] for key in docs})
    rows=[]
    for key in docs:
        uid=d.digest(key)
        support=gold[key.split(':',1)[1]].support
        scores={}
        for a,v in rankings[uid].items():
            scores[a]=[int(set(v)==support),2*len(support.intersection(v))/(len(support)+len(v))]
        rows.append(dict(uid=uid,size=len(support),scores=scores))
    for arm in ('bridge',*ARMS):
        print(arm,*[np.round(100*np.mean([r['scores'][arm] for r in rows if not k or r['size']==k],axis=0),3) for k in (0,2,3,4)])
    return dict(frozen=d.digest(paths),rows=rows)


def answers(args,paths,rankings,docs):
    bridge=read(HERE/'bridge_routes.json')
    prior=read(HERE/'bridge_results.json')
    d.require(d.digest(bridge)==FROZEN and d.digest(prior)==BASE,'panel drift')
    by_uid={d.digest(k):k for k in docs}
    keys=[by_uid[r['uid']] for r in bridge['rows'] if r['dataset']=='mus' and r['i']<N]
    d.require(len(set(keys))==N,'reader sample')
    inputs={d.digest(k):{a:rankings[d.digest(k)][a] for a in READ} for k in keys}
    if args.live:
        args.cache.mkdir(mode=0o700,exist_ok=False)
    policy=dict(predictions=d.digest(paths),prior=BASE,readers=READ,inputs=d.digest(inputs),endpoint='Mean answer F1, Chain versus learned-size Bridge on 64 MuSiQue questions')
    e.seal(args.cache,'policy',policy,args.live)
    ix,trace=readers({'eval':{'mus':keys}},docs,inputs,args.cache/'calls',args.live,args.prior,READ,N,prior['trace'])
    gold=rp.h.validation.dev_labels(args.dev,{key.split(':',1)[1] for key in keys})
    rows=[]
    for key in keys:
        uid=d.digest(key)
        scores={}
        for a in READ:
            scores[a]={}
            for m in e.MODELS:
                answer,meta=ix[uid,m,a]
                em,f1=e.grade('mus',answer,gold[key.split(':',1)[1]].refs)
                scores[a][m]=dict(meta,em=em,f1=f1)
        rows.append(dict(uid=uid,scores=scores))
    return dict(policy=policy,models=e.MODELS,options=e.OPTIONS,trace=trace,rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('support','answers'))
    for name in ('dev','search','length','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--cache',type=Path)
    cli.add_argument('--prior',type=Path)
    cli.add_argument('--live',action='store_true')
    args=cli.parse_args()
    plan=read(args.search/'plan.json')
    paths=read(args.search/'routes.json')
    rankings,docs=align(args.dev,plan,paths,read(args.length))
    if args.action=='support':
        result=evaluate(args.dev,paths,rankings,docs)
    else:
        d.require(args.cache is not None,'need --cache')
        result=answers(args,paths,rankings,docs)
    e.save(args.output,result)
    print(args.action,d.digest(result))
