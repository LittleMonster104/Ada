"""Paired answer effects of sender weighting, including every MuSiQue development question."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from chain_report import DIGESTS
from chain_eval import items,rp,readers,e,read,d

MODES=('beam','uniform')
ENDPOINT='Mean of the two answer F1 differences, learned minus uniform sender weights at common text count, all 2417.'


def contrasts(base,controls):
    d.require(d.digest(base)==DIGESTS['routes'] and d.digest(controls)==DIGESTS['controls'],'frozen rankings')
    changes={}
    for x,y in zip(base['rows'],controls['rows'],strict=True):
        d.require(x['uid']==y['uid'],'ranking alignment')
        a,b=sorted(x['paths']['beam']),sorted(y['paths']['uniform'])
        d.require(len(a)==len(b)==x['k'] and (a==b or x['k']>=3),'matched count')
        if a!=b:
            changes[x['uid']]=dict(beam=a,uniform=b)
    d.require(len(changes)==290,'active set')
    return changes


def run(args):
    changes=contrasts(read(HERE/'chain_routes.json'),read(HERE/'chain_controls.json'))
    with args.dev.open() as f:
        keys=['musdev:'+r['id'] for r in map(json.loads,f)]
    docs={}
    for key,(uid,x) in zip(keys,items(args.dev,False),strict=True):
        d.require(uid==d.digest(key),'question alignment')
        if uid in changes:
            for slate in changes[uid].values():
                e.prompt(next(iter(e.MODELS)),x,slate)
            docs[key]=x
    d.require([d.digest(k) for k in docs]==list(changes),'input alignment')
    prior=read(HERE/'chain_answers.json')
    d.require(d.digest(prior)==DIGESTS['answers'],'previous answers')
    meta=dict(endpoint=ENDPOINT,questions=d.digest([d.digest(k) for k in keys]),inputs=d.digest(changes),
              prior=DIGESTS['answers'],models=e.MODELS,options=e.OPTIONS)
    d.require(not args.resume or (args.live and args.prior and args.cache.is_dir()),'resume the interrupted live run with its prior cache')
    if args.live and not args.resume:
        args.cache.mkdir(mode=0o700,exist_ok=False)
    e.seal(args.cache,'policy',meta,args.live and not args.resume)
    ids=list(docs)
    index,trace=readers({'eval':{'mus':ids}},docs,changes,args.cache/'calls',args.live,args.prior,MODES,len(ids),prior['trace'],resume=args.resume)
    labels=rp.h.validation.dev_labels(args.dev,{k.split(':',1)[1] for k in ids})
    rows=[]
    for k in ids:
        uid=d.digest(k)
        scores={}
        for a in MODES:
            scores[a]={}
            for m in e.MODELS:
                value,info=index[uid,m,a]
                em,f1=e.grade('mus',value,labels[k.split(':',1)[1]].refs)
                scores[a][m]=dict(info,em=em,f1=f1)
        rows.append(dict(uid=uid,scores=scores))
    e.save(args.output,dict(policy=meta,trace=trace,rows=rows))
    print('completed',len(rows),trace,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('dev','cache','output'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--prior',type=Path)
    cli.add_argument('--live',action='store_true')
    cli.add_argument('--resume',action='store_true')
    run(cli.parse_args())
