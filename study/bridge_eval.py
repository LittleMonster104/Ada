"""Evaluate frozen star routes. Only --live sends prompts to loopback."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bridge_panel import allocate, rp, d, e, read
from bridge_messages import PLAN
from compare_routes import readers

N=64


def evaluate(args):
    paths=dict(hot=args.hot,mus=args.mus)
    plan,items,overlap=allocate(paths,args.hd,args.md)
    frozen=read(args.routes)
    d.require(frozen['plan']==d.digest(plan)==PLAN,'panel drift')
    methods=tuple(sorted(frozen['rows'][0]['slates']))
    groups={n:plan['eval'][n] for n in d.SOURCES}
    ranks={}
    keys=sum(groups.values(),[])
    for k,r in zip(keys,frozen['rows'],strict=True):
        uid=d.digest(k)
        d.require(uid==r['uid'] and groups[r['dataset']][r['i']]==k and overlap[uid]==r['overlap'],'order')
        d.require(set(r['slates'])==set(methods),'methods')
        d.require(all(len(s)==4 and s==sorted(set(s)) and 0<=s[0]<=s[-1]<len(items[k].docs) for s in r['slates'].values()),'budget')
        ranks[uid]=r['slates']
    if args.live:
        args.cache.mkdir(mode=0o700,exist_ok=False)
    e.seal(args.cache,'experiment',dict(frozen=d.digest(frozen),n=N,endpoint=frozen['endpoint']),args.live)
    index,trace=readers({'eval':groups},items,ranks,args.cache/'calls',args.live,None,methods,limit=N)
    hot=dict(rp.hot_rows(args.hd,True))
    mus=rp.h.validation.dev_labels(args.md,{k.split(':',1)[1] for k in groups['mus']})
    rows=[]
    for k,r in zip(keys,frozen['rows'],strict=True):
        n=r['dataset']
        gold=(hot if n=='hot' else mus)[k.split(':',1)[1]]
        scores={}
        for method,s in ranks[r['uid']].items():
            info=scores[method]=dict(recall=e.hit(s,gold))
            if r['i']<N:
                for m in e.MODELS:
                    ans,meta=index[r['uid'],m,method]
                    em,f1=e.grade(n,ans,gold.refs)
                    info[m]=dict(meta,em=em,f1=f1)
        old=set(r['overlap']['historical'])
        repeats=any(d.digest(['b',d.norm(items[k].docs[j][1])]) in old for j in gold.support)
        rows.append(dict(uid=r['uid'],dataset=n,i=r['i'],repeated_support=repeats,scores=scores))
    return dict(frozen=d.digest(frozen),trace=trace,models=e.MODELS,options=e.OPTIONS,rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('hot','mus','hd','md','routes','cache','output'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--live',action='store_true')
    result_args=cli.parse_args()
    result=evaluate(result_args)
    e.save(result_args.output,result)
    print(d.digest(result))
