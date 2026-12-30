"""Re-evaluate the original routing controls on the frozen Bridge panel."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bridge_panel import allocate, rp, d, e, read
from bridge_report import FROZEN, N, PLAN
from compare_routes import readers, METHODS

BASE = 'd097b969374365d186292f3c0df1a60257d1ff3782deeab777ae55fa0fb536b6'
EXTRA = tuple(a for a in METHODS if a != 'dense')


def freeze(paths, plan, items):
    import hybrid as h
    h.torch.set_num_threads(1)
    gold = d.references(paths, plan['fit'])
    rows = []
    for name in d.SOURCES:
        fit, test = plan['fit'][name], plan['eval'][name]
        data = {k:h.graph.inputs(items[k]) for k in fit+test}
        policy = e.fit({k:data[k][0].variants('sentence') for k in fit},gold)
        routes = h.control_routes([data[k] for k in fit], [gold[k] for k in fit], [data[k] for k in test])
        for i,k in enumerate(test):
            ix = data[k][0]
            record = ix.variants('sentence')
            pick = e.decide(record['x'],policy)
            slates = dict(direct=record['slates']['direct'],bm25=h.controls(ix)['bm25'],adaptive=record['slates'][f'p{pick}'])
            links = {a:v[i] for a,v in routes.items()}
            for a,route in links.items():
                slates[a] = h.graph.retrieve(data[k],[route])[0]
            rows.append(dict(uid=d.digest(k),dataset=name,i=i,slates=slates,links=links))
    return dict(plan=PLAN,bridge=FROZEN,rows=rows)


def evaluate(args,plan,items):
    pred = read(args.routes)
    old = read(HERE/'bridge_routes.json')
    prior = read(HERE/'bridge_results.json')
    d.require(pred['plan']==PLAN and pred['bridge']==d.digest(old)==FROZEN and d.digest(prior)==BASE,'source drift')
    groups = {n:plan['eval'][n] for n in d.SOURCES}
    keys = sum(groups.values(),[])
    rankings = {}
    for k,r,prev in zip(keys,pred['rows'],old['rows'],strict=True):
        d.require(d.digest(k)==r['uid']==prev['uid'] and groups[r['dataset']][r['i']]==k,'row order')
        d.require(set(r['slates'])==set(EXTRA),'methods')
        d.require(all(len(s)==4 and sorted(set(s))==s and 0<=s[0]<=s[-1]<len(items[k].docs) for s in r['slates'].values()),'slates')
        rankings[r['uid']] = r['slates']
    if args.live:
        args.cache.mkdir(mode=0o700,exist_ok=False)
    e.seal(args.cache,'policy',dict(predictions=d.digest(pred),prior=BASE,read=N),args.live)
    index,trace = readers({'eval':groups},items,rankings,args.cache/'calls',args.live,args.prior,EXTRA,N,prior['trace'])
    refs = {'hot':dict(rp.hot_rows(args.hd,True)), 'mus':rp.h.validation.dev_labels(args.md,{k.split(':',1)[1] for k in groups['mus']})}
    rows = []
    for k,row in zip(keys,pred['rows'],strict=True):
        n = row['dataset']
        gold = refs[n][k.split(':',1)[1]]
        scores = {}
        for a,s in row['slates'].items():
            v = scores[a] = dict(recall=e.hit(s,gold))
            if row['i']<N:
                for model in e.MODELS:
                    answer,meta = index[row['uid'],model,a]
                    em,f1 = e.grade(n,answer,gold.refs)
                    v[model] = dict(meta,em=em,f1=f1)
        rows.append(dict(uid=row['uid'],i=row['i'],dataset=n,scores=scores))
    return dict(frozen=d.digest(pred),base=BASE,models=e.MODELS,options=e.OPTIONS,trace=trace,rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['freeze','evaluate'])
    for key in ('hot','mus','hd','md','output'):
        cli.add_argument(key,type=Path)
    for key in ('routes','cache','prior'):
        cli.add_argument('--'+key,type=Path)
    cli.add_argument('--live',action='store_true')
    args=cli.parse_args()
    paths=dict(hot=args.hot,mus=args.mus)
    panel,items,_=allocate(paths,args.hd,args.md)
    d.require(d.digest(panel)==PLAN,'panel drift')
    if args.stage=='freeze':
        result=freeze(paths,panel,items)
    else:
        d.require(args.cache and args.routes,'need --routes and --cache')
        result=evaluate(args,panel,items)
    e.save(args.output,result)
    print(args.stage,d.digest(result),flush=True)
