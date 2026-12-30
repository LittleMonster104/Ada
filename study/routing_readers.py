"""Expand the sender comparison to both complete 256-question panels, with fixed inputs."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sender_depth import inputs, f, d, e, read, b, decide
from bridge_panel import rp
from compare_routes import readers

ARMS = ('bridge','first','single','mean')
BASE = 'd097b969374365d186292f3c0df1a60257d1ff3782deeab777ae55fa0fb536b6'


def components(items, keys):
    parent = list(range(len(keys)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for i,k in enumerate(keys):
        for _,body in items[k].docs:
            j = owners.setdefault(d.norm(body),i)
            parent[find(i)] = find(j)
    groups = {}
    return [groups.setdefault(find(i),len(groups)) for i in range(len(keys))]


def prepare(args):
    frozen, train, _ = inputs()
    raw = read(HERE/'bridge_scores.json')
    prior = read(HERE/'bridge_results.json')
    d.require(d.digest(prior)==BASE,'reader panel drift')
    model,_ = f.fit(dict(hot=args.hot,mus=args.mus),'hot',frozen,train)
    dev = read(HERE/'depth_dev.json')
    d.require(d.digest(dev)=='6b2f3431d480949219fbea5f3f524889697db3ac033c47c8676ead50143043f2','MuSiQue slates')
    mus = {r['uid']:r['slates'] for r in dev['rows']}
    items = f.inputs(args.hd,args.md)
    lookup = {d.digest(k):k for k in items}
    slates, groups = {}, {'hot':[],'mus':[]}
    for row in frozen['rows']:
        uid, n = row['uid'], row['dataset']
        key = lookup[uid]
        groups[n].append(key)
        if n=='hot':
            base = f.document_features(items[key],raw['dense']['scores'][uid])
            rec = b.features(base,raw['eval']['raw']['scores'][uid],raw['eval']['conditional']['scores'][uid])
            choices = decide(rec,model,frozen['params']['hot'])['slates']
        else:
            choices = mus[uid]
        for a in ('first','bridge','mean'):
            d.require(row['slates']['broadcast' if a=='mean' else a]==choices[a],'original choices')
        slates[uid] = {a:choices[a] for a in ARMS}
    blocks = {n:components(items,ks) for n,ks in groups.items()}
    policy = dict(source=f.FROZEN,slates=d.digest(slates),methods=list(ARMS),models=e.MODELS,options=e.OPTIONS,
                  n=256, groups=blocks, primary='Mean answer F1: Bridge minus Single, paired within question and corpus.',
                  secondary='First, Mean, EM, validity, common valid questions, shared-passage components; earlier 64 included.')
    return items,groups,slates,policy,prior


def run(args):
    items,groups,slates,policy,prior = prepare(args)
    new = args.live and not args.resume
    if new:
        args.cache.mkdir(mode=0o700,exist_ok=False)
    e.seal(args.cache,'plan',policy,new)
    print('reader plan',d.digest(policy),{n:len(set(g)) for n,g in policy['groups'].items()},flush=True)
    ix,trace = readers({'eval':groups},items,slates,args.cache/'calls',args.live,args.prior,ARMS,256,prior['trace'],args.resume)
    refs = {'hot':dict(rp.hot_rows(args.hd,True)), 'mus':rp.h.validation.dev_labels(args.md,{k.split(':',1)[1] for k in groups['mus']})}
    before = {r['uid']:r for r in prior['rows']}
    rows = []
    for n,keys in groups.items():
        for i,k in enumerate(keys):
            u = d.digest(k)
            gold = refs[n][k.split(':',1)[1]]
            scores = {}
            for a in ARMS:
                scores[a] = dict(recall=e.hit(slates[u][a],gold))
                for m in e.MODELS:
                    answer, meta = ix[u,m,a]
                    em,f1 = e.grade(n,answer,gold.refs)
                    scores[a][m] = dict(em=em,f1=f1,**meta)
                    if args.prior and i<64 and a!='single':
                        old = before[u]['scores']['broadcast' if a=='mean' else a][m]
                        d.require(all(scores[a][m][v]==old[v] for v in ('em','f1','invalid')),'prior score mismatch')
            rows.append(dict(dataset=n,uid=u,i=i,slates=slates[u],scores=scores))
    return dict(plan=policy,rows=rows,trace=trace)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('hot','mus','hd','md','cache','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--live',action='store_true')
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--prior',type=Path)
    args=cli.parse_args()
    result=run(args)
    e.save(args.output,result)
    print('answer record',d.digest(result))
