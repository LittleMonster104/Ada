"""Post-scoring dependence checks. No grouping field is provided to a predictor."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from chain_encode import d,e,DEV
from compare_routes import read


def group_ids(train,dev):
    d.require(d.sha(train)==d.SOURCES['mus'] and d.sha(dev)==DEV,'source drift')
    seen=set()
    roots=set()
    supports=set()
    with train.open() as f:
        for r in map(json.loads,f):
            seen.add(d.norm(r['question']))
            roots.update(str(x['id']) for x in r['question_decomposition'])
            supports.update(d.norm(p['paragraph_text']) for p in r['paragraphs'] if p['is_supporting'])
    questions,first={},{}
    rows=[]
    with dev.open() as f:
        for r in map(json.loads,f):
            q=d.norm(r['question'])
            steps=r['question_decomposition']
            d.require(q not in seen and not any(str(x['id']) in roots for x in steps),'training question overlap')
            d.require(not any(d.norm(p['paragraph_text']) in supports for p in r['paragraphs'] if p['is_supporting']),'support overlap')
            rows.append(dict(uid=d.digest('musdev:'+r['id']),question_group=questions.setdefault(q,len(questions)),
                             root_group=first.setdefault(steps[0]['id'],len(first))))
    return rows


def intervals(delta,groups):
    sizes=np.bincount(groups)
    totals=np.zeros((len(sizes),delta.shape[1]))
    np.add.at(totals,groups,delta)
    rng=np.random.default_rng(d.SEED)
    draws=[]
    for _ in range(100):
        idx=rng.integers(len(sizes),size=(100,len(sizes)))
        draws.append(totals[idx].sum(1)/sizes[idx].sum(1,keepdims=True))
    return dict(n=len(sizes),largest=int(sizes.max()),ci=np.quantile(np.concatenate(draws),[.025,.975],axis=0).T.tolist())


def sensitivity(rows,base,extra):
    delta=[]
    for group,x,y in zip(rows,base,extra,strict=True):
        d.require(x['uid']==y['uid']==group['uid'],'group drift')
        scores=x['scores']|y['scores']
        delta.append(np.concatenate([np.subtract(scores[a],scores[b]) for a,b in [('beam','uniform'),('chain','bridge')]]))
    return {k:intervals(np.array(delta),[r[k] for r in rows]) for k in ('question_group','root_group')}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('train','dev','out'):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    rows=group_ids(args.train,args.dev)
    e.save(args.out,rows)
    print(d.digest(rows))
    print(sensitivity(rows,read(HERE/'chain_support.json')['rows'],read(HERE/'chain_comparisons.json')['rows']))
