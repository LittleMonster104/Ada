"""Certify the top four before requesting all conditional cross-encoder scores."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bridge_panel import read, d, e

LIMIT = 10.


def directions(link):
    # A clipped linear predictor is monotonic in each input, with possibly opposite signs.
    probes = np.eye(33)[26:31]*1e6
    return link(probes) >= link(-probes)


def bounds(features, pairs, known, link, increasing):
    src, dst = np.asarray(pairs).T
    lo = np.where(np.isnan(known),-LIMIT,known)
    hi = np.where(np.isnan(known),LIMIT,known)
    peers = src[:,None]==src[None,:]
    # The sender peak couples unrequested edges to already scored destinations.
    peak_lo = np.where(peers,lo,-np.inf).max(1)
    peak_hi = np.where(peers,hi,-np.inf).max(1)
    rivals = peers & ~np.eye(len(src),dtype=bool)
    other_hi = np.where(rivals,hi,-np.inf).max(1)
    a = features.copy()
    low = np.column_stack((lo,lo-a[:,7],lo-peak_hi,lo>=other_hi,lo*a[:,16]))
    high = np.column_stack((hi,hi-a[:,7],np.minimum(0.,hi-peak_lo),hi>=peak_lo,hi*a[:,16]))
    a[:,26:31] = np.where(increasing,low,high)
    lower = link(a)
    a[:,26:31] = np.where(increasing,high,low)
    upper = link(a)
    return lower,upper


def select(record,model,config,increasing,score):
    x,a,pairs = record
    direct,link = model
    base = direct(x)
    bonus = config['weight']*(x@np.array(config['reader_beta']))
    src,dst = np.asarray(pairs).T
    known = np.full(len(a),np.nan)
    calls = []
    while True:
        lower,upper = bounds(a,pairs,known,link,increasing)
        lo,hi = base.copy(),base.copy()
        np.maximum.at(lo,dst,lower+config['offset'])
        np.maximum.at(hi,dst,upper+config['offset'])
        lo += bonus
        hi += bonus
        order = np.argsort(-lo,kind='stable')
        inside,outside = order[:4],order[4:]
        cutoff = lo[inside[-1]]
        if not len(outside) or hi[outside].max()<cutoff-1e-10 or np.isfinite(known).all():
            return sorted(inside.tolist()),calls
        pending = np.flatnonzero(np.isnan(known))
        targets = np.isin(dst,outside) & (upper+config['offset']+bonus[dst]>=cutoff-1e-10)
        possible = np.isin(src,np.unique(src[targets]))
        priority = upper+config['offset']+bonus[dst]-cutoff
        priority += 100*targets + 10*possible
        batch = pending[np.argsort(-priority[pending],kind='stable')[:2]]
        values = np.asarray(score(batch))
        d.require(values.shape==batch.shape and np.isfinite(values).all(),'invalid cross-encoder scores')
        known[batch] = np.clip(values,-LIMIT,LIMIT)
        calls.append(batch.tolist())


def replay(paths,hd,md):
    import bridge_full as full
    frozen = read(HERE/'bridge_routes.json')
    d.require(d.digest(frozen)==full.FROZEN,'frozen policy')
    cache = read(HERE/'bridge_scores.json')
    inputs = {d.digest(k):x for k,x in full.inputs(hd,md).items()}
    rows = []
    for n in d.SOURCES:
        model,_ = full.fit(paths,n,frozen,cache['train'])
        increasing = directions(model[1])
        config = frozen['params'][n]
        for r in frozen['rows']:
            if r['dataset']!=n:
                continue
            uid = r['uid']
            row = full.document_features(inputs[uid],cache['dense']['scores'][uid])
            direct = cache['eval']['raw']['scores'][uid]
            record = full.b.features(row,direct,[0.]*r['calls'])
            values = np.array(cache['eval']['conditional']['scores'][uid])
            selected,batches = select(record,model,config,increasing,lambda ids:values[ids])
            d.require(np.max(abs(values))<=LIMIT and selected==r['slates']['bridge'],'certificate mismatch')
            rows.append(dict(uid=uid,dataset=n,slate=selected,batches=batches))
        used = [sum(map(len,r['batches'])) for r in rows if r['dataset']==n]
        print(n,len(used),sum(used),np.mean(used),np.median(used),max(used))
    return dict(frozen=full.FROZEN,limit=LIMIT,rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('hot','mus','hd','md','output'):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    result=replay(dict(hot=args.hot,mus=args.mus),args.hd,args.md)
    e.save(args.output,result)
    print(d.digest(result))
