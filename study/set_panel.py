"""Training-only calibration grouped by subquestion, with equal length strata."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import panel as d
import experiment as e
from compare_routes import read


def partition(train):
    d.require(d.sha(train)==d.SOURCES['mus'],'training file')
    rows=[]
    freq=Counter()
    with train.open() as f:
        for r in map(json.loads,f):
            q=d.norm(r['question'])
            roots={p['id'] for p in r['question_decomposition']}
            rows.append((q,roots,len(roots),d.digest(['long',q])))
            freq.update(roots)
    selected,seen,used=set(),set(),set()
    for n in (4,3,2):
        pool=sorted((i for i,r in enumerate(rows) if r[2]==n),key=lambda i:rows[i][3])
        for j in range(128):
            available=(i for i in pool if rows[i][0] not in seen)
            i=next(available) if j<16 else min(available,key=lambda i:sum(freq[k] for k in rows[i][1]-used))
            selected.add(i)
            seen.add(rows[i][0])
            used.update(rows[i][1])
    fit=[i for i,(q,roots,n,key) in enumerate(rows) if q not in seen and not (roots&used)]
    valid=sorted(selected)
    d.require(len(rows)==19938 and len(seen)==384 and all(sum(rows[i][2]==n for i in valid)==128 for n in (2,3,4)),'split')
    hist=[sum(rows[i][2]==n for i in fit) for n in (2,3,4)]
    meta=dict(split=d.digest([fit,valid]),fit=hist,validation=[128]*3,blocked=len(used),source=d.SOURCES['mus'])
    return np.array(fit),np.array(valid),meta


def scores(args):
    import bridge_messages as bm
    import bridge_panel as bp
    _,valid,meta=partition(args.train)
    keep=set(valid.tolist())
    items={'mus:'+k:x for i,(k,(x,_)) in enumerate(d.rows('mus',args.train)) if i in keep}
    keys=list(items)
    d.require(len(keys)==384,'calibration sample')
    args.out.mkdir(mode=0o700,exist_ok=False)
    print('training split',meta,flush=True)
    raw=bp.encode(items,keys,args.bge,args.bge/'model.safetensors',True,args.device)
    e.save(args.out/'direct.json',raw)
    messages={k:bm.messages(items[k],raw[d.digest(k)]) for k in keys}
    conditional=bp.encode(items,keys,args.bge,args.bge/'model.safetensors',True,args.device,messages)
    result=dict(split=meta,model=bp.BGE,raw=raw,conditional=conditional)
    e.save(args.out/'scores.json',result)
    print(d.digest(result),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('train','bge','out'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--device',choices=('mps','cpu'),default='mps')
    scores(cli.parse_args())
