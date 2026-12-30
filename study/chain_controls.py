"""Post hoc sender controls: keep all message values and change only their mixing weights."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from chain_eval import items,rp,d,e,read

SOURCE='35e0a92c67d89988b527b070bc7b9b87547623074020878901b0e68124e134a6'
CONTROLS=('recent','uniform')


def mix(logits,mode):
    if mode=='uniform':
        logits[...,0]=0
    elif mode=='recent':
        logits[:,:-1,:,0]=-float('inf')
    else:
        d.require(mode=='beam','unknown sender mode')
    return logits


def freeze(args,original):
    import chain_search as cs
    cs.torch.set_num_threads(4)
    cs.torch.use_deterministic_algorithms(True)
    plan=read(args.search/'plan.json')
    d.require(d.digest(plan)==original['plan'] and d.sha(cs.__file__)==plan['code'],'search plan')
    ids,data=cs.cf.load(args.features,False)
    docs=list(items(args.dev,False))
    d.require(ids==[k for k,x in docs]==[r['uid'] for r in original['rows']],'question alignment')
    external=cs.dev_advice(docs,args.full_cache)
    d.require(d.digest([v.tolist() for v in external])==original['advice'],'external features')
    net=cs.model.fetch(args.model,'full',args.features)
    rows=[dict(uid=r['uid'],paths={}) for r in original['rows']]
    for mode in ('beam',*CONTROLS):
        # Intervene before softmax so neural messages and conditional logits use identical weights.
        hook=net.link.register_forward_hook(lambda module,inputs,out:mix(out,mode))
        for pos in range(0,len(ids),128):
            sl=slice(pos,pos+128)
            batch=[cs.torch.from_numpy(x[sl]) for x in data]
            paths,_=cs.search(net,batch,[a[sl] for a in external],plan['choice']['weights'])
            seq=cs.select(paths,[r['k'] for r in original['rows'][sl]])
            for r,base,v in zip(rows[sl],original['rows'][sl],seq,strict=True):
                if mode=='beam' or base['k']==2:
                    d.require(v==base['paths']['beam'],'reproduction drift')
                if mode!='beam':
                    r['paths'][mode]=v
        hook.remove()
    return dict(original=SOURCE,code=d.sha(__file__),rows=rows)


def evaluate(train,dev,paths):
    known={d.norm(b) for _,x in items(train,True) for t,b in x.docs}
    with dev.open() as f:
        keys=[r['id'] for r in map(json.loads,f)]
    truth=rp.h.validation.dev_labels(dev,set(keys))
    rows=[]
    for key,(uid,item),row in zip(keys,items(dev,False),paths['rows'],strict=True):
        d.require(row['uid']==uid==d.digest('musdev:'+key),'row order')
        gold=truth[key].support
        repeat=any(d.norm(item.docs[j][1]) in known for j in gold)
        scores={a:[int(set(v)==gold),2*len(gold.intersection(v))/(len(gold)+len(v))] for a,v in row['paths'].items()}
        rows.append(dict(uid=uid,repeat=repeat,scores=scores))
    return dict(frozen=d.digest(paths),rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('train','dev','features','model','full_cache','search','out'):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    original=read(args.search/'routes.json')
    d.require(d.digest(original)==SOURCE,'original rankings')
    args.out.mkdir(mode=0o700,exist_ok=False)
    paths=freeze(args,original)
    e.save(args.out/'routes.json',paths)
    print('locked',d.digest(paths),flush=True)
    result=evaluate(args.train,args.dev,read(args.out/'routes.json'))
    e.save(args.out/'results.json',result)
    for a in CONTROLS:
        print(a,np.mean([r['scores'][a] for r in result['rows']],axis=0)*100)
    print(d.digest(result))
