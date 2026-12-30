"""Frozen four-slot routing, label-free controls and a separate post-prediction oracle."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sender_depth import inputs, f, d, e, b, bp, read, decide
from bridge_panel import rp
from chain_encode import items as mus_items

TRAIN='26650cf50234ef5fb2e664ed70bbecdfd87815e6bffc257e068efea5cf7cd316'
ARMS=('bge','prf','independent','first','mean','single','mix','pool','bridge')
GRID=[i/10 for i in range(11)]
PENALTIES=[10,50,200]


def hot_source(path):
    import ijson
    d.require(d.sha(path)==TRAIN,'HotpotQA source changed')
    with path.open('rb') as handle:
        yield from ijson.items(handle,'item')


def holdout(args):
    d.require(d.sha(HERE/'exclude.txt')==d.EXCLUDE,'pilot list')
    used=set((HERE/'exclude.txt').read_text().splitlines())
    previous=set()
    for gen in (d.rows('hot',args.hot), rp.hot_rows(args.hd), d.rows('mus',args.mus),
                ((u,(x,())) for u,x in mus_items(args.md,False))):
        for uid,(item,_) in gen:
            previous.add(uid)
            used.update(d.identifiers(item,()))
    pool=[]
    total=0
    for r in hot_source(args.source):
        total+=1
        if r['_id'] in previous or d.digest(['q',d.norm(r['question'])]) in used:
            continue
        x=d.Item(r['question'],tuple((t,''.join(s)) for t,s in r['context']))
        if len(x.docs)!=10 or not d.eligible(x,True):
            continue
        ids=d.identifiers(x,())
        if not (ids & used):
            pool.append((d.digest(['transfer-fixed-1',r['_id']]),'hotfresh:'+r['_id'],x,ids))
    result={}
    for _,key,x,ids in sorted(pool):
        if not (ids & used):
            used.update(ids)
            result[key]=x
    d.require(total==90447 and len(pool)==689 and len(result)==650,'holdout selection')
    return result


def references(source,keys):
    labels={}
    for r in hot_source(source):
        k='hotfresh:'+r['_id']
        if k in keys:
            titles=[t for t,_ in r['context']]
            g=frozenset(titles.index(t) for t,_ in r['supporting_facts'])
            d.require(len(g)==2,'expected two supports')
            labels[k]=d.Gold(g,())
    d.require(set(labels)==set(keys),'incomplete labels')
    return labels


def pooled(record):
    x,edges,links=record
    aggregate=np.zeros((len(x),4))
    for edge,(_,j) in zip(edges,links,strict=True):
        c=edge[26]
        aggregate[j]+=np.array([1,c,c-x[j,7],c*c])
    aggregate[:,1:]/=np.maximum(1,aggregate[:,:1])
    return np.column_stack((x,aggregate))


def values(record,model,config):
    direct,edges,reader,_=b.channels(record,model,np.array(config['reader_beta']))
    independent=direct+config['weight']*reader
    solos=np.maximum(direct,edges+config['offset'])+config['weight']*reader
    return independent,solos


def fit_controls(paths,n,frozen,train):
    plan,data=d.allocate(paths)
    fit,tune=plan['fit'][n],plan['eval'][n]
    gold=d.references(paths,{n:fit+tune})
    dense=read(HERE/'hybrid_dense.json')['scores'] | read(HERE/'dense_scores.json')['scores']
    records={}
    for k in fit+tune:
        uid=d.digest(k)
        records[k]=b.features(f.document_features(data[k],dense[uid]),train['raw']['scores'][uid],train['conditional']['scores'][uid])
    cfg=frozen['params'][n]
    model=b.train(fit,records,gold,cfg['penalty'])
    solos=[values(records[k],model,cfg)[1] for k in tune]
    X=np.vstack([pooled(records[k]) for k in fit])
    y=np.array([j in gold[k].support for k in fit for j in range(len(data[k].docs))],float)
    pools=[b.logistic(X,y,v) for v in PENALTIES]
    def rate(rows):
        recalls=[e.hit(b.h.top(row),gold[k]) for k,row in zip(tune,rows,strict=True)]
        return [float(np.mean(recalls)),recalls.count(1.)]
    mixing=[rate([w*s[0]+(1-w)*s[1] for s in solos]) for w in GRID]
    weight=GRID[max(range(len(GRID)),key=lambda j:(*mixing[j],GRID[j]))]
    calibration={k:cfg['weight']*(records[k][0]@np.array(cfg['reader_beta'])) for k in tune}
    losses=[rate([head(pooled(records[k]))+calibration[k] for k in tune]) for head in pools]
    index=max(range(len(pools)),key=lambda i:losses[i])
    meta=dict(weight=weight,penalty=PENALTIES[index],mix=mixing,pool=losses,fit=d.digest(fit),tune=d.digest(tune))
    return model,cfg,pools[index],meta


def feedback(ix,raw):
    seeds=np.argsort(-np.array(raw),kind='stable')[:2]
    score=np.array(ix.direct)+.375*sum(np.array([ix.sim(ix.docs[i],doc) for doc in ix.docs]) for i in seeds)
    return b.h.top(score)


def predict(item,raw,cond,dense,trained):
    model,cfg,head,meta=trained
    d.require(len(raw)==len(dense)==len(item.docs) and len(cond)==18 and np.isfinite(raw+cond+dense).all(),'encoder scores')
    base=f.document_features(item,dense)
    record=b.features(base,raw,cond)
    choices=decide(record,model,cfg)['slates']
    local,solos=values(record,model,cfg)
    w=meta['weight']
    choices['mix']=b.h.top(w*solos[0]+(1-w)*solos[1])
    choices['pool']=b.h.top(head(pooled(record))+cfg['weight']*(record[0]@np.array(cfg['reader_beta'])))
    choices['prf']=feedback(base['weighted'][0],raw)
    return dict(slates={a:choices[a] for a in ARMS},local=local.tolist(),upper=solos.max(0).tolist())


def plan(keys,trained):
    return dict(order=[d.digest(k) for k in keys],source=TRAIN,policy=f.FROZEN,controls=trained[-1],budget=4,
                grid=GRID,penalties=PENALTIES,arms=list(ARMS),models=bp.BGE,seed=d.SEED,
                code={n:d.sha(HERE/n) for n in ('matched_routing.py','sender_depth.py','bridge.py','bridge_messages.py','bridge_panel.py','bridge_full.py')},
                primary='HotpotQA held-out training remainder, all eligible: Bridge minus Single complete coverage, two-sided exact paired sign test.',
                secondary='Recall, comparisons against all other arms, 10000 paired question bootstraps; oracle only after predictions.')


def fresh(args):
    keys=holdout(args)
    frozen,train,_=inputs()
    trained=fit_controls(dict(hot=args.hot,mus=args.mus),'hot',frozen,train)
    settings=plan(keys,trained)
    if args.encode:
        args.work.mkdir(mode=0o700,exist_ok=False)
    e.seal(args.work,'plan',settings,args.encode)
    print('frozen',d.digest(settings),len(keys),trained[-1]['weight'],trained[-1]['penalty'],flush=True)
    if args.encode:
        batch=list(keys)
        raw=bp.encode(keys,batch,args.bge,args.bge/'model.safetensors',True,'mps')
        e.save(args.work/'raw.json',raw)
        messages={k:b.bm.messages(x,raw[d.digest(k)]) for k,x in keys.items()}
        cond=bp.encode(keys,batch,args.bge,args.bge/'model.safetensors',True,'mps',messages)
        e.save(args.work/'conditional.json',cond)
        dense=bp.encode(keys,batch,args.config,args.weights,False,'cpu')
        e.save(args.work/'dense.json',dense)
    batches=[read(args.work/(s+'.json')) for s in ('raw','conditional','dense')]
    d.require(all(set(v)==set(settings['order']) for v in batches),'cache mismatch')
    rows=[]
    for k,item in keys.items():
        uid=d.digest(k)
        rows.append(dict(uid=uid,**predict(item,*(v[uid] for v in batches),trained)))
    locked=dict(rows=rows,plan=d.digest(settings),scores=d.digest(batches))
    e.seal(args.work,'predictions',locked,args.encode)
    print('locked',d.digest(locked),flush=True)
    labels=references(args.source,keys)
    return dict(plan=settings,predictions=locked,gold={d.digest(k):sorted(v.support) for k,v in labels.items()})


def compare_existing(args):
    frozen,train,_=inputs()
    paths=dict(hot=args.hot,mus=args.mus)
    fits={n:fit_controls(paths,n,frozen,train) for n in d.SOURCES}
    cache=read(HERE/'bridge_scores.json')
    dev={d.digest(k):v for k,v in f.inputs(args.hd,args.md).items()}
    main={r['uid']:r for r in frozen['rows']}
    previous=read(HERE/'depth_dev.json')
    trial=read(HERE/'depth_trial.json')
    d.require(d.digest(previous)=='6b2f3431d480949219fbea5f3f524889697db3ac033c47c8676ead50143043f2' and
              d.digest(trial)=='7d6c55fc27d79013fc332b6831a6e220a803f01cc1903991da57cf806003bce9','earlier data')
    extra={}
    for n in d.SOURCES:
        for uid,row in main.items():
            if row['dataset']!=n:
                continue
            pred=predict(dev[uid],cache['eval']['raw']['scores'][uid],cache['eval']['conditional']['scores'][uid],cache['dense']['scores'][uid],fits[n])
            d.require(all(pred['slates'][a]==row['slates']['broadcast' if a=='mean' else a] for a in ('first','mean','bridge','independent','bge')),'main mismatch')
            extra[uid]=pred
    for pos in range(0,2417,512):
        batches=[]
        for tag in ('raw','conditional','dense'):
            rec=read(args.full/f'mus-{pos:04d}-{tag}.json')
            d.require(d.digest(rec['data'])==rec['sha'],'development cache')
            batches.append(rec['data'])
        for row in previous['rows'][pos:pos+512]:
            uid=row['uid']
            if uid in main:
                continue
            extra[uid]=predict(dev[uid],*(v[uid] for v in batches),fits['mus'])
            d.require(all(extra[uid]['slates'][a]==row['slates'][a] for a in ('bridge','mean','single','first')),'previous mismatch')
    batches=[read(args.trial/(s+'.json')) for s in ('raw','conditional','dense')]
    d.require(d.digest(batches)==trial['predictions']['scores'],'trial cache')
    for uid,item in mus_items(args.mus,True):
        if uid in trial['gold']:
            extra[uid]=predict(item,*(v[uid] for v in batches),fits['mus'])
    for row in trial['predictions']['rows']:
        d.require(all(extra[row['uid']]['slates'][a]==row['slates'][a] for a in ('bridge','mean','single','first')),'trial mismatch')
    hgold={d.digest('hotdev:'+uid):sorted(g.support) for uid,g in rp.hot_rows(args.hd,True) if d.digest('hotdev:'+uid) in main}
    gold=hgold|previous['gold']|trial['gold']
    d.require(set(extra)==set(gold) and len(extra)==2973,'comparison coverage')
    return dict(rows=extra, gold=gold, controls={n:t[-1] for n,t in fits.items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(required=True)
    for mode,fn,fields in [('fresh',fresh,('source','work')),('existing',compare_existing,('full','trial'))]:
        sub=modes.add_parser(mode)
        for name in ('hot','mus','hd','md',*fields,'output'):
            sub.add_argument(name,type=Path)
        if mode=='fresh':
            sub.add_argument('--encode',action='store_true')
            for key in ('bge','config','weights'):
                sub.add_argument('--'+key,type=Path)
        sub.set_defaults(run=fn)
    args=cli.parse_args()
    result=args.run(args)
    e.save(args.output,result)
    print('complete',d.digest(result))
