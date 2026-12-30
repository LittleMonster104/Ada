"""Full development retrieval. Score a variable-size support set without a gold hop count."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import bridge as b
import bridge_panel as bp
from bridge_panel import d,e,read,rp
from bridge_report import FROZEN


def inputs(hd,md):
    d.require(d.sha(md)==rp.h.validation.DEV,'MuSiQue drift')
    items={}
    with md.open() as f:
        for line in f:
            r=json.loads(line)
            items['musdev:'+r['id']]=d.Item(r['question'],tuple((p['title'],p['paragraph_text']) for p in r['paragraphs']))
    d.require(len(items)==2417,'MuSiQue size')
    items.update({'hotdev:'+k:x for k,(x,_) in rp.hot_rows(hd)})
    d.require(len(items)==9822,'HotpotQA size')
    return items


def support(scores,threshold):
    order=np.argsort(-scores,kind='stable')[:4]
    return sorted(int(j) for pos,j in enumerate(order) if pos<2 or scores[j]>=threshold)


def rating(pred,gold):
    a=set(pred)
    targets=gold.support
    return [int(a==targets),2*len(a & targets)/(len(a)+len(targets))]


def rank(record,model,params):
    direct,edges,reader,_=b.channels(record,model,np.array(params['reader_beta']))
    bonus=params['weight']*reader
    return dict(bge=record[0][:,7],independent=direct+bonus,
                first=np.maximum(direct,edges[0]+params['offset'])+bonus,
                bridge=np.maximum(direct,edges.max(0)+params['offset'])+bonus)


def fit(paths,corpus,frozen,cache):
    plan,items=d.allocate(paths)
    fit,tune=plan['fit'][corpus],plan['eval'][corpus]
    gold=d.references(paths,{corpus:fit+tune})
    dense=read(HERE/'hybrid_dense.json')['scores'] | read(HERE/'dense_scores.json')['scores']
    records={}
    for k in fit+tune:
        uid=d.digest(k)
        row=b.h.features(items[k],dense[uid])
        records[k]=b.features(row,cache['raw']['scores'][uid],cache['conditional']['scores'][uid])
    config=frozen['params'][corpus]
    model=b.train(fit,records,gold,config['penalty'])
    predictions=[rank(records[k],model,config) for k in tune]
    thresholds={}
    for arm in predictions[0]:
        def objective(t):
            trial=np.array([rating(support(p[arm],t),gold[k]) for k,p in zip(tune,predictions)])
            return (*trial.mean(0),t)
        thresholds[arm]=float(max(np.arange(-12,12.5,.5),key=objective)) if corpus=='mus' else 1e6
    return model,thresholds


def document_features(item,dense):
    # Bridge uses only these columns, not the hybrid graph's two-seed expansion features.
    ix=e.Search(item)
    body=np.array([len(s)/100 for s in ix.bodies])
    x=np.zeros((len(item.docs),12))
    x[:,0]=b.h.standard(np.array(dense))
    x[:,1]=b.h.standard(b.h.lexical(ix))
    x[:,2]=ix.direct
    x[:,3]=[ix.sim(ix.q,t) for t in ix.titles]
    x[:,4]=[ix.sim(ix.q,t) for t in ix.bodies]
    x[:,7]=[float(bool(t) and t<=ix.q) for t in ix.titles]
    x[:,11]=body
    return dict(x=x,weighted=(ix,))


def run(args):
    paths=dict(hot=args.hot,mus=args.mus)
    frozen=read(HERE/'bridge_routes.json')
    archive=read(HERE/'bridge_scores.json')
    d.require(d.digest(frozen)==FROZEN and d.digest(archive)=='55b8142f6069a07275cdbedb79e2956d7c05171b7d78bd7894f8a273174a8c5a','frozen inputs')
    items=inputs(args.hd,args.md)
    args.work.mkdir(mode=0o700,exist_ok=True)
    config={n:fit(paths,n,frozen,archive['train']) for n in ('mus','hot')}
    meta=dict(inputs=d.digest(list(items)),policy=FROZEN,code=d.sha(Path(__file__)),
              modules={f:d.sha(HERE/f) for f in ('bridge.py','bridge_panel.py','bridge_messages.py')},
              objective='Support set exact match, then F1. Two HotpotQA; threshold up to four MuSiQue. No dev labels.',
              thresholds={n:v[1] for n,v in config.items()})
    e.seal(args.work,'plan',meta,not (args.work/'plan.json').exists())
    print('locked',meta['thresholds'],flush=True)
    rows=[]
    for n,(model,thresholds) in config.items():
        keys=[k for k in items if k.startswith(n+'dev:')]
        for pos in range(0,len(keys),512):
            group=keys[pos:pos+512]
            prefix=f'{n}-{pos:04d}'
            def stage(tag,generate):
                file=args.work/(prefix+'-'+tag+'.json')
                if not file.exists():
                    values=generate()
                    e.save(file,dict(data=values,sha=d.digest(values)))
                obj=read(file)
                d.require(d.digest(obj['data'])==obj['sha'] and set(obj['data'])=={d.digest(k) for k in group},'corrupt batch')
                return obj['data']
            raw=stage('raw',lambda:bp.encode(items,group,args.bge,args.bge/'model.safetensors',True,'mps'))
            cond=stage('conditional',lambda:bp.encode(items,group,args.bge,args.bge/'model.safetensors',True,'mps',
                        {k:b.bm.messages(items[k],raw[d.digest(k)]) for k in group}))
            dense=stage('dense',lambda:bp.encode(items,group,args.config,args.weights,False,'cpu'))
            for k in group:
                uid=d.digest(k)
                row=document_features(items[k],dense[uid])
                scores=rank(b.features(row,raw[uid],cond[uid]),model,frozen['params'][n])
                rows.append(dict(uid=uid,dataset=n,predictions={a:support(x,thresholds[a]) for a,x in scores.items()}))
            print('ranked',prefix,len(rows),flush=True)
    e.seal(args.work,'rankings',rows,not (args.work/'rankings.json').exists())
    refs={'hot':dict(rp.hot_rows(args.hd,True)),'mus':rp.h.validation.dev_labels(args.md,{k.split(':',1)[1] for k in items if k.startswith('musdev:')})}
    for k,r in zip(items,rows,strict=True):
        g=refs[r['dataset']][k.split(':',1)[1]]
        r['scores']={a:rating(s,g) for a,s in r['predictions'].items()}
    summary={n:{a:np.mean([r['scores'][a] for r in rows if r['dataset']==n],axis=0).tolist() for a in rows[0]['scores']} for n in config}
    e.save(args.output,dict(plan=meta,rows=rows,summary=summary))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('hot','mus','hd','md','bge','config','weights','work','output'):
        cli.add_argument(name,type=Path)
    run(cli.parse_args())
