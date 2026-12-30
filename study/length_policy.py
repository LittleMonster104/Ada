"""Predict evidence cardinality from question text, then score the complete MuSiQue dev split."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import bridge_full as f
from bridge_panel import d,e,read,rp


def features(question):
    tokens=re.findall(r"\w+|[^\w\s]",question)
    words=[x.casefold() for x in tokens]
    grams=Counter(words)
    grams.update(a+' '+b for a,b in zip(words,words[1:]))
    shape=['N' if a[0].isupper() or a.isdigit() else a.casefold() if a.casefold() in e.STOP else 'w' for a in tokens]
    grams.update('S '+' '.join(shape[i:i+3]) for i in range(len(tokens)-2))
    return grams,[len(tokens),len(question),sum(s in e.STOP for s in words),shape.count('N'),
                  shape.count('w'),len(set(words)),sum(s in ('who','which','that','where','whose','when') for s in words)]


def predict(train,questions):
    d.require(d.sha(train)==d.SOURCES['mus'],'training source')
    with train.open() as handle:
        examples=[(r['question'],sum(p['is_supporting'] for p in r['paragraphs'])) for r in map(json.loads,handle)]
    d.require(len(examples)==19938,'training size')
    return (count_logits(examples,questions).argmax(1)+2).tolist()


def count_logits(examples,questions):
    from scipy.optimize import minimize
    from scipy.sparse import csr_matrix,hstack
    from scipy.special import logsumexp
    data=[]
    y=[]
    df=Counter()
    for question,count in examples:
        y.append(count-2)
        data.append(features(question))
        df.update(data[-1][0].keys())
    n=len(data)
    d.require(set(y)=={0,1,2},'training targets')
    vocab={w:i for i,w in enumerate(sorted(w for w,k in df.items() if k>=8))}
    data.extend(features(q) for q in questions)
    idx,vals,ptr=[],[],[0]
    for bag,_ in data:
        for w,v in bag.items():
            if w in vocab:
                idx.append(vocab[w]);vals.append(np.log1p(v))
        ptr.append(len(idx))
    gram=csr_matrix((vals,idx,ptr),shape=(len(data),len(vocab)))
    aux=np.asarray([a for _,a in data],float)
    scaled=(aux-aux[:n].mean(0))/aux[:n].std(0)
    design=hstack([np.ones((len(data),1)),scaled,gram],format='csr')
    train_x=design[:n]
    target=np.eye(3)[y]
    weights=n/(3*np.bincount(y)[y])
    def loss(w):
        param=w.reshape(-1,3)
        z=train_x@param
        logp=z-logsumexp(z,axis=1,keepdims=True)
        penalty=param.copy()
        penalty[0]=0.
        value=-np.sum(target*logp*weights[:,None])+5*np.sum(penalty**2)
        grad=train_x.T@((np.exp(logp)-target)*weights[:,None])+10*penalty
        return value,grad.ravel()
    opt=minimize(loss,np.zeros(design.shape[1]*3),jac=True,method='L-BFGS-B',options={'maxiter':500})
    d.require(opt.success,opt.message)
    return design[n:]@opt.x.reshape(-1,3)


def freeze(paths,hd,md,folder):
    meta=read(folder/'plan.json')
    items=f.inputs(hd,md)
    d.require(d.digest(list(items))==meta['inputs'] and d.sha(HERE/'bridge_full.py')==meta['code'],'benchmark drift')
    keys=[k for k in items if k.startswith('musdev:')]
    sizes=predict(paths['mus'],[items[k].question for k in keys])
    frozen=read(HERE/'bridge_routes.json')
    d.require(d.digest(frozen)==meta['policy']==f.FROZEN,'model drift')
    config=frozen['params']['mus']
    model,thresholds=f.fit(paths,'mus',frozen,read(HERE/'bridge_scores.json')['train'])
    d.require(thresholds==meta['thresholds']['mus'],'thresholds')
    rows=[]
    for pos in range(0,len(keys),512):
        batch={}
        for tag in ('raw','conditional','dense'):
            x=read(folder/f'mus-{pos:04d}-{tag}.json')
            d.require(d.digest(x['data'])==x['sha'],'cache drift')
            batch[tag]=x['data']
        for i,k in enumerate(keys[pos:pos+512],pos):
            uid=d.digest(k)
            row=f.document_features(items[k],batch['dense'][uid])
            scores=f.rank(f.b.features(row,batch['raw'][uid],batch['conditional'][uid]),model,config)
            fixed={a:f.support(v,thresholds[a]) for a,v in scores.items()}
            ranked={a:np.argsort(-v,kind='stable')[:4].tolist() for a,v in scores.items()}
            rows.append(dict(uid=uid,predictions=fixed,ranked=ranked,k=sizes[i]))
    return rows


def evaluate(md,rows):
    original=read(HERE/'main_mus.json')
    d.require(d.digest(original)=='ec710ef623c3ff244bc3097d359d0c292bc5e3c0f72e0611f63ff1e085671f8e','original benchmark')
    with md.open() as handle:
        ids=[json.loads(line)['id'] for line in handle]
    gold=rp.h.validation.dev_labels(md,set(ids))
    for row,ref,uid in zip(rows,original,ids,strict=True):
        d.require(row['uid']==ref['uid']==d.digest('musdev:'+uid) and row['predictions']==ref['predictions'],'row drift')
        row['scores']={a:f.rating(v[:row['k']],gold[uid]) for a,v in row['ranked'].items()}
    return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('hot','mus','hd','md','full_cache','predictions','output'):
        cli.add_argument(key,type=Path)
    args=cli.parse_args()
    rows=freeze(dict(hot=args.hot,mus=args.mus),args.hd,args.md,args.full_cache)
    e.save(args.predictions,rows)
    print('locked',d.digest(rows),Counter(r['k'] for r in rows),flush=True)
    results=evaluate(args.md,rows)
    e.save(args.output,results)
    for arm in rows[0]['scores']:
        print(arm,np.mean([r['scores'][arm] for r in results],axis=0)*100)
