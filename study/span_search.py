"""Marginalize directed evidence trees and freeze the training-selected retriever."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import set_search as s
import set_eval as old
import span_links as links
import span_count
from set_search import d,e,read,Space

SOURCES=('span_inputs.py','span_encoder.py','span_links.py','span_search.py','span_count.py')
ARMS=('set','no_path','size','rank','local','no_tree','no_span','title','uniform','tree')


def trees(k):
    codes=[]
    for parent in product(range(k),repeat=k):
        roots=[i for i,j in enumerate(parent) if i==j]
        if len(roots)!=1:
            continue
        if any(sum(i!=j and p==j for i,p in enumerate(parent))>2 for j in range(k)):
            continue
        if not all(parent[parent[parent[i]]]==roots[0] for i in range(k)):
            continue
        codes.append([float(parent[i]==j) for i in range(k) for j in range(k)])
    d.require(len(codes)=={2:2,3:9,4:60}[k],'tree enumeration')
    return torch.tensor(codes).T.contiguous()


def tree_score(space,edge,terminal):
    score=edge.clone()
    score.diagonal(dim1=1,dim2=2).copy_(terminal)
    blocks=[]
    for k,bucket in enumerate(space.ranges,2):
        nodes=torch.tensor([space.sets[i] for i in bucket.tolist()])
        codes=trees(k)
        values=[]
        for chunk in score.split(48):
            parts=chunk[:,nodes[:,:,None],nodes[:,None,:]].flatten(2)
            values.append((parts@codes).logsumexp(2)-math.log(codes.shape[1]))
        blocks.append(torch.cat(values))
    return torch.cat(blocks,1)


@torch.inference_mode()
def directed(folder,data):
    models=[]
    for seed in s.sm.SEEDS:
        net=s.sm.Joint()
        net.load_state_dict(s.sm.load_file(folder/f'{seed}.safetensors'))
        models.append(net.eval())
    out=[]
    for i in range(0,len(data[2]),64):
        batch=[x[i:i+64] for x in data]
        out.append(torch.stack([net(*batch)[4] for net in models]).mean(0))
    return torch.cat(out)


def signals(space,base,z,m,parent,n):
    valid=torch.arange(20)[None,:]<n[:,None]
    role=z[:,:,1:3]-z[:,:,:1]
    node=role.logsumexp(2)
    support=node@space.nodes.T
    rel=role.log_softmax(2)
    parent=.35*parent.clamp(-8,6)
    prior=parent+rel[:,:,0,None]
    terminal=rel[:,:,1]
    tree=tree_score(space,prior+.8*m[...,0],terminal)
    count_logits=(z[:,:,3:]*valid[:,:,None]).sum(1)/n[:,None]
    peaks=node.masked_fill(~valid,-torch.inf).topk(5).values
    features=torch.cat([base['size_features'],count_logits[:,1:]-count_logits[:,:1],peaks[:,1:-1]-peaks[:,2:],
                        peaks[:,2:4],(node.sigmoid()*valid).sum(1,keepdim=True)],1)
    return dict(support=support,tree=tree,features=features,prior=prior,terminal=terminal,title=m[...,1])


def energy(base,extra,weights,mode='joint',tree=None):
    alpha,beta,rho=weights
    return (base[mode]+.2*base['direct']+rho*base['path']+alpha*extra['support']+
            beta*(extra['tree'] if tree is None else tree))


def select(space,base,extra,params,weights,old_plan,n):
    k=s.predict_size(extra['features'],params)
    prev=s.predict_size(base['size_features'],old_plan['params'])
    before=s.top(s.energy(base,old_plan['choice']['weights']),space)
    scores=energy(base,extra,weights)
    best=s.top(scores,space)
    a,b,r=weights
    blind=tree_score(space,extra['prior'],extra['terminal'])
    title=tree_score(space,extra['prior']+.8*extra['title'],extra['terminal'])
    def pick(v):
        return s.choose(s.top(v,space),k)
    local=extra['support'].masked_fill(space.max_id[None,:]>=n[:,None],-torch.inf)
    return dict(set=s.choose(before,prev),no_path=s.choose(s.top(base['joint']+.2*base['direct'],space),prev),
                size=s.choose(before,k),rank=s.choose(best,prev),local=pick(local),
                no_tree=pick(energy(base,extra,(a,0.,r))),no_span=pick(energy(base,extra,weights,tree=blind)),
                title=pick(energy(base,extra,weights,tree=title)),uniform=pick(energy(base,extra,weights,'uniform')),
                tree=s.choose(best,k))


def grouped_folds(roots,sizes):
    index={}
    for i,row in enumerate(roots):
        for sub in row:
            index.setdefault(sub,set()).add(i)
    groups=[]
    seen=set()
    for i in range(len(roots)):
        if i in seen:
            continue
        group=set()
        pending={i}
        while pending:
            j=pending.pop()
            group.add(j)
            for sub in roots[j]:
                pending.update(index[sub]-group)
        seen.update(group)
        groups.append(sorted(group))
    counts=np.zeros((4,3),int)
    folds=np.empty(len(roots),int)
    for ids in sorted(groups,key=len,reverse=True):
        hist=np.bincount(sizes[ids],minlength=3)
        j=int(np.argmin(counts@hist))
        folds[ids]=j
        counts[j]+=hist
    d.require((counts>0).all() and all(len(set(folds[list(rows)]))==1 for rows in index.values()),'grouped folds')
    return folds,dict(components=len(groups),counts=counts.tolist(),digest=d.digest(folds.tolist()))


def split_counts(features,sizes,folds):
    out=torch.empty_like(sizes)
    for i in range(4):
        train=folds!=i
        params=s.fit_size(features[train],sizes[train])
        out[~train]=s.predict_size(features[~train],params)
    return out


def tune(space,base,extra,gold,folds,variants):
    sizes=space.length[gold]
    counts={name:split_counts(x,sizes,folds) for name,x in variants.items()}
    hits={name:int((k==sizes).sum()) for name,k in counts.items()}
    selected=max(counts,key=lambda key:(hits[key],-variants[key].shape[1]))
    extra['features']=variants[selected]
    count=counts[selected]
    trials=[]
    for w in product((0.,.25,.5,1.,1.5),(0.,.25,.5,1.),(0.,.25,.5)):
        chosen=s.choose(s.top(energy(base,extra,w),space),count)
        trials.append(dict(weights=w,metrics=s.metrics(space,chosen,gold)))
    best=max(trials,key=lambda t:(sum(t['metrics']),t['metrics'][0],-sum(t['weights'])))
    params=s.fit_size(extra['features'],space.length[gold])
    return dict(trials=trials,choice=best,params=params,oof_correct=hits,selected=selected)


def run(args):
    pilot=args.stage=='pilot'
    old_plan=read(HERE/'set_plan.json')
    old_routes=read(HERE/'set_routes.json')
    d.require(d.digest(old_plan)==old.PLAN and d.digest(old_routes)==old.ROUTES,'reference experiment')
    sources={p:d.sha(HERE/p) for p in SOURCES}
    d.require(old_plan['sources']=={p:d.sha(HERE/p) for p in s.SOURCES},'Set sources')
    fit=read(args.set_model/'fit.json')
    d.require(fit==(old_plan['pilot'] if pilot else old_routes['fit']),'Set weights')
    d.require(d.sha(args.chain)==(old_plan['chain'] if pilot else '740ff1fcf39fa282d33374e24b5e9d2e21f8b8451f1a6685ef726f0054dfdc02'),'chain provenance')
    space=Space()
    keys,data=s.sm.tensors(args.features,args.tokens,pilot)
    d.require(d.sha(args.train)==d.SOURCES['mus'],'training split')
    if pilot:
        train,v,split=s.partition(args.train)
        gold,_,_,questions=s.sm.targets(args.train,keys,space)
        gold=gold[v]
        selected=set(v.tolist())
        examples=[x for i,x in enumerate(links.si.items(args.train,True)) if i in selected]
        keys=[keys[i] for i in v]
        data=[t[v] for t in data]
        prior=s.cs.count_logits([questions[i] for i in train],[questions[i][0] for i in v])
        cache=read(args.bge)
        d.require(d.digest(cache)==s.PANEL and split==old_plan['split'],'pilot inputs')
        ext=s.cs.advice(examples,cache['raw'],cache['conditional'])
    else:
        plan=read(args.plan)
        d.require(plan['sources']==sources and plan['reference']==old.PLAN,'frozen plan')
        examples=list(links.si.items(args.dev,False))
        with args.train.open() as f:
            train=[(x['question'],len(x['question_decomposition'])) for x in map(json.loads,f)]
        prior=s.cs.count_logits(train,[x.question for _,x in examples])
        ext=s.cs.dev_advice(examples,args.bge)
        chain=read(HERE/'chain_routes.json')
        d.require(d.digest(chain)==old.DIGESTS['routes'] and chain['advice']==d.digest([a.tolist() for a in ext]),'frozen BGE advice')
    d.require([uid for uid,x in examples]==keys,'sample order')
    meta,z,m=links.load(args.spans,args.stage,keys)
    d.require(meta['fit']['split']==old_plan['split'] and meta['fit']['n']==fit['n'],'span training population')
    base=s.compute(space,args.set_model,args.chain,data,ext,prior)
    extra=signals(space,base,z,m,directed(args.set_model,data),data[2])
    qmeta,qlog=span_count.load(args.question,keys,fit)
    qdiff=qlog[:,1:]-qlog[:,:1]
    variants={'old':base['size_features'],'cross':extra['features'],
              'question':torch.cat((base['size_features'],qdiff),1),
              'both':torch.cat((extra['features'],qdiff),1)}
    if pilot:
        roots=[r for i,(_,(_,r)) in enumerate(d.rows('mus',args.train)) if i in selected]
        folds,groups=grouped_folds(roots,space.length[gold])
        plan=tune(space,base,extra,gold,folds,variants)
        plan.update(sources=sources,reference=old.PLAN,pilot=meta,groups=groups,question=qmeta)
    else:
        extra['features']=variants[plan['selected']]
    pred=select(space,base,extra,plan['params'],plan['choice']['weights'],old_plan,data[2])
    if pilot:
        plan['calibration']={a:s.metrics(space,t,gold) for a,t in pred.items()}
        d.require(plan['calibration']['set']==old_plan['metrics']['set'],'prior calibration drift')
        print('out-of-fold count hits',plan['oof_correct'],'choice',plan['choice'],'calibration',plan['calibration'])
        return plan
    rows=[]
    for i,(uid,old_row) in enumerate(zip(keys,old_routes['rows'],strict=True)):
        picks={arm:list(space.sets[int(pred[arm][i])]) for arm in ARMS}
        d.require(uid==old_row['uid'] and all(picks[a]==old_row['sets'][a] for a in ('set','no_path')),'old rankings')
        n=int(data[2][i])
        d.require(all(0<=v[0]<=v[-1]<n for v in picks.values()),'nonexistent evidence')
        rows.append(dict(uid=uid,n=n,sets=picks))
    return dict(plan=d.digest(plan),encoder=meta,question=qmeta,rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('pilot','full'))
    for name in ('train','features','tokens','set_model','chain','bge','spans','question','out'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--dev',type=Path)
    cli.add_argument('--plan',type=Path)
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    result=run(args)
    e.save(args.out,result)
    print(args.stage,d.digest(result),flush=True)
