"""Fuse set and path scores and calibrate cardinality without development annotations."""
import argparse
from itertools import product
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import set_model as sm
import chain_search as cs
from set_model import cm,d,e,read,partition,Space

ARMS=('chain','size','rank','joint','uniform','no_pair','no_path','pure_rank','neural','set')
SOURCES=('set_panel.py','set_features.py','set_model.py','set_search.py','chain_model.py','chain_search.py','length_policy.py','chain_encode.py','chain_features.py','bridge_messages.py')
PANEL='0a6f60aa44bea6d168b8a13f7c96dfb7bc1c7a038ec9ac96b6c803bd12b1060b'


def pooled(values,space):
    return torch.stack([values[:,ids].logsumexp(1) for ids in space.ranges],1)


def top(values,space):
    return torch.stack([ids[values[:,ids].argmax(1)] for ids in space.ranges],1)


def choose(ids,length):
    return ids[torch.arange(len(length)),length]


def fit_size(features,y):
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    x=features.double().numpy()
    mean=x.mean(0)
    sd=x.std(0).clip(min=.1)
    design=np.column_stack([np.ones(len(x)),((x-mean)/sd).clip(-4,4)])
    target=np.eye(3)[y.numpy()]
    def objective(flat):
        w=flat.reshape(-1,3)
        z=design@w
        lp=z-logsumexp(z,axis=1,keepdims=True)
        reg=w.copy()
        reg[0]=0
        return (-(lp*target).sum()+10*(reg*reg).sum(),(design.T@(np.exp(lp)-target)+20*reg).ravel())
    fit=minimize(objective,np.zeros(design.shape[1]*3),jac=True,method='L-BFGS-B',options={'maxiter':500})
    d.require(fit.success,fit.message)
    return dict(mean=mean.tolist(),scale=sd.tolist(),w=fit.x.reshape(-1,3).tolist())


def predict_size(features,params):
    z=(features.double().numpy()-params['mean'])/params['scale']
    return torch.from_numpy(np.column_stack([np.ones(len(z)),z.clip(-4,4)])@params['w']).argmax(1)


def mixture(ordered,logp,space):
    b,w,k=ordered.shape
    keys=ordered.sort(2).values.tolist()
    indices=torch.tensor([[space.lookup[tuple(row)] for row in group] for group in keys])
    mass=torch.zeros(b,len(space.sets))
    mass.scatter_add_(1,indices,logp.softmax(1))
    return (mass/mass.amax(1,keepdim=True)).clamp_min(np.exp(-6)).log()


@torch.inference_mode()
def path_prior(net,data,ext,space,width=16):
    x,a,n=data
    b,m=x.shape[:2]
    h,_=net.start(x)
    raw,delta=ext
    mask=torch.arange(m)[None,:]>=n[:,None]
    scores=torch.zeros(b,1)
    paths=torch.empty(b,1,0,dtype=torch.long)
    prior=torch.zeros(b,len(space.sets))
    for t in range(4):
        w=paths.shape[1]
        r=torch.arange(b).repeat_interleave(w)
        p=paths.reshape(b*w,t)
        z,_,att=net.step(h[r],a[r],p)
        if t:
            z+=.5*(att.exp()*delta[r[:,None],p]).sum(1)
        z+=.5*raw[r]
        logp=z.masked_fill(mask[r].scatter(1,p,True),-torch.inf).log_softmax(1)
        scores,paths,_,_=cs.extend(scores,paths,logp.reshape(b,w,m),width)
        if t:
            prior[:,space.ranges[t-1]]=mixture(paths,scores,space)[:,space.ranges[t-1]]
    return prior


@torch.inference_mode()
def signals(space,nets,chain,data,ext,prior):
    x,a,n=data
    raw,delta=ext
    base=[x[:,:,:57],a[:,:,:,:34],n]
    paths,stop=cs.search(chain,base,ext,(.5,.5,0.))
    chain_ids=torch.tensor([[space.lookup[tuple(sorted(s))] for s in group.tolist()] for group in paths]).T
    text=torch.as_tensor(prior,dtype=torch.float32)
    k=(torch.as_tensor(prior)+.5*stop).argmax(1)
    path=path_prior(chain,base,ext,space)
    outputs={}
    for uniform in (False,True):
        u,p,bias=[sum(v)/len(nets) for v in zip(*(net(x,a,n,uniform)[:3] for net in nets))]
        score=space.scores(u,p,n)+bias[:,space.length]
        if uniform:
            outputs['uniform']=score
        else:
            outputs['joint']=score
            outputs['no_pair']=space.scores(u,torch.zeros_like(p),n)
    direct=raw@space.nodes.T
    link=(delta+delta.transpose(1,2))[:,space.i,space.j]@space.pairs.T
    posterior=pooled(outputs['joint'],space)
    confidence=torch.stack([outputs['joint'][:,idx].amax(1) for idx in space.ranges],1)-posterior
    features=torch.cat([text,stop[:,1:]-stop[:,:1],posterior[:,1:]-posterior[:,:1],confidence],1)
    return dict(outputs,chain_ids=chain_ids,k=k,path=path,direct=direct,link=link,size_features=features,
                text=text.argmax(1),set_count=posterior.argmax(1))


def compute(space,folder,chain_file,data,ext,prior):
    meta=read(folder/'fit.json')
    d.require(meta['source']==d.sha(sm.__file__) and meta['epochs']==sm.EPOCHS,'set model source')
    nets=[]
    for seed in sm.SEEDS:
        net=sm.Joint()
        file=folder/f'{seed}.safetensors'
        d.require(d.sha(file)==meta['models'][str(seed)],'set weights')
        net.load_state_dict(sm.load_file(file))
        nets.append(net.eval())
    chain=cm.Network()
    chain.load_state_dict(sm.load_file(chain_file))
    chain.eval()
    blocks=[]
    for i in range(0,len(prior),64):
        sl=slice(i,i+64)
        blocks.append(signals(space,nets,chain,[v[sl] for v in data],[v[sl] for v in ext],prior[sl]))
    return {key:torch.cat([z[key] for z in blocks]) for key in blocks[0]}


def energy(v,weights,mode='joint'):
    alpha,beta,rho=weights
    return v[mode]+alpha*v['direct']+beta*v['link']+rho*v['path']


def select(v,space,weights,params):
    count=predict_size(v['size_features'],params)
    best=top(energy(v,weights),space)
    alpha,beta,rho=weights
    return {'chain':choose(v['chain_ids'],v['k']),'size':choose(v['chain_ids'],count),
            'rank':choose(best,v['k']),'joint':choose(top(v['joint'],space),v['k']),
            'uniform':choose(top(energy(v,weights,'uniform'),space),count),
            'no_pair':choose(top(energy(v,weights,'no_pair'),space),count),
            'no_path':choose(top(energy(v,(alpha,beta,0.)),space),count),
            'pure_rank':choose(top(v['joint'],space),count),
            'neural':choose(top(v['joint'],space),v['set_count']),'set':choose(best,count)}


def metrics(space,ids,gold):
    hits=(space.nodes[ids]*space.nodes[gold]).sum(1)
    f1=2*hits/(space.length[ids]+space.length[gold]+4)
    return [float((ids==gold).double().mean()),float(f1.double().mean())]


def tune(args):
    space=Space()
    fit,valid,split=partition(args.train)
    prior_fit=read(args.pilot/'fit.json')
    d.require(prior_fit['stage']=='pilot' and prior_fit['n']==len(fit) and prior_fit['split']==split,'trial set')
    cache=read(args.calibration)
    d.require(d.digest(cache)==PANEL and cache['split']==split,'BGE calibration scores')
    keys,data=sm.tensors(args.features,args.tokens,True)
    y,_,_,q=sm.targets(args.train,keys,space)
    data=tuple(t[valid] for t in data)
    selected=set(valid.tolist())
    examples=[(k,item) for i,(k,item) in enumerate(sm.sf.items(args.train,True)) if i in selected]
    d.require([uid for uid,_ in examples]==[keys[i] for i in valid],'calibration inputs')
    ext=cs.advice(examples,cache['raw'],cache['conditional'])
    prior=cs.count_logits([q[i] for i in fit],[q[i][0] for i in valid])
    v=compute(space,args.pilot,args.pilot/'chain.safetensors',data,ext,prior)
    gold=y[valid]
    sizes=space.length[gold]
    params=fit_size(v['size_features'],sizes)
    count=predict_size(v['size_features'],params)
    trials=[]
    for w in product((0.,.2,.4,.6),(.0,.2,.4,.6),(.0,.25,.5,1.)):
        ids=choose(top(energy(v,w),space),count)
        trials.append(dict(weights=w,metrics=metrics(space,ids,gold)))
    best=max(trials,key=lambda t:(sum(t['metrics']),t['metrics'][0],-sum(t['weights'])))
    result=select(v,space,best['weights'],params)
    measures={a:metrics(space,ids,gold) for a,ids in result.items()}
    print('calibration results',measures,'choice',best,flush=True)
    print('count',[(k,int((sizes==z).sum())) for k,z in [('text',v['text']),('chain',v['k']),('neural',v['set_count']),('set',count)]],flush=True)
    sources={p:d.sha(HERE/p) for p in SOURCES}
    return dict(split=split,pilot=prior_fit,chain=d.sha(args.pilot/'chain.safetensors'),calibration=PANEL,
                sources=sources,trials=trials,choice=best,metrics=measures,params=params)


def freeze(args):
    plan=read(args.plan)
    meta=read(args.full/'fit.json')
    d.require(meta['stage']=='full' and meta['n']==19938 and plan['split']==meta['split'],'model scope')
    d.require(plan['sources']=={p:d.sha(HERE/p) for p in SOURCES} and meta['tokens']==plan['pilot']['tokens'],'decision rule')
    d.require(d.sha(args.chain)=='740ff1fcf39fa282d33374e24b5e9d2e21f8b8451f1a6685ef726f0054dfdc02','chain checkpoint')
    keys,data=sm.tensors(args.features,args.tokens,False)
    samples=list(sm.sf.items(args.dev,False))
    d.require([uid for uid,_ in samples]==keys and len(set(keys))==2417,'dev alignment')
    ext=cs.dev_advice(samples,args.cache)
    with args.train.open() as handle:
        d.require(d.sha(args.train)==d.SOURCES['mus'],'training split')
        import json
        train=[(r['question'],sum(p['is_supporting'] for p in r['paragraphs'])) for r in map(json.loads,handle)]
    prior=cs.count_logits(train,[x.question for _,x in samples])
    space=Space()
    v=compute(space,args.full,args.chain,data,ext,prior)
    pred=select(v,space,plan['choice']['weights'],plan['params'])
    base=read(HERE/'chain_routes.json')
    d.require(d.digest(base)=='35e0a92c67d89988b527b070bc7b9b87547623074020878901b0e68124e134a6','chain baseline')
    d.require(base['advice']==d.digest([x.tolist() for x in ext]) and base['features']==read(args.features/'dev.json')['sha'],'frozen inputs')
    rows=[]
    for i,(key,old) in enumerate(zip(keys,base['rows'],strict=True)):
        picks={a:list(space.sets[int(pred[a][i])]) for a in ARMS}
        d.require(old['uid']==key and picks['chain']==sorted(old['paths']['chain']),'frozen Chain comparison')
        n=int(data[2][i])
        d.require(all(0<=s[0]<=s[-1]<n for s in picks.values()),'invalid evidence')
        rows.append(dict(uid=key,n=n,sets=picks))
    return dict(plan=d.digest(plan),fit=meta,features=read(args.tokens/'dev.json')['sha'],rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('train','features','tokens'):
        cli.add_argument(name,type=Path)
    sub=cli.add_subparsers(dest='stage',required=True)
    for stage,names in [('tune',('pilot','calibration','out')),('freeze',('plan','dev','full','chain','cache','out'))]:
        parser=sub.add_parser(stage)
        for name in names:
            parser.add_argument(name,type=Path)
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    result=(tune if args.stage=='tune' else freeze)(args)
    e.save(args.out,result)
    print(args.stage,d.digest(result),flush=True)
