"""Calibrate on training data, then freeze all predicted paths before scoring."""
import argparse
from itertools import product
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import chain_model as model
from chain_model import cf,d,e,read
import bridge_messages as bm
from length_policy import count_logits

WIDTH=4
ARMS=('local','greedy','fixed','beam','chain','standalone')


def advice(items,raw,cond):
    direct=np.zeros((len(items),20),'f')
    edge=np.zeros((len(items),20,20),'f')
    for r,(uid,item) in enumerate(items):
        logit=np.array(raw[uid])
        n=len(item.docs)
        d.require(logit.shape==(n,) and np.isfinite(logit).all(),'direct scores')
        direct[r,:n]=logit
        for (i,j),value in zip(bm.links(e.Search(item),logit),cond[uid],strict=True):
            edge[r,i,j]=np.clip(value-logit[j],-8,8)
    return torch.from_numpy(direct),torch.from_numpy(edge)


def extend(scores,paths,logp,width):
    b,w,n=logp.shape
    total=scores[:,:,None]+logp
    indices=total.reshape(b,w*n).argsort(dim=1,descending=True,stable=True)[:,:width]
    prev=indices//n
    add=indices%n
    rows=torch.arange(b)[:,None]
    paths=torch.cat([paths[rows,prev],add[:,:,None]],dim=2)
    return total[rows,prev,add],paths,prev,add


@torch.inference_mode()
def search(net,data,external,params,width=WIDTH,mode='beam'):
    x,a,n=data
    raw,links=external
    alpha,beta,gamma=params
    h,local=net.start(x)
    b,m=x.shape[:2]
    mask=torch.arange(m)[None,:]>=n[:,None]
    if mode=='local':
        value=(local[:,:,0]+alpha*raw).masked_fill(mask,-torch.inf)
        order=value.argsort(dim=1,descending=True,stable=True)
        return [order[:,:t] for t in (2,3,4)],None
    scores=torch.zeros(b,1)
    paths=torch.empty(b,1,0,dtype=torch.long)
    outputs=[]
    hazards=[]
    for t in range(4):
        w=paths.shape[1]
        r=torch.arange(b).repeat_interleave(w)
        prefix=paths.reshape(b*w,t)
        logits,end,att=net.step(h[r],a[r],prefix,mode=='fixed')
        if t:
            msg=prefix[:,:1] if mode=='fixed' else prefix
            delta=links[r[:,None],msg]
            logits+=beta*(att.exp()*delta).sum(1)
        logits+=alpha*raw[r]+gamma*local[r,:,0]
        blocked=mask[r].scatter(1,prefix,True)
        logp=logits.masked_fill(blocked,-torch.inf).log_softmax(1)
        scores,paths,prev,add=extend(scores,paths,logp.view(b,w,m),width)
        if t>=1:
            outputs.append(paths[:,0].clone())
            if t<3:
                stop=end.reshape(b,w,m)[torch.arange(b)[:,None],prev,add]
                hazards.append((scores.softmax(1)*stop.sigmoid()).sum(1).clamp(1e-6,1-1e-6))
    p,q=hazards
    stop=torch.stack((p,(1-p)*q,(1-p)*(1-q)),dim=1)
    return outputs,stop.log()


def select(paths,k):
    return [paths[int(c)-2][i].tolist() for i,c in enumerate(k)]


def rating(seq,truth):
    matches=len(set(seq)&truth)
    return [int(matches==len(seq)==len(truth)),2*matches/(len(seq)+len(truth))]


def calib_score(paths,k,order):
    truth=[set(seq)-{-1} for seq in order.tolist()]
    preds=select(paths,k)
    em,f1=np.mean([rating(p,g) for p,g in zip(preds,truth,strict=True)],axis=0)
    terminal=np.mean([int(seq[len(g)-1] in p) for seq,p,g in zip(order.tolist(),preds,truth,strict=True)])
    return [float(em),float(f1),float(terminal)]


def calibrate(args):
    uids,features=cf.load(args.features,True)
    fit,valid,q,order,_=model.targets(args.train,uids)
    calibration={uids[i] for i in valid}
    items=[(k,x) for k,x in cf.enc.items(args.train,True) if k in calibration]
    d.require([k for k,_ in items]==[uids[i] for i in valid],'tuning alignment')
    counts=(order>=0).sum(1).tolist()
    prior=count_logits([(q[i],counts[i]) for i in fit],[q[i] for i in valid])
    cache=read(HERE/'bridge_scores.json')
    d.require(d.digest(cache)=='55b8142f6069a07275cdbedb79e2956d7c05171b7d78bd7894f8a273174a8c5a','prior scores')
    ext=advice(items,cache['train']['raw']['scores'],cache['train']['conditional']['scores'])
    net=model.fetch(args.model,'pilot',args.features)
    data=[torch.from_numpy(x[valid]) for x in features]
    best=None
    trials=[]
    for pars in product((0.,.15,.3,.5),(.0,.25,.5,.75),(0.,.25)):
        paths,stop=search(net,data,ext,pars)
        for wt in (0.,.5,1.,2.):
            k=2+(prior+wt*stop.numpy()).argmax(1)
            result=calib_score(paths,k,order[valid])
            em,f1,terminal=result
            key=(em+f1+.25*terminal,em,f1,-sum(pars),-wt)
            trial=dict(weights=pars,stop=wt,metrics=result)
            trials.append(trial)
            if best is None or key>best[0]:
                best=key,trial
    print('best',best[1],flush=True)
    print('no-external',trials[:4],flush=True)
    return dict(width=WIDTH,train=read(args.model/'training.json'),tuning=trials,choice=best[1],
                rule='EM + passage F1 + 0.25 terminal passage hit',code=d.sha(__file__),length=d.sha(HERE/'length_policy.py'))


def dev_advice(items,folder):
    plan=read(folder/'plan.json')
    d.require(d.digest(plan)=='03006c6a7facd8deb78626fdfb9a6ff38ec1c6552086390fd2391c3058d17679','full benchmark plan')
    raw,cond={},{}
    for start in range(0,len(items),512):
        for tag,dest in [('raw',raw),('conditional',cond)]:
            rec=read(folder/f'mus-{start:04d}-{tag}.json')
            d.require(rec['sha']==d.digest(rec['data']) and set(rec['data'])=={k for k,_ in items[start:start+512]},'dev advice')
            dest.update(rec['data'])
    return advice(items,raw,cond)


def freeze(args,plan):
    d.require(plan['code']==d.sha(__file__) and plan['length']==d.sha(HERE/'length_policy.py') and
              plan['train']==read(args.model/'training.json'),'plan drift')
    uids,features=cf.load(args.features,False)
    items=list(cf.enc.items(args.dev,False))
    d.require([k for k,_ in items]==uids and len(set(uids))==2417,'dev alignment')
    train_q=[(x.question,len(g.support)) for (_, (x,_)),(_,g) in zip(d.rows('mus',args.train),d.rows('mus',args.train,True),strict=True)]
    prior=count_logits(train_q,[x.question for _,x in items])
    ext=dev_advice(items,args.full_cache)
    net=model.fetch(args.model,'full',args.features)
    weights=plan['choice']['weights']
    rows=[]
    for i in range(0,len(uids),128):
        sl=slice(i,i+128)
        data=[torch.from_numpy(x[sl]) for x in features]
        advice_batch=[z[sl] for z in ext]
        k=prior[sl].argmax(1)+2
        ranked={}
        for arm,width,pars in [('local',WIDTH,weights),('greedy',1,weights),('fixed',WIDTH,weights),
                               ('standalone',WIDTH,(0.,0.,0.)),('beam',WIDTH,weights)]:
            paths,stop=search(net,data,advice_batch,pars,width,arm)
            ranked[arm]=select(paths,k)
        lengths=(prior[sl]+plan['choice']['stop']*stop.numpy()).argmax(1)+2
        ranked['chain']=select(paths,lengths)
        for j,uid in enumerate(uids[sl]):
            sequences={arm:ranked[arm][j] for arm in ARMS}
            n=int(data[2][j])
            for a,v in sequences.items():
                d.require(len(v)==len(set(v))==(lengths[j] if a=='chain' else k[j]) and 0<=min(v)<=max(v)<n,'invalid set')
            rows.append(dict(uid=uid,n=n,k=int(k[j]),paths=sequences))
    return dict(plan=d.digest(plan),features=read(args.features/'dev.json')['sha'],advice=d.digest([x.tolist() for x in ext]),rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('train','dev','features','model','full_cache','out'):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(mode=0o700,exist_ok=False)
    plan=calibrate(args)
    e.save(args.out/'plan.json',plan)
    rankings=freeze(args,read(args.out/'plan.json'))
    e.save(args.out/'routes.json',rankings)
    print('frozen plan and predictions',d.digest(plan),d.digest(rankings))
