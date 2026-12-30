"""Joint support-set likelihood over all valid two-, three- and four-passage coalitions."""
import argparse
from itertools import combinations
import json
import re
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import set_features as sf
import chain_model as cm
from set_panel import partition,read,d,e

EPOCHS=15
SEEDS=(20261226,20261227)


class Space:
    def __init__(self,n=20):
        self.sets=[s for k in range(2,5) for s in combinations(range(n),k)]
        self.lookup={s:i for i,s in enumerate(self.sets)}
        self.nodes=torch.tensor([[float(i in s) for i in range(n)] for s in self.sets])
        self.i,self.j=torch.triu_indices(n,n,1)
        self.max_id=torch.tensor([s[-1] for s in self.sets])
        self.length=torch.tensor([len(s)-2 for s in self.sets])
        self.ranges=[torch.where(self.length==k)[0] for k in range(3)]
        self.pairs=self.nodes[:,self.i]*self.nodes[:,self.j]
        self.design=torch.cat((self.nodes,self.pairs),1).T.contiguous()

    def scores(self,u,p,n):
        values=torch.cat((u,p[:,self.i,self.j]),1)@self.design
        return values.masked_fill(self.max_id[None,:]>=n[:,None],-torch.inf)


def augment(x,a,counts,match,extra):
    sim,hit=match.unbind(-1)
    mask=torch.arange(x.shape[1])[None,:]<counts[:,None]
    tokens=sim.abs().sum(1)>0
    keep=mask[:,:,None]&tokens[:,None,:]
    sim=sim.clamp(0,1)*keep
    peak=sim.amax(1,keepdim=True)
    df=hit.sum(1,keepdim=True)
    weight=1/(1+df)
    advantage=(sim-sim.sum(1,keepdim=True)/counts[:,None,None]).clamp(min=0)
    strong=(sim>=peak-.015)*keep
    features=[]
    for v in (sim,advantage,strong.float(),weight*sim,weight*strong,sim*(1-hit),hit*weight):
        features.extend([v.sum(-1),v.amax(-1)])
    cross=[]
    for v in (advantage,strong.float(),hit*weight):
        both=v@v.transpose(1,2)
        denom=v.square().sum(-1).clamp(min=.001)
        cross.extend([both,both/denom[:,:,None],both/denom[:,None,:]])
    return torch.cat([x,torch.stack(features,-1)],-1),torch.cat([a,extra,extra.transpose(1,2),torch.stack(cross,-1)],-1)


def tensors(folder,token_folder,train):
    keys,(x,a,n)=cm.cf.load(folder,train)
    match,extra=sf.load(token_folder,train,keys)
    out=[]
    for pos in range(0,len(n),128):
        sl=slice(pos,pos+128)
        out.append(augment(*(torch.from_numpy(v[sl]) for v in (x,a,n,match,extra))))
    return keys,(torch.cat([u for u,v in out]),torch.cat([v for u,v in out]),torch.from_numpy(n))


def mlp(dim,mid,out):
    return nn.Sequential(nn.Linear(dim,mid),nn.SiLU(),nn.Dropout(.12),nn.Linear(mid,out))


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        for name,width in [('x',71),('a',61)]:
            self.register_buffer(name+'mean',torch.zeros(width))
            self.register_buffer(name+'sd',torch.ones(width))
        self.node=mlp(71,64,32)
        self.link=mlp(61,40,20)
        self.sender=nn.Linear(32,20)
        self.receiver=nn.Linear(32,20)
        self.message=nn.Linear(20,19)
        self.head=mlp(32+16+16,48,4)
        self.size=mlp(32+4+4,32,3)

    def normalize(self,batch,ids):
        x,a,n=batch
        for name,t in [('x',x),('a',a)]:
            total=sq=cnt=0
            for group in np.array_split(ids,64):
                ok=torch.arange(20)<n[group,None]
                if name=='a':
                    ok=ok[:,:,None]&ok[:,None,:]&~torch.eye(20,dtype=torch.bool)
                v=t[group][ok].double()
                total=total+v.sum(0)
                sq=sq+v.square().sum(0)
                cnt+=len(v)
            mean=total/cnt
            getattr(self,name+'mean').copy_(mean)
            getattr(self,name+'sd').copy_((sq/cnt-mean.square()).clamp(min=.0004).sqrt())

    def forward(self,x,a,n,uniform=False):
        m=x.shape[1]
        valid=torch.arange(m)[None,:]<n[:,None]
        mask=valid[:,:,None]&valid[:,None,:]&~torch.eye(m,dtype=torch.bool)
        h=F.silu(self.node(((x-self.xmean)/self.xsd).clamp(-6,6)))
        pair=self.link(((a-self.amean)/self.asd).clamp(-6,6))
        pair=F.silu(pair+self.sender(h)[:,:,None]+self.receiver(h)[:,None,:])
        z=self.message(pair)
        att=torch.zeros_like(z[...,0]) if uniform else z[...,0]
        att=att.masked_fill(~mask,-1e6)
        msg=z[...,3:]*mask[:,:,:,None]
        incoming=(att.softmax(1).unsqueeze(-1)*msg).sum(1)
        outgoing=(att.softmax(2).unsqueeze(-1)*msg).sum(2)
        heads=self.head(torch.cat([h,incoming,outgoing],-1))
        pooled=torch.cat([(h*valid[:,:,None]).sum(1)/n[:,None],heads.masked_fill(~valid[:,:,None],-1e6).amax(1),
                          (heads.sigmoid()*valid[:,:,None]).sum(1)],-1)
        u=heads[...,0]
        p=(z[...,1]+z[...,1].transpose(1,2))*.5
        return u,p,self.size(pooled),heads[...,1:],z[...,2],mask


def targets(path,keys,space):
    d.require(d.sha(path)==d.SOURCES['mus'],'training data')
    y=[]
    last=[]
    links=torch.zeros(len(keys),20,20)
    questions=[]
    with path.open() as f:
        for i,(uid,r) in enumerate(zip(keys,map(json.loads,f),strict=True)):
            d.require(uid==d.digest('mus:'+r['id']),'train alignment')
            ds=r['question_decomposition']
            order=[s['paragraph_support_idx'] for s in ds]
            gold=tuple(j for j,p in enumerate(r['paragraphs']) if p['is_supporting'])
            d.require(sorted(order)==list(gold),'annotation consistency')
            y.append(space.lookup[gold])
            last.append(order[-1])
            questions.append((r['question'],len(gold)))
            for j,s in enumerate(ds):
                for v in re.findall(r'#(\d+)',s['question']):
                    if 1<=int(v)<=j:
                        links[i,order[int(v)-1],order[j]]=1
    return torch.tensor(y),torch.tensor(last),links,questions


def loss(net,batch,space,y,last,parents):
    x,a,n=batch
    u,p,bias,aux,link,mask=net(x,a,n)
    valid=mask.any(1)
    sizes=space.length[y]
    energy=space.scores(u,p,n)+bias[:,space.length]
    term=F.cross_entropy(energy,y,reduction='none')
    local=F.binary_cross_entropy_with_logits(aux[:,:,0],space.nodes[y],pos_weight=torch.tensor(5.),reduction='none')
    terminal=F.cross_entropy(aux[:,:,1].masked_fill(~valid,-1e6),last,reduction='none')
    bridge=F.binary_cross_entropy_with_logits(link,parents,pos_weight=torch.tensor(35.),reduction='none')
    weights=torch.tensor([1.,1.75,3.])[sizes]
    objective=term+.4*(local*valid).sum(1)/n+.25*terminal+.5*(bridge*mask).sum((1,2))/mask.sum((1,2))
    return (weights*objective).sum()/weights.sum()


def fit(batch,space,labels,ids,seed,path):
    d.require(not path.exists(),'existing model')
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Joint()
    model.normalize(batch,ids)
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.01)
    for epoch in range(EPOCHS):
        total=0.
        indices=rng.permutation(ids)
        for start in range(0,len(ids),128):
            ix=indices[start:start+128]
            opt.zero_grad(set_to_none=True)
            value=loss(model,[x[ix] for x in batch],space,*(t[ix] for t in labels))
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=len(ix)*value.item()
        if epoch in (0,4,9,EPOCHS-1):
            print(len(ids),seed,epoch+1,round(total/len(ids),4),flush=True)
    save_file(model.state_dict(),str(path))


def train(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    fit_ids,valid,meta=partition(args.train)
    keys,data=tensors(args.features,args.tokens,True)
    space=Space()
    y,last,parents,q=targets(args.train,keys,space)
    args.out.mkdir(mode=0o700,exist_ok=False)
    if args.stage=='pilot':
        _,_,_,order,parent=cm.targets(args.train,keys)
        cm.fit(cm.cf.load(args.features,True)[1],order,parent,fit_ids,args.out/'chain.safetensors')
    ids=fit_ids if args.stage=='pilot' else np.arange(len(keys))
    meta=dict(stage=args.stage,n=len(ids),split=meta,epochs=EPOCHS,source=d.sha(__file__),tokens=read(args.tokens/'train.json')['sha'],models={})
    for seed in SEEDS:
        path=args.out/f'{seed}.safetensors'
        fit(data,space,(y,last,parents),ids,seed,path)
        meta['models'][str(seed)]=d.sha(path)
    e.save(args.out/'fit.json',meta)
    print(meta,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('pilot','full'))
    for k in ('train','features','tokens','out'):
        cli.add_argument(k,type=Path)
    train(cli.parse_args())
