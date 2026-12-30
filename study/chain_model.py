"""Learn next-hop, sender, support and answer-location targets from MuSiQue training only."""
import argparse
import json
from pathlib import Path
import re
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import chain_features as cf
from chain_features import d,e,read

EPOCHS=16
BATCH=192


def targets(path,uids):
    d.require(d.sha(path)==d.SOURCES['mus'],'training data')
    calib=[r['uid'] for r in read(HERE/'route_results.json')['rows'] if r['dataset']=='mus']
    d.require(d.digest(calib)=='ab8acfb1ced8eeaef7858e05f7eb94dd71b6507ff6c29bea880721b294c9b0a2','tuning keys')
    cal=set(calib)
    valid=[]
    questions=[]
    roots=[]
    order=np.full((len(uids),4),-1,dtype=np.int64)
    parents=np.zeros((len(uids),4,3),dtype='f')
    with path.open() as f:
        for i,(uid,r) in enumerate(zip(uids,map(json.loads,f),strict=True)):
            d.require(d.digest('mus:'+r['id'])==uid,'training alignment')
            steps=r['question_decomposition']
            seq=[p['paragraph_support_idx'] for p in steps]
            d.require(sorted(seq)==[j for j,p in enumerate(r['paragraphs']) if p['is_supporting']],'support mismatch')
            d.require(r['answer'].casefold() in r['paragraphs'][seq[-1]]['paragraph_text'].casefold(),'answer location')
            order[i,:len(seq)]=seq
            for j,p in enumerate(steps):
                for k in re.findall(r'#(\d+)',p['question']):
                    if 1<=int(k)<=j:
                        parents[i,j,int(k)-1]=1
            questions.append(r['question'])
            roots.append({p['id'] for p in steps})
            if uid in cal:
                valid.append(i)
    blocked=set.union(*(roots[i] for i in valid))
    seen={d.norm(questions[i]) for i in valid}
    fit=[i for i,g in enumerate(roots) if not g & blocked and d.norm(questions[i]) not in seen]
    d.require((len(fit),len(valid))==(18022,128),'split')
    return np.array(fit),np.array(valid),questions,torch.from_numpy(order),torch.from_numpy(parents)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        for key,dim in [('x',57),('a',34)]:
            self.register_buffer(key+'mean',torch.zeros(dim))
            self.register_buffer(key+'sd',torch.ones(dim))
        self.node=nn.Sequential(nn.Linear(57,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,32),nn.SiLU())
        self.local=nn.Linear(32,2)
        self.link=nn.Sequential(nn.Linear(34+64+2,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,33))
        self.next=nn.Sequential(nn.Linear(32+32+4,48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,2))

    def normalize(self,data,fit):
        x,a,n=data
        for key,z in [('x',x),('a',a)]:
            total=sq=cnt=0
            for idx in np.array_split(fit,64):
                ok=np.arange(20)<n[idx,None]
                if key=='a':
                    ok=(ok[:,:,None]&ok[:,None,:])&~np.eye(20,dtype=bool)
                v=z[idx][ok].astype('d')
                total=total+v.sum(0)
                sq=sq+np.square(v).sum(0)
                cnt+=len(v)
            mean=total/cnt
            sd=np.sqrt(np.maximum(sq/cnt-mean**2,.02**2))
            getattr(self,key+'mean').copy_(torch.from_numpy(mean))
            getattr(self,key+'sd').copy_(torch.from_numpy(sd))

    def start(self,x):
        h=self.node(((x-self.xmean)/self.xsd).clamp(-6,6))
        return h,self.local(h)

    def step(self,h,a,prefix,first=False):
        batch,n,_=h.shape
        depth=prefix.shape[1]
        depth_code=F.one_hot(torch.full((batch,),depth),4).float()[:,None,:].expand(-1,n,-1)
        attention=None
        if depth:
            send=prefix[:,:1] if first else prefix
            idx=torch.arange(batch)[:,None]
            src=h[idx,send][:,:,None,:].expand(-1,-1,n,-1)
            to=h[:,None].expand_as(src)
            edge=((a[idx,send]-self.amean)/self.asd).clamp(-6,6)
            pos=torch.arange(send.shape[1])[None,:,None,None].expand(batch,-1,n,1)
            message=self.link(torch.cat([edge,src,to,pos.float(),(pos==depth-1).float()],-1))
            attention=message[:,:,:,0].log_softmax(1)
            value=(attention.exp().unsqueeze(-1)*message[:,:,:,1:]).sum(1)
        else:
            value=torch.zeros_like(h)
        scores=self.next(torch.cat([h,value,depth_code],-1))
        return scores[:,:,0],scores[:,:,1],attention


def loss(net,batch,order,parent):
    x,a,n=batch
    idx=torch.arange(len(n))
    mask=torch.arange(x.shape[1])[None,:]>=n[:,None]
    h,local=net.start(x)
    sizes=(order>=0).sum(1)
    last=order[idx,sizes-1]
    support=(torch.arange(x.shape[1])[None,:,None]==order[:,None,:]).any(-1).float()
    binary=F.binary_cross_entropy_with_logits(local[:,:,0],support,reduction='none',pos_weight=torch.tensor(5.))
    loss=.6*binary.masked_fill(mask,0).sum()/n.sum()+.3*F.cross_entropy(local[:,:,1].masked_fill(mask,-1e6),last)
    for t in range(4):
        ids=idx[sizes>t]
        if not len(ids):
            continue
        prefix=order[ids,:t]
        valid=mask[ids].scatter(1,prefix,True)
        target=order[ids,t]
        scores,end,att=net.step(h[ids],a[ids],prefix)
        l=F.cross_entropy(scores.masked_fill(valid,-1e6),target,reduction='sum')
        if t in (1,2):
            is_last=(sizes[ids]==t+1).float()
            l=l+F.binary_cross_entropy_with_logits(end.gather(1,target[:,None]).flatten(),is_last,reduction='sum')
        if t>=2:
            label=parent[ids,t,:t]
            label=label/label.sum(1,keepdim=True).clamp(min=1)
            l=l-.25*(att[torch.arange(len(ids)),:,target]*label).sum()
        loss=loss+l/len(n)
    return loss


def fit(data,order,parent,ids,out):
    torch.manual_seed(d.SEED)
    net=Network()
    net.normalize(data,ids)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    rng=np.random.default_rng(d.SEED)
    tensors=[torch.from_numpy(a) for a in data]
    for epoch in range(EPOCHS):
        order_ids=rng.permutation(ids)
        total=0.
        for start in range(0,len(order_ids),BATCH):
            idx=order_ids[start:start+BATCH]
            opt.zero_grad(set_to_none=True)
            value=loss(net,[z[idx] for z in tensors],order[idx],parent[idx])
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=value.item()*len(idx)
        print(len(ids),epoch+1,round(total/len(ids),5),flush=True)
    d.require(not out.exists(),'existing checkpoint')
    save_file(net.state_dict(),str(out))
    return net.eval()


def fetch(folder,name,features):
    info=read(folder/'training.json')
    d.require(info['code']==d.sha(__file__) and info['features']==read(features/'train.json')['sha'],'fit provenance')
    path=folder/(name+'.safetensors')
    d.require(info[name]==d.sha(path),'weights drift')
    net=Network()
    net.load_state_dict(load_file(path))
    return net.eval()


def run(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    uids,data=cf.load(args.features,True)
    fit_ids,valid,questions,order,parents=targets(args.train,uids)
    args.out.mkdir(mode=0o700,exist_ok=False)
    meta=dict(code=d.sha(__file__),features=read(args.features/'train.json')['sha'],epochs=EPOCHS,
              tuning=d.digest([uids[i] for i in valid]),fit=len(fit_ids),valid=len(valid),all=len(uids))
    for group,ids in [('pilot',fit_ids),('full',np.arange(len(uids)))]:
        path=args.out/(group+'.safetensors')
        fit(data,order,parents,ids,path)
        meta[group]=d.sha(path)
    e.save(args.out/'training.json',meta)
    print(meta)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('train','features','out'):
        cli.add_argument(k,type=Path)
    run(cli.parse_args())
