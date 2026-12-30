"""Fine-tune an independent question-only support count classifier."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from span_encoder import Reader,si,d,e,read,partition,SEED

EPOCHS=4
BATCH=96


class Counter(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.bert=Reader(model).bert
        self.head=nn.Sequential(nn.Dropout(.1),nn.Linear(384,3))

    def forward(self,q):
        h=self.bert(q,attention_mask=(q!=0).long()).last_hidden_state
        return self.head(h[:,0]).float()


def questions(data):
    length=data['sep'][:,0,0]
    d.require(max(length)<=64,'question length')
    return np.where(np.arange(64)<length[:,None],data['ids'][:,0,:64],0)


def fit(args):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    train,v,split=partition(args.train)
    keys=[uid for uid,_ in si.items(args.train,True)]
    data=si.load(args.inputs,True,keys)
    y=data['labels'][:,0,1]
    q=questions(data)
    if args.stage=='pilot':
        target=q[v]
        ids=[keys[i] for i in v]
    else:
        train=np.arange(len(q))
        ids=[uid for uid,_ in si.items(args.dev,False)]
        target=questions(si.load(args.inputs,False,ids))
    args.out.mkdir(mode=0o700,exist_ok=False)
    model=Counter(args.model).to(args.device).train()
    weight=(len(train)/(3*np.bincount(y[train])))**.5
    w=torch.tensor(weight,dtype=torch.float32,device=args.device)
    opt=torch.optim.AdamW([dict(params=model.bert.encoder.parameters()),dict(params=model.head.parameters())],weight_decay=.01,foreach=True)
    steps=EPOCHS*((len(train)+BATCH-1)//BATCH)
    warm=steps//10
    step=0
    history=[]
    for epoch in range(EPOCHS):
        order=rng.permutation(train)
        total=torch.zeros((),device=args.device)
        for i in range(0,len(train),BATCH):
            ix=order[i:i+BATCH]
            x,t=[torch.as_tensor(a[ix],device=args.device,dtype=torch.long) for a in (q,y)]
            step+=1
            for group,lr in zip(opt.param_groups,(5e-5,4e-4)):
                group['lr']=lr*min(step/warm,(steps+1-step)/(steps+1-warm))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(args.device,dtype=torch.float16,enabled=args.device=='mps'):
                z=model(x)
            loss=F.cross_entropy(z,t,weight=w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=loss.detach()*len(ix)
        history.append(float(total)/len(train))
        d.require(np.isfinite(history[-1]),'count loss')
        print(args.stage,epoch+1,history[-1],flush=True)
    model.eval()
    values=[]
    with torch.inference_mode():
        for i in range(0,len(target),BATCH):
            x=torch.as_tensor(target[i:i+BATCH],device=args.device,dtype=torch.long)
            with torch.autocast(args.device,dtype=torch.float16,enabled=args.device=='mps'):
                values.append(model(x).cpu().numpy())
    logits=np.concatenate(values)
    d.require(np.isfinite(logits).all() and step==steps,'count predictions')
    if args.stage=='pilot':
        print('pilot confusion',np.bincount(3*y[v]+logits.argmax(1),minlength=9).reshape(3,3),flush=True)
    file=args.out/'count.safetensors'
    save_file(model.cpu().state_dict(),str(file))
    with (args.out/'count.npy').open('xb') as f:
        np.save(f,logits,allow_pickle=False)
    result=dict(stage=args.stage,split=split,n=len(train),device=args.device,weights=d.sha(file),code=d.sha(__file__),
                seed=SEED,epochs=EPOCHS,history=history,keys=d.digest(ids),sha=d.sha(args.out/'count.npy'))
    e.save(args.out/'fit.json',result)
    print(d.digest(result),flush=True)


def load(folder,keys,fit):
    meta=read(folder/'fit.json')
    d.require(all(meta[k]==fit[k] for k in ('stage','split','n')) and meta['code']==d.sha(__file__) and
              meta['keys']==d.digest(keys) and meta['sha']==d.sha(folder/'count.npy'),'count provenance')
    return meta,torch.from_numpy(np.load(folder/'count.npy',allow_pickle=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('pilot','full'))
    for name in ('train','dev','inputs','model','out'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--device',choices=('mps','cpu'),default='mps')
    torch.set_num_threads(4)
    fit(cli.parse_args())
