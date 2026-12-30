"""Train a joint support, answer-boundary and count cross-encoder on MuSiQue training only."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import span_inputs as si
from span_inputs import d,e,read
from set_panel import partition
from chain_features import load as features

SEED=20261230
EPOCHS=2
BATCH=80


class Reader(nn.Module):
    def __init__(self,folder):
        super().__init__()
        from dense_control import BertConfig,BertModel
        for name,h in si.MINILM.items():
            d.require(d.sha(folder/name)==h,'MiniLM provenance')
        self.bert=BertModel(BertConfig.from_json_file(folder/'config.json'),add_pooling_layer=False)
        state=load_file(folder/'model.safetensors')
        for name in ('embeddings.position_ids','pooler.dense.weight','pooler.dense.bias'):
            state.pop(name)
        self.bert.load_state_dict(state)
        self.bert.embeddings.requires_grad_(False)
        self.cls=nn.Sequential(nn.Dropout(.1),nn.Linear(384,6))
        self.span=nn.Linear(384,2)

    def forward(self,ids,sep):
        pos=torch.arange(ids.shape[1],device=ids.device)[None,:]
        valid=ids!=0
        h=self.bert(ids,attention_mask=valid.long(),token_type_ids=(pos>=sep[:,:1]).long()).last_hidden_state
        z=self.cls(h[:,0]).float()
        span=self.span(h).float()
        mask=(pos>=sep[:,1:])&valid&(ids!=102)
        return z,span.masked_fill(~(mask|(pos==0))[:,:,None],-1e4)


def objective(z,span,labels):
    role=labels[:,0]
    length=labels[:,1]
    target=labels[:,2:]
    use=(role==0)|(target[:,0]>0)
    weight=use.float()*(1.+.5*(role==1).float())
    bounds=F.cross_entropy(span,target,reduction='none').mean(1)
    return (F.cross_entropy(z[:,:3],role)+.35*F.cross_entropy(z[:,3:],length)+
            .7*(bounds*weight).sum()/weight.sum().clamp_min(1))


def sample(data,x,n,ids,rng):
    support=data['labels'][:,:,0]>0
    scores=x[:,:,29]+.1*x[:,:,28]+.04*x[:,:,13]
    scores=scores+.11*rng.gumbel(size=scores.shape)
    scores[support]=np.inf
    scores[np.arange(20)>=n[:,None]]=-np.inf
    selected=np.argsort(-scores[ids],axis=1,kind='stable')[:,:5]
    row=np.repeat(ids,5)
    col=selected.ravel()
    d.require(np.all(col<n[row]) and support[row,col].sum()==support[ids].sum(),'training sampler')
    order=rng.permutation(len(row))
    return row[order],col[order]


def train(args):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    fit,_,split=partition(args.train)
    keys,(x,edges,n)=features(args.features,True)
    del edges
    data=si.load(args.inputs,True,keys)
    ids=fit if args.stage=='pilot' else np.arange(len(n))
    net=Reader(args.model).to(args.device).train()
    heads=[*net.cls.parameters(),*net.span.parameters()]
    opt=torch.optim.AdamW([dict(params=net.bert.encoder.parameters()),dict(params=heads)],weight_decay=.01,foreach=True)
    steps=EPOCHS*((5*len(ids)+BATCH-1)//BATCH)
    warm=steps//10
    args.out.mkdir(mode=0o700,exist_ok=False)
    history=[]
    j=0
    for epoch in range(EPOCHS):
        rows,cols=sample(data,x,n,ids,rng)
        total=torch.zeros((),device=args.device)
        for i in range(0,len(rows),BATCH):
            idx=rows[i:i+BATCH],cols[i:i+BATCH]
            batch=[torch.from_numpy(data[k][idx]).to(device=args.device,dtype=torch.long) for k in ('ids','sep','labels')]
            j+=1
            scale=min(j/warm,(steps+1-j)/(steps+1-warm))
            for group,lr in zip(opt.param_groups,(4e-5,3e-4)):
                group['lr']=lr*scale
            opt.zero_grad(set_to_none=True)
            with torch.autocast(args.device,dtype=torch.float16,enabled=args.device=='mps'):
                z,span=net(*batch[:2])
            loss=objective(z,span,batch[-1])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total+=loss.detach()*len(batch[0])
            if j%200==0 or i==0:
                value=float(total)/(i+len(batch[0]))
                print(args.stage,j,steps,value,flush=True)
                d.require(np.isfinite(value),'nonfinite objective')
        history.append(float(total)/len(rows))
        d.require(np.isfinite(history[-1]),'epoch objective')
    d.require(j==steps and all(torch.isfinite(v.cpu()).all() for v in net.parameters()),'training incomplete')
    target=args.out/'encoder.safetensors'
    save_file(net.cpu().state_dict(),str(target))
    meta=dict(stage=args.stage,split=split,n=len(ids),seed=SEED,epochs=EPOCHS,steps=steps,history=history,
              code=d.sha(__file__),weights=d.sha(target),inputs=read(args.inputs/'train.json')['sha'],device=args.device)
    e.save(args.out/'fit.json',meta)
    print(meta,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('pilot','full'))
    for k in ('train','features','inputs','model','out'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--device',choices=('cpu','mps'),default='mps')
    torch.set_num_threads(4)
    train(cli.parse_args())
