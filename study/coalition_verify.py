"""Train a whole-coalition verifier with matched replacement and cardinality negatives."""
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
import span_search as tree
from span_encoder import Reader,si,d,e,read,partition,SEED

WIDTH=224
BATCH=16
EPOCHS=2


def pack(ids,sep,rows,sets):
    tokens=np.zeros((len(rows),WIDTH),dtype=np.int32)
    starts=np.zeros((len(rows),4),dtype=np.int32)
    for row,(i,slate) in enumerate(zip(rows,sets,strict=True)):
        l=sep[i,0,0]
        tokens[row,:l]=ids[i,0,:l]
        per=(WIDTH-l)//len(slate)
        for j,doc in enumerate(slate):
            starts[row,j]=l
            x=ids[i,doc]
            span=x[sep[i,doc,0]:np.count_nonzero(x)-1][:per-1]
            tokens[row,l:l+len(span)]=span
            l+=len(span)
            tokens[row,l]=102
            l+=1
    return tokens,starts


class Verifier(nn.Module):
    def __init__(self,model,encoder):
        super().__init__()
        net=Reader(model)
        net.load_state_dict(load_file(encoder/'encoder.safetensors'))
        self.bert=net.bert
        self.cls=nn.Sequential(nn.Dropout(.1),nn.Linear(384,1))
        self.doc=nn.Linear(384,1)

    def forward(self,ids,starts):
        pos=torch.arange(ids.shape[1],device=ids.device)[None,:]
        types=(pos>=starts[:,:1]).long()
        h=self.bert(ids,attention_mask=(ids!=0).long(),token_type_ids=types).last_hidden_state
        states=h.gather(1,starts[:,:,None].expand(-1,-1,h.shape[2]))
        return self.cls(h[:,0]).flatten().float(),self.doc(states).squeeze(2).float()


def objective(z,doc,starts,labels):
    gold=torch.zeros(len(z)//3,dtype=torch.long,device=z.device)
    y=torch.zeros_like(z)
    y[::3]=1.
    exact=F.binary_cross_entropy_with_logits(z,y)
    support=F.binary_cross_entropy_with_logits(doc,labels,reduction='none')
    valid=(starts!=0).float()
    return F.cross_entropy(z.view(-1,3),gold)+.5*exact+.5*(valid*support).sum()/valid.sum()


@torch.inference_mode()
def hard_sets(space,folder,data,ids,gold):
    nets=[]
    for seed in tree.s.sm.SEEDS:
        net=tree.s.sm.Joint()
        net.load_state_dict(load_file(folder/f'{seed}.safetensors'))
        nets.append(net.eval())
    blocks=[]
    for sl in np.array_split(ids,160):
        batch=[x[sl] for x in data]
        u,p,c=[sum(t)/len(nets) for t in zip(*(net(*batch)[:3] for net in nets))]
        score=space.scores(u,p,batch[2])+c[:,space.length]
        score[torch.arange(len(sl)),gold[sl]]=-torch.inf
        size=space.length[gold[sl]]
        same=space.length[None,:]==size[:,None]
        blocks.append(torch.stack([score.masked_fill(~ok,-torch.inf).topk(5).indices for ok in (same,~same)],1))
    return torch.cat(blocks).numpy()


def triples(space,idx,hard,gold,rng):
    order=rng.permutation(len(idx))
    rows=idx[order]
    ranks=rng.choice(5,(len(idx),2),p=[.5,.2,.15,.1,.05])
    negatives=hard[order[:,None],np.arange(2),ranks]
    selected=np.column_stack((gold[rows].numpy(),negatives)).ravel()
    sets=[rng.permutation(space.sets[j]) for j in selected]
    rows=np.repeat(rows,3)
    labels=np.zeros((len(sets),4),dtype='f')
    support=space.nodes[gold[rows]].numpy()
    for i,seq in enumerate(sets):
        labels[i,:len(seq)]=support[i,seq]
    return rows,sets,labels


def train(args):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    s=tree.s
    fit,v,split=partition(args.train)
    meta=read(args.encoder/'fit.json')
    pilot=args.stage=='pilot'
    reference=read(HERE/('span_plan.json' if pilot else 'span_routes.json'))
    d.require(meta==reference['pilot' if pilot else 'encoder']['fit'] and meta['weights']==d.sha(args.encoder/'encoder.safetensors'),'span encoder')
    old=read(HERE/('set_plan.json' if pilot else 'set_routes.json'))
    d.require(read(args.set_model/'fit.json')==old['pilot' if pilot else 'fit'],'negative sampler')
    space=s.Space()
    keys,data=s.sm.tensors(args.features,args.tokens,True)
    gold=s.sm.targets(args.train,keys,space)[0]
    idx=fit if pilot else np.arange(len(keys))
    d.require(meta['n']==len(idx) and meta['split']==split,'train population')
    hard=hard_sets(space,args.set_model,data,idx,gold)
    del data
    inputs=si.load(args.inputs,True,keys)
    ids,sep=inputs['ids'],inputs['sep']
    net=Verifier(args.model,args.encoder).to(args.device).train()
    opt=torch.optim.AdamW([dict(params=net.bert.encoder.parameters()),dict(params=[*net.cls.parameters(),*net.doc.parameters()])],weight_decay=.01,foreach=True)
    steps=EPOCHS*((len(idx)+BATCH-1)//BATCH)
    step=0
    warm=steps//10
    args.out.mkdir(mode=0o700,exist_ok=False)
    history=[]
    for epoch in range(EPOCHS):
        rows,sets,labels=triples(space,idx,hard,gold,rng)
        tokens,starts=pack(ids,sep,rows,sets)
        total=torch.zeros((),device=args.device)
        for i in range(0,len(rows),3*BATCH):
            sl=slice(i,i+3*BATCH)
            x,y=[torch.as_tensor(t[sl],dtype=torch.long,device=args.device) for t in (tokens,starts)]
            lab=torch.as_tensor(labels[sl],device=args.device)
            step+=1
            for group,lr in zip(opt.param_groups,(3e-5,3e-4)):
                group['lr']=lr*min(step/warm,(steps+1-step)/(steps+1-warm))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(args.device,dtype=torch.float16,enabled=args.device=='mps'):
                z,doc=net(x,y)
            loss=objective(z,doc,y,lab)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total+=loss.detach()*len(x)
            if step%200==0 or i==0:
                value=float(total)/(i+len(x))
                print(args.stage,step,steps,value,flush=True)
                d.require(np.isfinite(value),'nonfinite verifier loss')
        history.append(float(total)/len(rows))
        d.require(np.isfinite(history[-1]),'invalid epoch')
    d.require(step==steps and all(torch.isfinite(v.cpu()).all() for v in net.parameters()),'incomplete verifier')
    file=args.out/'verifier.safetensors'
    save_file(net.cpu().state_dict(),str(file))
    result=dict(stage=args.stage,n=len(idx),seed=SEED,epochs=EPOCHS,steps=steps,history=history,encoder=meta['weights'],
                code=d.sha(__file__),weights=d.sha(file),hard=d.digest(hard.tolist()),device=args.device)
    e.save(args.out/'fit.json',result)
    print(result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('pilot','full'))
    for k in ('train','features','tokens','set_model','inputs','model','encoder','out'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--device',choices=('mps','cpu'),default='mps')
    torch.set_num_threads(4)
    train(cli.parse_args())
