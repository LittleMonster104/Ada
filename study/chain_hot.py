"""Two-step Chain for HotpotQA: marginalize annotated pairs over the two possible orders."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from chain_model import Network,cf,d,e,read,BATCH,EPOCHS
from chain_encode import MINILM,texts,encode
from reader_panel import hot_rows,HOT_DEV


def corpus(source,train):
    pairs=d.rows('hot',source) if train else hot_rows(source)
    for k,(item,_) in pairs:
        yield d.digest(('hot:' if train else 'hotdev:')+k),item


def prepare(args):
    from dense_control import BertConfig,BertModel
    from tokenizers import Tokenizer
    for name,h in MINILM.items():
        d.require(d.sha(args.encoder/name)==h,name)
    tok=Tokenizer.from_file(str(args.encoder/'tokenizer.json'))
    model=BertModel(BertConfig.from_json_file(args.encoder/'config.json'))
    state=load_file(args.encoder/'model.safetensors')
    state.pop('embeddings.position_ids')
    model.load_state_dict(state)
    model.eval().to(device=args.device,dtype=torch.float16 if args.device=='mps' else torch.float32)
    args.work.mkdir(mode=0o700,exist_ok=False)
    for train,tag,source,size in [(True,'train',args.train,45224),(False,'dev',args.dev,7405)]:
        ix={}
        for uid,x in corpus(source,train):
            for s in texts(x):
                ix.setdefault(s,len(ix))
        vectors=encode(ix,model,tok,args.device)
        nodes=np.zeros((size,10,57),'f')
        edges=np.zeros((size,10,10,34),'f')
        counts=np.empty(size,np.int64)
        uids=[]
        for i,(uid,item) in enumerate(corpus(source,train)):
            n=len(item.docs)
            nodes[i,:n],edges[i,:n,:n]=cf.graph(item,vectors[[ix[s] for s in texts(item)]])
            counts[i]=n
            uids.append(uid)
        d.require(len(set(uids))==len(uids)==size and 2<=counts.min()<=counts.max()<=10,'input data')
        path=args.work/(tag+'.npz')
        with path.open('xb') as f:
            np.savez(f,nodes=nodes,edges=edges,counts=counts)
        meta=dict(uids=uids,sha=d.sha(path),model=MINILM,source=d.sha(source),strings=len(ix),features=d.sha(cf.__file__))
        e.save(args.work/(tag+'.json'),meta)
        print(tag,meta['sha'],len(ix),flush=True)
        del ix,vectors,nodes,edges


def load(folder,train):
    tag='train' if train else 'dev'
    meta=read(folder/(tag+'.json'))
    path=folder/(tag+'.npz')
    d.require(meta['source']==(d.SOURCES['hot'] if train else HOT_DEV) and meta['model']==MINILM and
              meta['features']==d.sha(cf.__file__) and meta['sha']==d.sha(path),'feature drift')
    with np.load(path,allow_pickle=False) as f:
        return meta['uids'],tuple(f[k] for k in ('nodes','edges','counts'))


def loss(net,data,targets):
    x,a,n=data
    b,m=x.shape[:2]
    h,local=net.start(x)
    mask=torch.arange(m)[None,:]>=n[:,None]
    first=net.step(h,a,targets[:,:0])[0].masked_fill(mask,-torch.inf).log_softmax(1)
    ids=torch.arange(b).repeat_interleave(2)
    root=targets.reshape(-1,1)
    forbidden=mask[ids].scatter(1,root,True)
    second=net.step(h[ids],a[ids],root)[0].masked_fill(forbidden,-torch.inf).log_softmax(1)
    paths=first.gather(1,targets)+second.gather(1,targets.flip(1).reshape(-1,1)).view(b,2)
    gold=torch.zeros_like(first).scatter(1,targets,1.)
    binary=F.binary_cross_entropy_with_logits(local[:,:,0],gold,reduction='none',pos_weight=torch.tensor(5.))
    return -paths.logsumexp(1).mean()+.6*binary.masked_fill(mask,0).sum()/n.sum()


def train(args):
    uids,data=load(args.work,True)
    labels=[]
    for uid,(key,gold) in zip(uids,d.rows('hot',args.train,True),strict=True):
        d.require(uid==d.digest('hot:'+key) and len(gold.support)==2,'training alignment')
        labels.append(sorted(gold.support))
    target=torch.tensor(labels)
    torch.manual_seed(d.SEED)
    rng=np.random.default_rng(d.SEED)
    net=Network()
    x,a,n=data
    # Normalization here uses the actual ten-slot HotpotQA layout, excluding all padded slots.
    for key,z in [('x',x),('a',a)]:
        total=sq=cnt=0
        for idx in np.array_split(np.arange(len(n)),64):
            ok=np.arange(10)<n[idx,None]
            if key=='a':
                ok=ok[:,:,None]&ok[:,None,:]&~np.eye(10,dtype=bool)
            v=z[idx][ok].astype('d')
            total=total+v.sum(0)
            sq=sq+np.square(v).sum(0)
            cnt+=len(v)
        mean=total/cnt
        getattr(net,key+'mean').copy_(torch.from_numpy(mean))
        getattr(net,key+'sd').copy_(torch.from_numpy(np.sqrt(np.maximum(sq/cnt-mean**2,.02**2))))
    tensors=list(map(torch.from_numpy,data))
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    args.out.mkdir(mode=0o700,exist_ok=False)
    for epoch in range(EPOCHS):
        ids=rng.permutation(len(uids))
        total=0.
        for start in range(0,len(ids),BATCH):
            idx=ids[start:start+BATCH]
            opt.zero_grad(set_to_none=True)
            l=loss(net,[z[idx] for z in tensors],target[idx])
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total+=l.item()*len(idx)
        print('epoch',epoch+1,total/len(ids),flush=True)
    checkpoint=args.out/'pair.safetensors'
    save_file(net.state_dict(),str(checkpoint))
    e.save(args.out/'fit.json',dict(n=len(labels),code=d.sha(__file__),model=d.sha(checkpoint),
           features=read(args.work/'train.json')['sha'],source=d.SOURCES['hot'],epochs=EPOCHS))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','train'))
    for k in ('train','dev','encoder','work','out'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--device',choices=('mps','cpu'),default='mps')
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(args.stage=='train')
    (prepare if args.stage=='prepare' else train)(args)
