"""Infer span transfers using only question and candidate token IDs."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import span_encoder as enc
from span_encoder import si,read,d,e,partition,load_file


def transfers(ids,sep,bounds,skip):
    n=len(ids)
    docs=[]
    title=[]
    q=set(ids[0,:sep[0,0]].tolist())
    for x,(begin,body) in zip(ids,sep,strict=True):
        end=int(np.count_nonzero(x))-1
        title.append(x[begin:body-1].tolist())
        docs.append((title[-1],x[body:end].tolist()))
    index={}
    for j,parts in enumerate(docs):
        for part in parts:
            for pos,w in enumerate(part):
                index.setdefault(w,[]).append((j,part,pos))
    out=np.zeros((n,n,2),'f')
    for i,(x,b) in enumerate(zip(ids,bounds,strict=True)):
        start=int(sep[i,1]);stop=int(np.count_nonzero(x))-1
        for l in range(start,stop):
            for r in range(l,min(stop,l+8)):
                value=(b[l,0]+b[r,1]-b[0,0]-b[0,1])*.5
                if value < -5:
                    continue
                tokens=x[l:r+1].tolist()
                if not (set(tokens)-q-skip):
                    continue
                for j,part,pos in index[tokens[0]]:
                    if j==i or part[pos:pos+len(tokens)]!=tokens:
                        continue
                    out[i,j,0]=max(out[i,j,0],value+5)
                    if part is title[j]:
                        out[i,j,1]=max(out[i,j,1],value+5)
    return out


def blocked(model):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(model/'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    words=sorted(set(e.STOP)|set('.,;:!?\'"-()[]/%&'))
    return {z.ids[0] for z in tok.encode_batch(words,add_special_tokens=False) if len(z.ids)==1}|{0,100,101,102}


@torch.inference_mode()
def infer(net,ids,sep,device):
    loc=np.where(ids[:,:,0]>0)
    z=np.zeros((*ids.shape[:2],6),'f')
    b=np.zeros((*ids.shape,2),'f')
    for j in range(0,len(loc[0]),96):
        idx=tuple(a[j:j+96] for a in loc)
        x,y=[torch.from_numpy(v[idx]).to(device=device,dtype=torch.long) for v in (ids,sep)]
        with torch.autocast(device,dtype=torch.float16,enabled=device=='mps'):
            cls,span=net(x,y)
        z[idx]=cls.cpu().numpy()
        b[idx]=span.cpu().numpy()
    d.require(np.isfinite(z).all() and np.isfinite(b).all(),'invalid encoder outputs')
    return z,b


def compute(args):
    fit=read(args.weights/'fit.json')
    checkpoint=args.weights/'encoder.safetensors'
    d.require(fit['code']==d.sha(enc.__file__) and fit['weights']==d.sha(checkpoint) and fit['stage']==args.stage,'encoder')
    pilot=args.stage=='pilot'
    keys=[uid for uid,_ in si.items(args.source,pilot)]
    data=si.load(args.inputs,pilot,keys)
    ids,sep=data['ids'],data['sep']
    if pilot:
        _,v,meta=partition(args.source)
        d.require(meta==fit['split'],'calibration split')
        keys=[keys[i] for i in v]
        ids,sep=ids[v],sep[v]
    net=enc.Reader(args.model)
    net.load_state_dict(load_file(checkpoint))
    z,b=infer(net.eval().to(args.device),ids,sep,args.device)
    skip=blocked(args.model)
    links=np.zeros((len(keys),20,20,2),'f')
    for i,(x,y,g) in enumerate(zip(ids,sep,b,strict=True)):
        n=int((x[:,0]>0).sum())
        links[i,:n,:n]=transfers(x[:n],y[:n],g[:n],skip)
    outputs=dict(logits=z,links=links)
    with args.out.open('xb') as f:
        np.savez(f,**outputs)
    result=dict(fit=fit,keys=d.digest(keys),source=d.sha(__file__),sha=d.sha(args.out),device=args.device)
    e.save(args.out.with_suffix('.json'),result)
    print(args.stage,result,'positive',int((links[...,0]>5).sum()),flush=True)


def load(path,stage,keys):
    meta=read(path.with_suffix('.json'))
    d.require(meta['fit']['stage']==stage and meta['keys']==d.digest(keys) and meta['source']==d.sha(__file__) and
              meta['fit']['code']==d.sha(enc.__file__) and meta['sha']==d.sha(path),'inference provenance')
    with np.load(path,allow_pickle=False) as f:
        return meta,torch.from_numpy(f['logits']),torch.from_numpy(f['links'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('pilot','full'))
    for name in ('source','inputs','model','weights','out'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--device',choices=('mps','cpu'),default='mps')
    torch.set_num_threads(4)
    compute(cli.parse_args())
