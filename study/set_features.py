"""Frozen token alignments and residual phrase links for unordered support sets."""
import argparse
from collections import Counter
from pathlib import Path
import re
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from chain_encode import MINILM,items,d,e,DEV
from compare_routes import read


def vocabulary(source,train):
    index={}
    examples=[]
    for uid,item in items(source,train):
        keys=[item.question]+[t+' '+b for t,b in item.docs]
        examples.append((uid,[index.setdefault(s,len(index)) for s in keys]))
    return index,examples


def encode(index,model,tok,device):
    import torch
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    seq=[]
    texts=list(index)
    for start in range(0,len(index),2048):
        seq.extend(x.ids for x in tok.encode_batch(texts[start:start+2048]))
    lengths=np.array([len(s)-2 for s in seq])
    offsets=np.r_[0,lengths.cumsum()]
    order=np.argsort(lengths,kind='stable')
    hidden=np.empty((offsets[-1],384),np.float16)
    with torch.inference_mode():
        for pos in range(0,len(order),96):
            ids=order[pos:pos+96]
            width=(len(seq[ids[-1]])+15)//16*16
            batch=torch.tensor([seq[i]+[0]*(width-len(seq[i])) for i in ids],device=device)
            h=model(input_ids=batch,attention_mask=(batch!=0).long()).last_hidden_state
            vectors=torch.nn.functional.normalize(h.float(),dim=-1).half().cpu().numpy()
            for i,v in zip(ids,vectors):
                hidden[offsets[i]:offsets[i+1]]=v[1:1+lengths[i]]
    print('token vectors',hidden.shape,flush=True)
    return hidden,offsets,seq


def align(hidden,offsets,seq,ids):
    q,*docs=ids
    vec=hidden[offsets[q]:offsets[q+1]].astype('f')
    parts=np.concatenate([hidden[offsets[i]:offsets[i+1]] for i in docs]).astype('f')
    start=np.r_[0,np.cumsum([offsets[i+1]-offsets[i] for i in docs[:-1]])]
    values=np.maximum.reduceat(parts@vec.T,start,axis=0)
    sets=[set(seq[i][1:-1]) for i in docs]
    overlap=np.array([[w in s for w in seq[q][1:-1]] for s in sets],dtype='f')
    return np.stack([values,overlap],axis=-1)


def phrases(item):
    q=set(re.findall(r'\w+',item.question.casefold()))
    residual=[]
    titles=[]
    for title,body in item.docs:
        sets=[]
        for text in (title,body):
            seq=re.findall(r'\w+',text.casefold())
            sets.append({tuple(seq[i:i+j]) for j in (1,2,3) for i in range(len(seq)-j+1)
                         if seq[i] not in e.STOP and seq[i+j-1] not in e.STOP and not q.issuperset(seq[i:i+j])})
        titles.append(sets[0])
        residual.append(sets[1])
    n=len(titles)
    occurrences=Counter(w for a,b in zip(titles,residual) for w in a|b)
    inverted={}
    for i,words in enumerate(residual):
        for w in words:
            if occurrences[w]>1:
                inverted.setdefault(w,[]).append(i)
    out=np.zeros((n,n,9),dtype='f')
    for j,(title,body) in enumerate(zip(titles,residual)):
        for w in title|body:
            for i in inverted.get(w,()):
                if i==j:
                    continue
                offset=len(w)-1
                out[i,j,offset]+=1
                if occurrences[w]==2:
                    out[i,j,offset+3]+=1
                if w in title:
                    out[i,j,offset+6]+=1
    return np.log1p(out)


def make(args):
    from dense_control import BertConfig,BertModel,load_file,torch
    from tokenizers import Tokenizer
    for name,sha in MINILM.items():
        d.require(d.sha(args.model/name)==sha,name)
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(args.model/'tokenizer.json'))
    net=BertModel(BertConfig.from_json_file(args.model/'config.json'))
    state=load_file(args.model/'model.safetensors')
    state.pop('embeddings.position_ids')
    net.load_state_dict(state)
    net.eval().to(device=args.device,dtype=torch.float16 if args.device=='mps' else torch.float32)
    args.out.mkdir(mode=0o700,exist_ok=False)
    for tag,path,train in [('train',args.train,True),('dev',args.dev,False)]:
        index,examples=vocabulary(path,train)
        hidden,offsets,seq=encode(index,net,tok,args.device)
        match=np.zeros((len(examples),20,64,2),'f')
        links=np.zeros((len(examples),20,20,9),'f')
        for i,((uid,keys),(key,item)) in enumerate(zip(examples,items(path,train),strict=True)):
            d.require(uid==key,'source order')
            x=align(hidden,offsets,seq,keys)[:,:64]
            n,l=x.shape[:2]
            match[i,:n,:l]=x
            links[i,:n,:n]=phrases(item)
            if i%4000==0:
                print(tag,i,flush=True)
        del hidden,seq
        d.require(np.isfinite(match).all() and np.isfinite(links).all(),'invalid features')
        output=args.out/(tag+'.npz')
        with output.open('xb') as f:
            np.savez(f,match=match,links=links)
        meta=dict(ids=d.digest([k for k,_ in examples]),model=MINILM,source=d.sha(path),sha=d.sha(output),code=d.sha(__file__))
        e.save(args.out/(tag+'.json'),meta)
        print(tag,meta,flush=True)


def load(path,train,keys):
    tag='train' if train else 'dev'
    meta=read(path/(tag+'.json'))
    target=path/(tag+'.npz')
    d.require(meta['ids']==d.digest(keys) and meta['model']==MINILM and meta['source']==(d.SOURCES['mus'] if train else DEV)
              and meta['sha']==d.sha(target) and meta['code']==d.sha(__file__),'token feature drift')
    with np.load(target,allow_pickle=False) as f:
        return f['match'],f['links']


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('train','dev','model','out'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--device',choices=('mps','cpu'),default='mps')
    make(cli.parse_args())
