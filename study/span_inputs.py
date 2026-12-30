"""Build label-free cross-encoder inputs and training-only answer-span targets."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from chain_encode import items,MINILM,d,e,DEV
from compare_routes import read

MAX=144


def tokenize(source,train,model):
    from tokenizers import Tokenizer
    tokfile=model/'tokenizer.json'
    d.require(d.sha(tokfile)==MINILM[tokfile.name],'tokenizer')
    tok=Tokenizer.from_file(str(tokfile))
    tok.no_padding()
    tok.no_truncation()
    index={}
    keys=[]
    rows=[]
    for uid,item in items(source,train):
        keys.append(uid)
        rows.append([index.setdefault(s,len(index)) for s in (item.question,*(t+' [SEP] '+b for t,b in item.docs))])
    seq=[]
    offsets=[]
    texts=list(index)
    for i in range(0,len(texts),2048):
        for enc in tok.encode_batch(texts[i:i+2048],add_special_tokens=False):
            seq.append(enc.ids)
            offsets.append(enc.offsets)
    return keys,rows,seq,offsets


def pack(rows,seq):
    ids=np.zeros((len(rows),20,MAX),dtype=np.int32)
    sep=np.zeros((len(rows),20,2),dtype=np.int32)
    for i,(q,*docs) in enumerate(rows):
        question=[101]+seq[q]+[102]
        for j,doc in enumerate(docs):
            tokens=question+seq[doc][:MAX-1-len(question)]+[102]
            ids[i,j,:len(tokens)]=tokens
            sep[i,j]=len(question),len(question)+seq[doc].index(102)+1
    d.require((sep[...,1]<MAX-1).all(),'no body tokens')
    return ids,sep


def targets(source,keys,rows,offsets,sep):
    d.require(d.sha(source)==d.SOURCES['mus'],'training labels only')
    labels=np.zeros((len(keys),20,4),dtype=np.int32)
    with source.open() as f:
        for i,(r,uid) in enumerate(zip(map(json.loads,f),keys,strict=True)):
            d.require(d.digest('mus:'+r['id'])==uid,'alignment')
            steps=r['question_decomposition']
            labels[i,:,1]=len(steps)-2
            for t,step in enumerate(steps):
                j=step['paragraph_support_idx']
                p=r['paragraphs'][j]
                answer=step['answer'].lower()
                pos=p['paragraph_text'].lower().index(answer)
                start=len(p['title']+' [SEP] ')+pos
                end=start+len(answer)
                span=[k+int(sep[i,j,0]) for k,(left,right) in enumerate(offsets[rows[i][1+j]]) if left<end and right>start]
                labels[i,j,0]=2 if t==len(steps)-1 else 1
                if span and span[-1]<MAX-1 and span[0]>=sep[i,j,1]:
                    labels[i,j,2:]=span[0],span[-1]
    d.require(np.bincount(labels[:,:,0].ravel())[1:].tolist()==[26675,19938],'training roles')
    print('span labels',int((labels[:,:,2]>0).sum()),flush=True)
    return labels


def write(source,train,model,out):
    keys,rows,seq,offsets=tokenize(source,train,model)
    ids,sep=pack(rows,seq)
    data=dict(ids=ids,sep=sep)
    if train:
        data['labels']=targets(source,keys,rows,offsets,sep)
    tag='train' if train else 'dev'
    path=out/(tag+'.npz')
    with path.open('xb') as f:
        np.savez(f,**data)
    meta=dict(source=d.sha(source),keys=d.digest(keys),model=MINILM,code=d.sha(__file__),sha=d.sha(path))
    e.save(out/(tag+'.json'),meta)
    print(tag,meta,flush=True)


def load(folder,train,keys):
    tag='train' if train else 'dev'
    meta=read(folder/(tag+'.json'))
    path=folder/(tag+'.npz')
    d.require(meta['source']==(d.SOURCES['mus'] if train else DEV) and meta['keys']==d.digest(keys) and
              meta['model']==MINILM and meta['code']==d.sha(__file__) and meta['sha']==d.sha(path),'token inputs')
    with np.load(path,allow_pickle=False) as f:
        d.require(set(f.files)==({'ids','sep','labels'} if train else {'ids','sep'}),'target isolation')
        return {k:f[k] for k in f.files}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('train','dev','model','out'):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    args.out.mkdir(mode=0o700,exist_ok=False)
    write(args.train,True,args.model,args.out)
    write(args.dev,False,args.model,args.out)
