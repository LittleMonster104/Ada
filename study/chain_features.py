"""Build local question, paragraph and directed-link features, separately for each split."""
import argparse
from collections import Counter
import math
from pathlib import Path
import re
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import chain_encode as enc
from chain_encode import d,e
from compare_routes import read


def token(s):
    return re.findall(r'\w+',s)


def span(s):
    return {x.casefold() for x in s if x[0].isupper() or x.isnumeric()}-e.STOP


def bigrams(s):
    return set(zip(s,s[1:]))


def graph(item,vec):
    n=len(item.docs)
    q=token(item.question)
    qw=[s.casefold() for s in q]
    Q=set(qw)-e.STOP
    ent=span(q)
    qp=bigrams(qw)
    qt=vec[1:n+1]@vec[0]
    qb=vec[n+1:]@vec[0]
    sim=vec[1:]@vec[1:].T
    title=[token(t) for t,b in item.docs]
    body=[token(b) for t,b in item.docs]
    T=[{s.casefold() for s in t}-e.STOP for t in title]
    seq=[[s.casefold() for s in b] for b in body]
    B=[set(s)-e.STOP for s in seq]
    names=[span(t+b) for t,b in zip(title,body)]
    phrases=[bigrams(s) for s in seq]
    D=[t|b for t,b in zip(T,B)]
    df=Counter(w for doc in D for w in doc)
    weights={w:math.log((n+1)/(1+k))+.25 for w,k in df.items()}
    def mass(s):
        return math.fsum(weights.get(w,0.) for w in s)
    qm=max(.01,mass(Q))
    nodes=[]
    for i,(t,b,s) in enumerate(zip(T,B,seq)):
        hit=Q&D[i]
        tf=Counter(s)
        matched=[j for j,w in enumerate(s) if w in Q]
        nodes.append([len(q),len(Q),len(ent),len(title[i]),len(s),len(b),len(names[i]),
                      len(t&Q),len(b&Q),len(hit),len(t&ent),len(names[i]&ent),len(names[i]&Q),
                      mass(hit)/qm,mass(t&Q)/qm,mass(b&Q)/qm,mass(hit)/math.sqrt(max(.01,mass(D[i]))*qm),
                      max((weights[w] for w in hit),default=0.),sum(df[w]==1 for w in hit),
                      len(hit)/max(1,len(Q)),len(t&Q)/max(1,len(t)),int(bool(t) and t<=Q),
                      len(phrases[i]&qp),len(bigrams([w.casefold() for w in title[i]])&qp),
                      len(set(s[:18])&Q),len(matched),1/(1+min(matched,default=999)),
                      sum(weights[w]*tf[w]/(tf[w]+.4+.012*len(s)) for w in b&Q),
                      qt[i],qb[i],sim[i,i+n]])
    x=np.asarray(nodes,dtype='f')
    rel=x[:,[7,8,9,10,11,13,14,15,16,22,27,28,29]]
    x=np.column_stack([x,(rel-rel.mean(0))/np.maximum(.01,rel.std(0)),rel-rel.max(0)])
    res=[b-Q for b in B]
    topics=[t-Q for t in T]
    no_q=[h-qp for h in phrases]
    caps=[v-Q for v in names]
    focus=[set(s[:18])-Q-e.STOP for s in seq]
    residual=[v-Q for v in D]
    pairs=[]
    for i in range(n):
        for j in range(n):
            shared=residual[i]&residual[j]
            link=res[i]&topics[j]
            joint=Q&D[i]&D[j]
            pairs.append([sim[n+i,n+j],sim[n+i,j],sim[i,n+j],sim[i,j],
                          len(link),len(link)/max(1,len(topics[j])),int(bool(topics[j]) and topics[j]<=res[i]),
                          len(link&caps[i]),mass(link),len(focus[j]&res[i]),len(focus[i]&topics[j]),
                          len(res[i]&res[j]),len(shared),mass(shared),len(caps[i]&caps[j]),len(caps[i]&residual[j]),
                          len(no_q[i]&no_q[j]),max((weights[w] for w in shared),default=0),
                          sum(df[w]==2 for w in shared),len(topics[i]&topics[j]),int(T[i]==T[j]),
                          len(joint),mass(joint)/qm,mass(Q&(D[j]-D[i]))/qm,mass(Q&(D[i]|D[j]))/qm])
    a=np.array(pairs,dtype='f').reshape(n,n,-1)
    reverse=a.swapaxes(0,1)[:,:,[4,5,6,7,8,9,10,15,23]]
    a=np.concatenate((a,reverse),axis=2)
    a[np.arange(n),np.arange(n)]=0
    return x,a


def make(source,training,cache,out):
    ix,v=enc.load(source,training,cache)
    uids=[]
    size=19938 if training else 2417
    for i,(uid,item) in enumerate(enc.items(source,training)):
        x,a=graph(item,v[[ix[s] for s in enc.texts(item)]])
        n=len(x)
        if i==0:
            nodes=np.zeros((size,20,x.shape[-1]),'f')
            edges=np.zeros((size,20,20,a.shape[-1]),'f')
            counts=np.empty(size,np.int64)
        nodes[i,:n]=x
        edges[i,:n,:n]=a
        counts[i]=n
        uids.append(uid)
        if i%4000==0:
            print('train' if training else 'dev',i,flush=True)
    d.require(len(set(uids))==len(uids)==size,'input IDs')
    tag='train' if training else 'dev'
    path=out/(tag+'.npz')
    with path.open('xb') as h:
        np.savez(h,nodes=nodes,edges=edges,counts=counts)
    meta=dict(sha=d.sha(path),uids=uids,source=d.sha(source),encoder=read(cache/(tag+'.json')),features=d.sha(__file__))
    e.save(out/(tag+'.json'),meta)
    print(tag,nodes.shape,edges.shape,meta['sha'],flush=True)


def load(folder,training):
    tag='train' if training else 'dev'
    path=folder/(tag+'.npz')
    info=read(folder/(tag+'.json'))
    d.require(info['sha']==d.sha(path) and info['source']==(d.SOURCES['mus'] if training else enc.DEV) and
              info['encoder']['model']==enc.MINILM and info['features']==d.sha(__file__),'feature provenance')
    with np.load(path,allow_pickle=False) as f:
        return info['uids'],tuple(f[k] for k in ('nodes','edges','counts'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('train','dev','cache','out'):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    args.out.mkdir(mode=0o700,exist_ok=False)
    make(args.train,True,args.cache,args.out)
    make(args.dev,False,args.cache,args.out)
