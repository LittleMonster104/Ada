"""Nested lexical pairing fits on training data, with the original 128 questions fixed."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import panel as d
import experiment as e
from compare_routes import read

SIZES=(96,384,1536,4096)
MODES=('peaks','all','quadratic')


def features(x,mode):
    if mode=='peaks':
        return x[:,:,:2]
    if mode=='quadratic':
        i,j=np.triu_indices(6)
        return np.concatenate((x,x[:,:,i]*x[:,:,j]),axis=2)
    return x


def classify(X,Y,test):
    x=X-X.mean(axis=1,keepdims=True)
    y=Y-Y.mean(axis=1,keepdims=True)
    mx,my=x.mean(axis=0),y.mean(axis=0)
    design=(x-mx).reshape(-1,x.shape[-1])
    w=np.linalg.solve(design.T@design+np.eye(x.shape[-1]),design.T@(y-my).ravel())
    score=test@w+(my-mx@w)
    fixed=int(my.argmax())
    choice=score.argmax(1)
    choice[score[:,fixed]==score.max(1)]=fixed
    return fixed,choice.tolist()


def corpus(paths,plan,name):
    pool={name+':'+uid:row for uid,row in d.rows(name,paths[name])}
    test=plan['eval'][name]
    first=plan['fit'][name]
    excluded=set((HERE/'exclude.txt').read_text().splitlines())
    for k in test:
        item,roots=pool[k]
        excluded.add(d.digest(['q',d.norm(item.question)]))
        excluded.update(d.digest(['b',d.norm(body)]) for _,body in item.docs)
        excluded.update(d.digest(['id',i]) for i in roots)
    seen={d.norm(pool[k][0].question) for k in first}
    train=list(first)
    for k in sorted(pool,key=lambda k:d.digest(['pair-curve-1',k])):
        x,roots=pool[k]
        if d.norm(x.question) in seen or not d.eligible(x,name=='hot'):
            continue
        if d.digest(['q',d.norm(x.question)]) in excluded or any(d.digest(['id',i]) in excluded for i in roots):
            continue
        if any(d.digest(['b',d.norm(body)]) in excluded for _,body in x.docs):
            continue
        train.append(k)
        seen.add(d.norm(x.question))
        if len(train)==SIZES[-1]:
            break
    d.require(len(train)==SIZES[-1] and not set(train).intersection(test),'training pool')
    labels=d.references(paths,{name:train})
    def make(k):
        return e.Search(pool[k][0]).variants('sentence')
    def recalls(rec,g):
        return [e.hit(rec['slates']['p'+str(j)],g) for j in range(3)]
    train_data=[make(k) for k in train]
    evaluation=[make(k) for k in test]
    x=np.array([r['x'] for r in train_data])
    y=np.array([recalls(r,labels[k]) for k,r in zip(train,train_data,strict=True)])
    z=np.array([r['x'] for r in evaluation])
    fits=[]
    for size in SIZES:
        row=dict(size=size,informative=int(sum(np.ptp(y[:size],axis=1)>0)),fit=d.digest(train[:size]))
        for mode in MODES:
            fixed,chosen=classify(features(x[:size],mode),y[:size],features(z,mode))
            row[mode]=chosen
        row['fixed']=fixed
        fits.append(row)
    base=read(HERE/'results.json')['policies'][name]['sentence']
    d.require(fits[0]['all']==[e.decide(r['x'],base) for r in evaluation] and fits[0]['fixed']==base['fixed'],'96-fit mismatch')
    gold=d.references(paths,{name:test})
    return dict(fits=fits,uid=[d.digest(k) for k in test],payoffs=[recalls(r,gold[k]) for k,r in zip(test,evaluation,strict=True)])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('hot','mus','output'):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    paths=dict(hot=args.hot,mus=args.mus)
    plan,_=d.allocate(paths)
    d.require(d.digest(plan)==e.PLAN,'original study')
    out={}
    for n in d.SOURCES:
        out[n]=corpus(paths,plan,n)
        print(n,d.digest(out[n]),flush=True)
    e.save(args.output,out)
    print('curves',d.digest(out))
