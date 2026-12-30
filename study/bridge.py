"""Fit optional star-shaped evidence coalitions; freeze before dev scoring."""
import argparse
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import hybrid as h
import flexible as flex
import bridge_messages as bm
from bridge_panel import allocate, BGE, d, e, read

ARMS=('dense','unrestricted','hybrid_h','flex','bge','independent','first','broadcast','support','bridge')
ENDPOINT='Support recall@4 on 256 questions per corpus and mean reader F1 on the first 64; compare Bridge with BGE, unrestricted, and independent within question.'


def logistic(x,y,penalty):
    center=x.mean(0)
    scale=np.maximum(x.std(0),.05)
    a=np.column_stack([np.ones(len(x)),np.clip((x-center)/scale,-4,4)])
    reg=np.diag([0]+[penalty]*x.shape[1])
    w=np.zeros(a.shape[1])
    for _ in range(25):
        p=1/(1+np.exp(-np.clip(a@w,-40,40)))
        step=np.linalg.solve((a.T*(p*(1-p)))@a+reg, a.T@(p-y)+reg@w)
        w-=step
        if np.linalg.norm(step)<1e-8:
            break
    return lambda z: np.clip((z-center)/scale,-4,4)@w[1:]+w[0]


def features(row,logits,values):
    ix=row['weighted'][0]
    scores=np.array(logits)
    rank=np.argsort(-scores,kind='stable')
    ranks=np.argsort(rank)
    qmass=max(ix.mass(ix.q),1e-8)
    coverage=np.array([ix.mass(x&ix.q)/qmass for x in ix.docs])
    x=np.column_stack([row['x'][:,:5],row['x'][:,7],row['x'][:,11],scores,h.standard(scores),
                       1/(ranks+1),scores-scores.max(),coverage,coverage*h.standard(scores)])
    edges=[]
    indexes=bm.links(ix,logits)
    cond={pair:value for pair,value in zip(indexes,values,strict=True)}
    best={i:max(v for (a,b),v in cond.items() if a==i) for i in rank[:2]}
    for i,j in indexes:
        u,v=ix.docs[i],ix.docs[j]
        ti,tj=ix.titles[i]-ix.q,ix.titles[j]-ix.q
        union=ix.mass(ix.q&(u|v))/qmass
        shared=(u&v)-ix.q
        reverse=ix.sim(ti,ix.bodies[j]-ix.q)
        forward=ix.sim(tj,ix.bodies[i]-ix.q)
        c=cond[i,j]
        edges.append([*x[j],scores[i],coverage[i],float(ranks[i]==0),union,union-coverage[i],
                      union-coverage[j],forward,reverse,ix.sim(u-ix.q,v-ix.q),
                      float(bool(tj) and tj<=u),float(bool(ti) and ti<=v),
                      max((ix.weight[w] for w in shared),default=0),float(ix.titles[i]==ix.titles[j]),
                      c,c-scores[j],c-best[i],float(c==best[i]),c*union,forward*coverage[i],reverse*coverage[i]])
    return x,np.asarray(edges),indexes


def train(keys,records,gold,penalty):
    nodes,edges,y,z=[],[],[],[]
    for k in keys:
        x,a,pairs=records[k]
        labels=gold[k].support
        nodes.append(x)
        edges.append(a)
        y.extend(j in labels for j in range(len(x)))
        z.extend(i in labels and j in labels for i,j in pairs)
    return logistic(np.vstack(nodes),np.array(y,float),penalty),logistic(np.vstack(edges),np.array(z,float),penalty)


def reader_model(keys,records,archive):
    X,Y=[],[]
    for k in keys:
        x=records[k][0]
        frozen,results=archive[d.digest(k)]
        outcomes={tuple(s):np.mean([results['scores'][arm][m]['f1'] for m in e.MODELS])
                  for arm,s in frozen['slates'].items()}
        a=np.stack([x[list(s)].sum(0) for s in outcomes])
        y=np.array(list(outcomes.values()))
        X.append((a-a.mean(0))/np.sqrt(len(a)))
        Y.append((y-y.mean())/np.sqrt(len(a)))
    X,Y=np.vstack(X),np.concatenate(Y)
    scale=np.maximum(np.sqrt(np.sum(X*X,axis=0)/len(keys)),.05)
    X/=scale
    return np.linalg.solve(X.T@X+32*np.eye(X.shape[1]),X.T@Y)/scale


def channels(record,model,beta):
    x,a,pairs=record
    local,link=model
    direct=local(x)
    root=list(dict.fromkeys(i for i,j in pairs))
    alternatives=np.full((2,len(x)),-np.inf)
    for (i,j),v in zip(pairs,link(a),strict=True):
        alternatives[root.index(i),j]=v
    return direct,alternatives,x@beta,root


def choose(scores,offset,weight,mode='bridge'):
    direct,alternatives,reader,root=scores
    edge=alternatives+offset
    idx=np.argmax(edge,axis=0)
    best=edge.max(0)
    if mode=='first':
        best=edge[0]
    elif mode=='broadcast':
        mask=np.isfinite(edge)
        best=np.where(mask,edge,0).sum(0)/np.maximum(mask.sum(0),1)
        best[~mask.any(0)]=-np.inf
    gain=best-direct
    value=direct+np.maximum(0,gain)+weight*reader
    slate=h.top(value)
    routes=[(root[idx[j]],j) for j in slate if gain[j]>0]
    return slate,routes


def tune(plan,n,records,gold,beta):
    best=None
    trials=[]
    keys=plan['tune'][n]
    prior=read(HERE/'route_results.json')
    known={r['uid']:r['scores'] for r in prior['rows'] if r['dataset']==n and r['i']<d.N_READ}
    slates=[]
    for k in keys[:d.N_READ]:
        scores=known[d.digest(k)]
        unique={tuple(v['paragraphs']):np.mean([v[m]['f1'] for m in e.MODELS]) for v in scores.values()}
        slates.append((np.array(list(unique)),np.array(list(unique.values()))))
    for penalty in (10,50,200):
        model=train(plan['fit'][n],records,gold,penalty)
        pred=[channels(records[k],model,beta) for k in keys]
        for offset,weight in product((0.,1.,2.,3.),(0.,2.,5.)):
            outputs=[choose(scores,offset,weight)[0] for scores in pred]
            recall=[e.hit(s,gold[k]) for k,s in zip(keys,outputs)]
            proxy=[]
            for (direct,alts,reader,_),(sets,f1) in zip(pred,slates):
                values=np.maximum(direct,alts.max(0)+offset)+weight*reader
                proxy.append(f1[values[sets].sum(1).argmax()])
            avg=float(np.mean(recall))
            utility=float(np.mean(proxy))
            score=(avg+.25*utility,avg,recall.count(1.),-weight,-offset)
            trials.append([penalty,offset,weight,avg,recall.count(1.),utility])
            if best is None or score>best[0]:
                best=score,model,offset,weight,penalty
    _,model,offset,weight,penalty=best
    return model,dict(offset=offset,weight=weight,penalty=penalty,trials=trials,reader_beta=beta.tolist())


def freeze(args):
    paths=dict(hot=args.hot,mus=args.mus)
    plan,items,overlap=allocate(paths,args.hd,args.md)
    d.require(d.digest(plan)==bm.PLAN,'plan drift')
    gold=d.references(paths,{n:plan['fit'][n]+plan['tune'][n] for n in d.SOURCES})
    dense=read(HERE/'hybrid_dense.json')['scores'] | read(HERE/'dense_scores.json')['scores']
    test=read(args.scores/'dense.json')
    d.require(test['plan']==bm.PLAN and test['overlap']==overlap,'dense plan drift')
    dense.update(test['scores'])
    bge,links={},{}
    for stage in ('train','eval'):
        raw=read(args.scores/(stage+'.json'))
        conditional=read(args.messages/(stage+'.json'))
        d.require(raw['plan']==conditional['plan']==bm.PLAN and conditional['source']==d.digest(raw) and raw['bge']==BGE,'score drift')
        bge.update(raw['scores'])
        links.update(conditional['scores'])
    hist=read(HERE/'hybrid_routes.json')
    outcomes=read(HERE/'hybrid_results.json')
    d.require(d.digest(hist)==outcomes['frozen'],'calibration drift')
    archive={r['uid']:(r,s) for r,s in zip(hist['rows'],outcomes['rows'],strict=True) if r['i']<d.N_READ and r['uid']==s['uid']}
    rows=[]
    params={}
    for n in d.SOURCES:
        keys=[k for group in plan.values() for k in group[n]]
        data={k:h.features(items[k],dense[d.digest(k)]) for k in keys}
        records={k:features(data[k],bge[d.digest(k)],links[d.digest(k)]) for k in keys}
        fit=plan['fit'][n]
        base=h.support_model([data[k] for k in fit],[gold[k] for k in fit])
        linear=e.fit({k:h.linear_record(data[k]) for k in fit},gold)
        lexical=e.fit({k:e.Search(items[k]).variants('sentence') for k in fit},gold)
        beta=reader_model(plan['calibration'][n],records,archive)
        model,config=tune(plan,n,records,gold,beta)
        penalty,shift,_,*_=max((t for t in config['trials'] if t[2]==0),key=lambda t:(t[3],t[4],-t[1]))
        recall_model=train(fit,records,gold,penalty)
        config['recall_only']=[penalty,shift]
        params[n]=config
        print(n,{k:v for k,v in config.items() if k not in ('trials','reader_beta')},flush=True)
        for i,k in enumerate(plan['eval'][n]):
            uid=d.digest(k)
            row=data[k]
            paired=h.graph.retrieve(row['weighted'],h.PAIR_LINKS)
            utility=base(row['x'])
            pick=max(range(3),key=lambda a:(sum(utility[paired[a]]),a==linear['fixed'],-a))
            rec=e.Search(items[k]).variants('sentence')
            legacy=rec['slates']['p'+str(e.decide(rec['x'],lexical))]
            old=flex_candidates(row,utility,legacy,paired,n)
            pred=channels(records[k],model,beta)
            offset,weight=config['offset'],config['weight']
            selected,routes=choose(pred,offset,weight)
            slates=dict(dense=row['dense'],unrestricted=h.top(utility),hybrid_h=paired[pick],flex=old,
                        bge=h.top(bge[uid]),independent=h.top(pred[0]+weight*pred[2]),
                        first=choose(pred,offset,weight,'first')[0],broadcast=choose(pred,offset,weight,'broadcast')[0],
                        support=choose(channels(records[k],recall_model,beta),shift,0.)[0],bridge=selected)
            d.require(tuple(slates)==ARMS and all(len(s)==4 and s==sorted(set(s)) for s in slates.values()),'budget')
            rows.append(dict(uid=uid,dataset=n,i=i,slates=slates,routes=routes,roots=pred[3],
                             calls=len(links[uid]),candidates=len(items[k].docs),overlap=overlap[uid]))
    return dict(plan=bm.PLAN,endpoint=ENDPOINT,params=params,rows=rows)


def flex_candidates(row,u,legacy,paired,n):
    from itertools import combinations
    top=np.argsort(-u,kind='stable')[:6].tolist()
    pool=[h.top(u),row['hybrid'],row['dense'],row['bm25'],legacy,*paired]
    for slate in paired:
        pair=sorted(set(slate)-set(row['weighted'][0].first))
        pool.extend(sorted(pair+list(two)) for two in combinations([j for j in top if j not in pair],2))
    return flex.select(row,u,np.asarray(FLEX[n]),pool)


FLEX=read(HERE/'flex_routes.json')['params']

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('hot','mus','hd','md','scores','messages','output'):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    result=freeze(a)
    e.save(a.output,result)
    print(d.digest(result))
