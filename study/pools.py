"""Exploratory controlled enlargement of lexical roles. No model calls."""
from pathlib import Path
import sys,json,time
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import experiment as e,panel as d
from panel import require,digest,sha
SIZES=(4,6,8,10)


def matchings(n):
    require(n in SIZES,'pool size')
    partner=[None]*n
    def visit(left):
        if not left:
            yield tuple(partner);return
        r=left[0]
        for j,s in enumerate(left[1:],1):
            partner[r]=s;partner[s]=r
            yield from visit(left[1:j]+left[j+1:])
    return list(visit(tuple(range(n))))


def restricted(n):
    pairs=matchings(n)
    return [pairs.index(p+tuple(j^1 for j in range(4,n))) for p in e.PAIRS]


def role_edges(q):
    bodies=[e.sentences(b) for t,b in q.item.docs]
    messages=list(q.local)+[q.item.docs[j][0] for j in q.first]
    titles=frozenset().union(*(q.titles[j] for j in q.rest))
    messages.extend(max(bodies[j],key=lambda s:q.mass((e.words(s)-q.q)&titles)) for j in q.first)
    messages.extend(bodies[j][-1] for j in q.first)
    fields=list(q.fields)+[
        [t|e.words(ss[i]) for t,ss in zip(q.titles,bodies)] for i in (0,-1)]
    fields.extend([[e.words(' '.join(e.phrases(doc[i]))) for doc in q.item.docs] for i in (0,1)])
    fields.extend([[e.words(' '.join(ss[sl])) for ss in bodies] for sl in (slice(1,None),slice(None,-1))])
    terms=[e.words(s) for s in messages];denom=max(q.mass(q.q),1e-12)
    coverage=np.array([[q.mass((q.q-t)&s)/denom for s in terms] for t in terms])
    edge=np.array([[[q.sim(s-q.q,f[j]) for j in q.rest] for s in terms] for f in fields])
    return edge,coverage


def enumerate_actions(q,edges,pairs):
    edge,coverage=edges;idx=np.arange(pairs.shape[1]);h=edge[idx,pairs]
    avg=h.mean(1);z=avg+np.array([q.direct[j] for j in q.rest]);pos=np.argsort(-z,axis=1,kind='stable')[:,:2]
    slates=np.sort(np.column_stack((np.tile(q.first,(len(pairs),1)),np.asarray(q.rest)[pos])),axis=1)
    strength=h.max(2);peaks=np.where(strength>0,h.argmax(2),-1)
    seen=np.sort(peaks,axis=1);distinct=(np.diff(seen,axis=1,prepend=-1)>0).sum(1)
    feat=np.column_stack([strength.mean(1),strength.max(1),distinct/len(idx),coverage[idx,pairs].mean(1),
                          (strength>0).mean(1),avg.max(1)])
    return feat,slates


def learn(x,y,z):
    # y is recall in units of 1/12; choose the fixed action using exact totals.
    fixed=int(y.sum(0).argmax());u=y/12.;u=u-u.mean(1,keepdims=True);x=x-x.mean(1,keepdims=True)
    mx=x.mean(0);my=u.mean(0);X=(x-mx).reshape(-1,6);Y=(u-my).ravel()
    w=np.linalg.solve(X.T@X+np.eye(6),X.T@Y);b=my-mx@w
    scores=z@w+b;choices=scores.argmax(1);choices[scores[:,fixed]==scores.max(1)]=fixed
    return dict(w=w.tolist(),b=b.tolist(),fixed=fixed,adaptive=choices.tolist())


def run(paths):
    start=time.monotonic();plan,views=d.allocate(paths);require(digest(plan)==e.PLAN,'plan')
    baseline=json.loads((HERE/'results.json').read_bytes());ref={r['uid']:r['modes']['sentence'] for r in baseline['rows']}
    qs={k:e.Search(item) for k,item in views.items()};edges={k:role_edges(q) for k,q in qs.items()}
    train=d.references(paths,plan['fit']);out={};pending={}
    def targets(ks,records,gold):
        require(all(len(gold[k].support) in (2,3,4) for k in ks),'unexpected support count')
        return np.array([np.isin(records[k][1],list(gold[k].support)).sum(1)*(12//len(gold[k].support)) for k in ks])
    for n in SIZES:
        pairs=np.array(matchings(n));ids=restricted(n);out[n]={};records={}
        for k,q in qs.items():
            feat,slates=records[k]=enumerate_actions(q,edges[k],pairs)
            if n==4:
                base=q.variants('sentence');require(slates.tolist()==[base['slates'][f'p{i}'] for i in range(3)] and np.allclose(feat,base['x'],atol=1e-14,rtol=0),'base mismatch')
        for name,ks in plan['fit'].items():
            ev=plan['eval'][name];y=targets(ks,records,train)
            x,z=(np.stack([records[k][0] for k in group]) for group in (ks,ev))
            item=out[n][name]=dict(full=learn(x,y,z),locked=learn(x[:,ids],y[:,ids],z[:,ids]),fit=y.tolist(),
                                    ids=list(map(digest,ev)),features=digest([x.tolist(),z.tolist()]))
            if n==4:
                pol=item['full'];require(all((pol['fixed'],a)==tuple(ref[digest(k)]['choices'][t] for t in ('fixed','adaptive')) for k,a in zip(ev,pol['adaptive'])),'policy mismatch')
            pending[n,name]={k:records[k] for k in ev}
    seal=digest({str(n):x for n,x in out.items()});gold=d.references(paths,plan['eval'])
    for (n,name),rec in pending.items():
        ks=plan['eval'][name];y=targets(ks,rec,gold);out[n][name]['eval']=y.tolist()
        if n==4:require(all(row[j]/12==ref[digest(k)]['recall'][f'p{j}'] for row,k in zip(y,ks) for j in range(3)),'recall mismatch')
    return dict(code=sha(__file__),plan=sha(HERE/'pool_plan.md'),selection=seal,results={str(n):x for n,x in out.items()},wall=time.monotonic()-start)

if __name__=='__main__':
    report=run(dict(hot=sys.argv[1],mus=sys.argv[2]));e.save(Path(sys.argv[3]),report);print(report['selection'],report['wall'])
