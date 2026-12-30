"""Reconstruct paired score movements without new LLM calls. The semantic variant re-encodes the public texts."""
from pathlib import Path
import sys,json,time,argparse
from fractions import Fraction
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import experiment as e,receivers as m,validation as v,panel as d,reader9 as b
from panel import digest,sha,require


def movement(z,y):
    # Indices are in direct rank order. Exact arithmetic on the stored floats
    # avoids cancellation at equalities in the strict certificates.
    x=[Fraction(float(t)) for t in z];w=[Fraction(float(t)) for t in y]
    require(len(x)==len(w) and len(x)>2,'invalid ranks')
    order=sorted(range(len(x)),key=lambda j:-x[j]);inside=order[:2];outside=order[2:]
    move=[v-u for u,v in zip(x,w)];gap=x[order[1]]-x[order[2]]
    radius=2*max(map(abs,move));direction=max(move[j] for j in outside)-min(move[j] for j in inside)
    key=lambda j:(w[j],-j)
    low=min(inside,key=key);high=max(outside,key=key)
    stable=key(low)>key(high);actual=set(inside)==set(sorted(range(len(w)),key=key,reverse=True)[:2])
    require(stable==actual and direction<=radius and (gap<=direction or stable),'inconsistent ordering')
    return dict(gap=float(gap),radius=float(radius),direction=float(direction),old=gap>radius,
                tight=gap>direction,stable=stable,tie=w[low]==w[high],slack=float(w[low]-w[high]))


def study(paths,dev,sender,replication,model,fresh=False):
    start=time.monotonic();plan,items=d.allocate(paths);require(digest(plan)==e.PLAN,'plan')
    extra,_=v.dev_panel(paths,items,dev);queries={k:e.Search(it) for k,it in items.items()}
    # Keep exactly the original batch composition in the dense run.
    strings=set()
    for q in queries.values():
        strings.update(q.local)
        for row in m.strings(q):strings.update(row)
    vec,cost=m.encode(strings,model);data=[]
    expected={x['uid']:x for x in b.load(HERE/'receivers.json')['rows'] if x['phase']=='eval'}
    def record(q,k,mode,tag,choice,changed):
        a,f=choice['adaptive'],choice['fixed'];uid=digest(k)
        if a==f:
            require(not changed,'unswitched change');return
        rec,z=m.rank(q,m.get_edges(q,vec if mode=='dense' else None));r=movement(z[f],z[a])
        require(r['stable']==(rec['slates'][f'p{a}']==rec['slates'][f'p{f}'])== (not changed),'set drift')
        if mode!='llm':
            old=expected[uid][mode];require(r['old']==old['certificate'] and np.isclose(r['gap'],old['gap'],atol=1e-9),'margin drift')
        data.append(dict(uid=uid,mode=mode,panel=tag,**r))
    for name,keys in plan['eval'].items():
        for k in keys:
            for mode in ['lexical','dense']:
                x=expected[digest(k)][mode];record(queries[k],k,mode,name,x['choices'],x['changed'])
    orig=b.load(HERE/'sender_results.json');require(digest(orig)==v.PRIOR,'prior')
    if fresh:orig=v.s.collect(paths,sender,False)
    frozen_policy=b.load(HERE/'sender_results.json')['policy']['mus']
    for stage,folder,groups,pool in [('extension',sender,plan,items),('replication',replication,{'eval':{'dev':list(extra)}},extra)]:
        prior=b.load(HERE/(stage+'.json'));require(digest(prior)==b.BASE[int(stage=='replication')],'previous run')
        refs={x['uid']:x for x in prior['rows']};trace=[]
        for phase,byname in groups.items():
            for name,keys in byname.items():
                for k in keys:
                    q=e.Search(pool[k]);ss=[]
                    for role in range(4):
                        payload,opts=v.s.prompt(q,role);sig=digest([k,role,payload] if name!='dev' else [[k,role],payload])
                        z=b.load(folder/f'{len(trace):04}.json');require(z['sig']==sig,'wrong cached sender')
                        ss.append(v.decode(z['response'],opts)[0]);trace.append(digest(z))
                    if phase!='eval':continue
                    q.local=ss;rec=q.variants('sentence');fixedpolicy=orig['policy'][name] if name!='dev' else frozen_policy
                    c=dict(fixed=fixedpolicy['fixed'],adaptive=e.decide(rec['x'],fixedpolicy))
                    f,a=(f'p{c[x]}' for x in ('fixed','adaptive'));changed=rec['slates'][f]!=rec['slates'][a]
                    if not fresh:
                        prev=refs[digest(k)];require(c==prev['choices'] and changed==(prev['scores'][a]['call']!=prev['scores'][f]['call']),'LLM drift')
                    record(q,k,'llm',name,c,changed)
        if stage=='extension':require(digest(trace)==orig['raw'],'old sender cache')
        else:
            for num in range(len(trace),len(list(folder.glob('[0-9][0-9][0-9][0-9].json')))):
                trace.append(digest(b.load(folder/f'{num:04}.json')))
            e.seal(folder,'predictions',digest(trace),False)
            if not fresh:require(digest(trace)==prior['raw'],'dev cache')
    return dict(code=sha(__file__),plan=e.PLAN,fresh=fresh,rows=data,encoder=cost,wall=time.monotonic()-start)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('hot','mus','dev','sender','replication','model','output'):cli.add_argument(k,type=Path)
    cli.add_argument('--fresh',action='store_true');a=cli.parse_args()
    t=study(dict(hot=a.hot,mus=a.mus),a.dev,a.sender,a.replication,a.model,a.fresh);e.save(a.output,t)
    print(len(t['rows']),t['wall'],digest(t))
