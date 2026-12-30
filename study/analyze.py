"""Regenerate all quantitative tables from anonymized, per-question scores."""
from collections import Counter
from pathlib import Path
import json,sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from panel import SEED,N_EVAL,N_READ,require,sha,digest
from experiment import MODES,MODELS,PLAN,READ


def contrast(x,y):
    d=np.asarray(x,dtype=float)-np.asarray(y,dtype=float)
    rng=np.random.default_rng(SEED)
    samples=rng.choice(d,size=(10000,len(d)),replace=True).mean(axis=1)
    return dict(delta=float(d.mean()),ci=np.quantile(samples,[.025,.975]).tolist(),
                wins=int(sum(d>1e-10)),losses=int(sum(d< -1e-10)),ties=int(sum(abs(d)<=1e-10)))


def evaluate(matrix,choices):
    columns={k:np.array([r[k] for r in matrix],float) for k in matrix[0]}
    x=np.stack([columns['p'+str(p)] for p in range(3)],axis=1)
    require(np.isfinite(x).all() and x.min()>=0 and x.max()<=1,'invalid metrics')
    for arm in choices[0]:
        columns[arm]=x[np.arange(len(matrix)),[r[arm] for r in choices]]
    columns['uniform']=x.mean(axis=1)
    columns['oracle']=x.max(axis=1)
    best=int(np.argmax(x.mean(axis=0)))
    value=dict(n=len(x),means={k:float(v.mean()) for k,v in columns.items()},
               sensitivity=int(sum(np.ptp(x,axis=1)>1e-10)),best_fixed=best,
               gap=float((columns['oracle']-x[:,best]).mean()),
               lost=float((columns['oracle']-columns['adaptive']).mean()),
               switches=sum(c['fixed']!=c['adaptive'] for c in choices),
               selected=dict(Counter(str(c['adaptive']) for c in choices)),
               deltas={k:contrast(columns['adaptive'],columns[k]) for k in columns if k!='adaptive'})
    return value,columns


def analyze(main,extra):
    require(main['settings']['plan']==extra['plan']==PLAN,'wrong plan')
    require(len(main['rows'])==len(extra['rows'])==2*N_EVAL,'missing questions')
    require(len({r['uid'] for r in main['rows']})==2*N_EVAL,'repeated question')
    for r,c in zip(main['rows'],extra['rows'],strict=True):
        require(r['uid']==c['uid'] and abs(r['modes']['sentence']['recall']['broadcast']-c['scores']['sub0123'])<1e-10,'misaligned controls')
    controls={r['uid']:r['scores'] for r in extra['rows']}
    out={};physical={};pooled={m:[] for m in MODELS}
    for name in ('hot','mus'):
        rows=[r for r in main['rows'] if r['dataset']==name]
        require([r['i'] for r in rows]==list(range(N_EVAL)),'row order')
        require(all(set(r['answers'])==(set(MODELS) if r['i']<N_READ else set()) for r in rows),'reader sampling')
        retr={};read={};scores={};choice={}
        for mode in MODES:
            arr=[r['modes'][mode] for r in rows]
            choice[mode]=[x['choices'] for x in arr]
            table=[dict(x['recall'],**(controls[r['uid']] if mode=='sentence' else {})) for x,r in zip(arr,rows)]
            stats,values=evaluate(table,choice[mode]);scores[mode]=values
            retr[mode]=dict(stats,changed_sets=sum(x['sets']>1 for x in arr),
                            bytes=float(np.mean([x['bytes'] for x in arr])),empty=sum(x['empty'] for x in arr),
                            complete={k:float((v==1).mean()) for k,v in values.items() if k!='uniform'})
        contrasts={m:contrast(scores['sentence']['uniform'],scores[m]['uniform']) for m in ('word','name')}
        for model in MODELS:
            obs=[r['answers'][model] for r in rows[:N_READ]]
            these=choice['sentence'][:N_READ]
            read[model]={}
            for field in ('f1','em'):
                info,values=evaluate([{k:v[field] for k,v in x.items()} for x in obs],these)
                read[model][field]=info
                if field=='f1':pooled[model].append(values)
            for record in obs:
                require(set(record)==set(READ),'missing configuration')
                for m in record.values():
                    tag=m['call']
                    require(physical.setdefault(tag,(model,m))==(model,m),'cache conflict')
            def record_cost(policy):
                a=[r['p'+str(ch[policy])] if policy in ch else r[policy] for r,ch in zip(obs,these)]
                return {k:sum(v[k] for v in a) for k in ('prompt','generated','invalid')}
            read[model]['logical']={k:record_cost(k) for k in ('adaptive','fixed','direct','broadcast')}
        out[name]=dict(retrieval=retr,reader=read,content=contrasts)
    require(sorted(physical)==list(range(len(physical))),'call count')
    out['physical']={}
    for model in MODELS:
        ms=[m for k,m in physical.values() if k==model]
        out['physical'][model]=dict(calls=len(ms),**{k:sum(m[k] for m in ms) for k in ('prompt','generated','invalid')})
    small,big=MODELS
    diff=lambda m,n:np.concatenate([d['adaptive']-d[n] for d in pooled[m]])
    out['interaction']=contrast(diff(big,'fixed'),diff(small,'fixed'))
    return out


def render(summary):
    def pp(value):return f'{100*value:.2f}'
    def row(label,values):return ' & '.join([label,*values])+r' \\'
    def ci(x):return '['+', '.join(pp(n) for n in x['ci'])+']'
    tables={k:[] for k in ('retrieval','switch','message','readers','cost','content','comparisons')}
    for mode,label in [('word','Word'),('name','Name'),('sentence','Sentence')]:
        for name,short in [('hot','H'),('mus','M')]:
            d=summary[name]['retrieval'][mode];m=d['means']
            tables['message'].append(row(short+' / '+label,[f"{d['bytes']:.0f}",str(d['empty']),str(d['changed_sets']),str(d['sensitivity']),pp(m['uniform']),pp(d['gap'])]))
            delta=d['deltas']['fixed']
            tables['switch'].append(row(short+' / '+label,[str(d['switches']),pp(m['fixed']),pp(m['adaptive']),pp(delta['delta']),ci(delta),f"{delta['wins']}/{delta['losses']}/{delta['ties']}"]))
    for k,label in [('bm25','BM25'),('direct','Direct'),('single','Single link'),('self','Self'),('broadcast','Broadcast'),('subset','Best subset (fit)'),('cycle','Directed cycle'),('greedy','Free sender'),('greedy_pair','Peak pairing'),('uniform','Uniform pairing'),('fixed','Fixed (fit)'),('shuffled','Shifted state'),('transfer','Other-corpus fit'),('adaptive','Adaptive')]:
        d=[summary[n]['retrieval']['sentence'] for n in ('hot','mus')]
        cells=[label]+[pp(v['means'][k]) for v in d]+[pp(v['complete'][k]) if k!='uniform' else '--' for v in d]
        if k=='adaptive':cells=[r'\textbf{'+c+'}' for c in cells]
        tables['retrieval'].append(row(cells[0],cells[1:]))
    for name,short in [('hot','H'),('mus','M')]:
        for k in ('word','name'):
            d=summary[name]['content'][k]
            tables['content'].append(row(short+' / '+k,[pp(d['delta']),ci(d),f"{d['wins']}/{d['losses']}/{d['ties']}"]))
        for model,size in zip(MODELS,['3B','9B']):
            d=summary[name]['reader'][model];f=d['f1'];m=f['means']
            tables['readers'].append(row(short+' / '+size,[pp(m[k]) for k in ('direct','self','broadcast','fixed','adaptive')]+[pp(f['gap']),pp(d['em']['means']['adaptive'])]))
            dx=f['deltas']['fixed']
            tables['comparisons'].append(row(short+' / '+size,[pp(dx['delta']),ci(dx),f"{dx['wins']}/{dx['losses']}/{dx['ties']}",str(f['sensitivity'])]))
            cost=lambda k:sum(d['logical'][k][a] for a in ('prompt','generated'))
            tables['cost'].append(row(short+' / '+size,[str(cost(k)) for k in ('direct','broadcast','fixed','adaptive')]))
    return {k:'\n'.join(v)+'\n' for k,v in tables.items()}


if __name__=='__main__':
    main,extra=[json.loads((HERE/n).read_bytes()) for n in ('results.json','controls.json')]
    for name,h in main['settings']['code'].items():require(sha(HERE/name)==h,'code drift')
    require(sha(HERE/'controls.py')==extra['code'],'control drift')
    summary=analyze(main,extra)
    if len(sys.argv)>1:
        d=Path(sys.argv[1]);d.mkdir(exist_ok=False)
        for name,body in render(summary).items():(d/(name+'.tex')).write_text(body)
        (d/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for k,v in render(summary).items():print(k,v)
    print(summary['physical'],summary['interaction'])
