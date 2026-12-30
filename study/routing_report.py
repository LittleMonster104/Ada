"""Regenerate the matched routing, reader, robustness and learning tables from numeric records."""
import argparse
from math import comb
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from matched_routing import ARMS,d,e,f,read
from routing_readers import ARMS as READERS
from chain_groups import intervals
from analyze import contrast

LABELS=dict(bge='BGE',prf='PRF',independent='Ind.',first='First',mean='Mean',single='Single',
            mix='Mix',pool='Pool',bridge=r'\textbf{Bridge}',oracle='Oracle')
ORDER=('hot','mus','rest','balanced','holdout')


def line(values):
    return ' & '.join(map(str,values))+r' \\'


def pct(v):
    return f'{v*100:.2f}'


def mark_best(value, best):
    text=pct(value)
    return r'\underline{'+text+'}' if value==best else text


def interval(ci):
    return '['+','.join(pct(v) for v in ci)+']'


def exact(w,l):
    n=w+l
    return min(1.,2*sum(comb(n,i) for i in range(min(w,l)+1))/2**n)


def oracle(row,gold):
    local,upper=map(np.asarray,(row['local'],row['upper']))
    d.require(np.all(upper>=local) and np.isfinite(upper).all() and np.isfinite(local).all(),'optional links')
    scores=local.copy()
    scores[gold]=upper[gold]
    return sorted(np.argsort(-scores,kind='stable')[:4].tolist())


def panels(earlier,fresh,answers):
    prior=read(HERE/'bridge_routes.json')
    groups=read(HERE/'chain_groups.json')
    trial=read(HERE/'depth_trial.json')
    d.require(d.digest(prior)==f.FROZEN==fresh['plan']['policy']==answers['plan']['source'],'policy mismatch')
    d.require(d.digest(groups)=='ce70d5b2154c9ed0f3358bb94d91ee2d49690dc00622d87703e34f914276115d','first steps')
    d.require(d.digest(trial)=='7d6c55fc27d79013fc332b6831a6e220a803f01cc1903991da57cf806003bce9','trial')
    locked=fresh['predictions']
    d.require(d.digest(fresh['plan'])==locked['plan'] and fresh['plan']['controls']==earlier['controls']['hot'],'lock')
    d.require(fresh['plan']['order']==[r['uid'] for r in locked['rows']],'holdout order')
    ix=earlier['rows'] | {r['uid']:r for r in locked['rows']}
    gold=earlier['gold'] | fresh['gold']
    ids={n:[r['uid'] for r in prior['rows'] if r['dataset']==n] for n in d.SOURCES}
    roots={v['uid']:v['root_group'] for v in groups}
    main=set(ids['mus'])
    ids.update(rest=[k for k in roots if k not in main], balanced=trial['plan']['order'],holdout=fresh['plan']['order'])
    d.require([len(ids[n]) for n in ORDER]==[256,256,2161,300,650] and len(ix)==len(gold)==3623,'counts')
    d.require(set(ix)==set(gold)==set().union(*ids.values()),'id mismatch')
    cluster=dict(answers['plan']['groups'])
    cluster['rest']=[roots[k] for k in ids['rest']]
    cluster['balanced']=[trial['plan']['strata'][k][1][0] for k in ids['balanced']]
    cluster['holdout']=list(range(len(ids['holdout'])))
    return {name:([ix[k] for k in keys],[gold[k] for k in keys],np.unique(cluster[name],return_inverse=True)[1]) for name,keys in ids.items()}


def retrieval(rows,targets,groups):
    arms=(*ARMS,'oracle')
    recalls=[]
    for row,gold in zip(rows,targets,strict=True):
        slates=row['slates'] | {'oracle':oracle(row,gold)}
        recalls.append([len(set(gold).intersection(slates[a]))/len(gold) for a in arms])
    recall=np.asarray(recalls)
    coverage=(recall==1.).astype(float)
    delta=coverage[:,[-2]]-coverage
    ci=intervals(delta,groups)
    result=dict(n=len(rows),clusters=ci['n'],largest=ci['largest'])
    for j,a in enumerate(arms):
        w,l=int(sum(delta[:,j]>0)),int(sum(delta[:,j]<0))
        result[a]=dict(c=float(coverage[:,j].mean()),r=float(recall[:,j].mean()),delta=float(delta[:,j].mean()),
                       wins=w,losses=l,p=exact(w,l),ci=ci['ci'][j])
    return result


def reader_stats(records):
    old=read(HERE/'bridge_routes.json')
    data={}
    for n in d.SOURCES:
        rows=[r for r in records['rows'] if r['dataset']==n]
        d.require([r['uid'] for r in rows]==[r['uid'] for r in old['rows'] if r['dataset']==n],'reader order')
        groups=records['plan']['groups'][n]
        def matrix(arm,metric):
            return np.array([[r['scores'][arm][m][metric] for m in e.MODELS] for r in rows],float)
        result=data[n]={}
        base=matrix('bridge','f1')
        for a in READERS:
            score=matrix(a,'f1')
            diff=base-score
            valid=~(matrix(a,'invalid')+matrix('bridge','invalid')).any(1)
            stats=contrast(base.mean(1),score.mean(1))
            result[a]=dict(em=float(matrix(a,'em').mean()),f1=float(score.mean()),invalid=matrix(a,'invalid').sum(0).astype(int).tolist(),
                           reader_mean=score.mean(0).tolist(),reader_delta=diff.mean(0).tolist(),diff=stats,
                           cluster=intervals(diff.mean(1)[:,None],groups)['ci'][0],valid_n=int(valid.sum()),valid_delta=float(diff[valid].mean()),
                           changed=sum(r['slates'][a]!=r['slates']['bridge'] for r in rows))
    return data


def curve_table(archive):
    lines=[]
    for n,title in [('hot','HotpotQA'),('mus','MuSiQue')]:
        if lines:
            lines.append(r'\midrule')
        values=np.array(archive[n]['payoffs'])
        for j,fit in enumerate(archive[n]['fits']):
            fixed=values[:,fit['fixed']]
            two,six,quad=(values[np.arange(len(values)),fit[name]] for name in ('peaks','all','quadratic'))
            change=contrast(six,fixed)
            lines.append(line([title if j==0 else '',f"{fit['size']:,}",f"{fit['informative']:,}",
                               *[pct(x.mean()) for x in (fixed,two,six,quad,values.max(1))],
                               '$'+pct(change['delta'])+r'\;'+interval(change['ci'])+'$']))
    return '\n'.join(lines)+'\n'


def tables(stats,answers,curves):
    routes=[]
    best={k:max(stats[k][a]['c'] for a in ARMS) for k in ORDER}
    for a in (*ARMS,'oracle'):
        if a in ('mean','oracle'):
            routes.append(r'\midrule')
        cells=[pct(stats[k][a]['c']) if a=='oracle' else mark_best(stats[k][a]['c'],best[k]) for k in ORDER]
        routes.append(line([LABELS[a],*cells]))
    grouped=[]
    for a in ('bge','independent','first','mean','single','mix','pool'):
        cells=[LABELS[a]]
        for n in ('hot','mus','holdout'):
            row=stats[n][a]
            cells.append('$'+pct(row['delta'])+r'\;'+interval(row['ci'])+'$')
        grouped.append(line(cells))
    expanded=[]
    valid=[]
    for n,title in [('hot','H'),('mus','M')]:
        if expanded:
            expanded.append(r'\midrule')
            valid.append(r'\midrule')
        metrics=('em','f1')
        best={m:max(answers[n][a][m] for a in READERS) for m in metrics}
        for a in ('first','mean','single','bridge'):
            row=answers[n][a]
            label=title if a=='first' else ''
            expanded.append(line([label,LABELS[a],*[mark_best(row[m],best[m]) for m in metrics],512-sum(row['invalid'])]))
            if a!='bridge':
                valid.append(line([label,LABELS[a],row['changed'],*map(pct,row['reader_delta']),
                                   '$'+pct(row['diff']['delta'])+r'\;'+interval(row['diff']['ci'])+'$',
                                   '$'+interval(row['cluster'])+'$',pct(row['valid_delta'])+f" ({row['valid_n']})"]))
    result={k:'\n'.join(v)+'\n' for k,v in dict(routing=routes,expanded=expanded,validexpanded=valid,grouped=grouped).items()}
    result['curve']=curve_table(curves)
    return result


def report():
    earlier,holdout,answers,curves=[read(HERE/('routing_'+n+'.json')) for n in ('comparisons','holdout','answers','curve')]
    d.require(d.digest(earlier)=='bf255123c28053586f2aa94fc2b517135a045c47a941a9c5fe50e645543e4f60','old panels')
    d.require(d.digest(curves)=='3c892fb0dab2c7878e07485bea7404ac924dfe665caaf213105ab2570501f799','learning curves')
    d.require(d.digest(holdout)=='49792c5c3e37e473e91bbdf06fac85de2c0a89e55c65fe290d77bc37563d3260','holdout')
    d.require(d.digest(answers)=='134aaa7d7496d872da5bdc0c15dcdcdf0e50ac7c3db8afd4ccc2020b793535ae','reader outcomes')
    stats={k:retrieval(*group) for k,group in panels(earlier,holdout,answers).items()}
    readers=reader_stats(answers)
    return tables(stats,readers,curves),dict(coverage=stats,answers=readers)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--summary',type=Path)
    args=cli.parse_args()
    generated,summary=report()
    args.out.mkdir(exist_ok=True)
    for name,text in generated.items():
        with (args.out/(name+'.tex')).open('x') as h:
            h.write(text)
    if args.summary:
        e.save(args.summary,summary)
