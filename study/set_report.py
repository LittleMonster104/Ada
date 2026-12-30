"""Regenerate the Set comparison, controlled contrasts and stability checks offline."""
import argparse
from itertools import product
from math import comb
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import set_eval as se
from set_eval import ARMS,d,e,read
from chain_report import pair,files,contrast
from chain_hot_report import difference
from chain_groups import intervals

DIGESTS={'plan':se.PLAN,'routes':se.ROUTES,'support':'a52235cb31670b99cbebb02d5259f656dd5aa3ea110818321b9afd8f97f83acc',
         'answers':'c4747fad303b84c9041366484f596e3c38ec5f9ff68ea565642e7aa79d512d5d',
         'changed':'26c04fd8822b72222a0271c9041346ff176f64bd15e466a6188148d261a343de',
         'margin':'d25d9a7c4a2751dd7e0145b805593e4a7eeb2f66f154a92ea2f0be5140e69f3d'}
NAMES={'chain':'Chain','size':'Count only','rank':'Rank only','joint':'Joint, old count',
       'neural':'Joint, own count','pure_rank':'Joint, new count','uniform':'Uniform graph',
       'no_pair':'No pair term','no_path':'Set w/o path','set':r'\textbf{Set}'}


def archive():
    data={tag:read(HERE/f'set_{tag}.json') for tag in DIGESTS}
    for tag,h in DIGESTS.items():
        d.require(d.digest(data[tag])==h,'set archive: '+tag)
    p=data['plan']
    for name,sha in p['sources'].items():
        d.require(d.sha(HERE/name)==sha,'source drift: '+name)
    grid=product((0.,.2,.4,.6),(0.,.2,.4,.6),(0.,.25,.5,1.))
    d.require([tuple(z['weights']) for z in p['trials']]==list(grid),'fusion grid')
    best=max(p['trials'],key=lambda z:(sum(z['metrics']),z['metrics'][0],-sum(z['weights'])))
    d.require(best==p['choice'] and best['metrics']==p['metrics']['set'],'selection error')
    for stage,meta,n in [('pilot',p['pilot'],18615),('full',data['routes']['fit'],19938)]:
        d.require(meta['stage']==stage and meta['n']==n and meta['split']==p['split'],'fit provenance')
        d.require(meta['source']==p['sources']['set_model.py'] and meta['epochs']==15 and
                  set(meta['models'])=={'20261226','20261227'},'model settings')
    return data


def check_grade(slates,row):
    size=row['size']
    scores=row['scores']
    d.require(set(scores)==set(ARMS) and size in (2,3,4),'outcome coverage')
    same={}
    for a,s in slates.items():
        em,f1=scores[a]
        hits=round(f1*(size+len(s))/2)
        d.require(0<=hits<=min(size,len(s)) and f1==2*hits/(size+len(s)),'passage F1')
        d.require(em==int(len(s)==hits==size),'passage EM')
        d.require(same.setdefault(tuple(s),scores[a])==scores[a],'inconsistent grade')


def stability(margin,slates):
    d.require(margin['source']==d.sha(HERE/'set_margin.py') and margin['frozen']==se.ROUTES,'margin provenance')
    totals=np.zeros((3,4),int)
    for (uid,s),r in zip(slates.items(),margin['rows'],strict=True):
        k=len(s['set'])
        gap=np.array(r['gap'])
        bound=np.array(r['bound'])+r['spread']
        d.require(uid==r['uid'] and len(gap)==len(bound)==k and min(gap)>=0 and r['spread']>=0,'margin record')
        single=min(gap)>max(bound)
        stratified=all(gap>bound)
        same=s['set']==s['uniform']
        d.require(single<=stratified<=same,'false certificate')
        totals[k-2]+=[1,same,single,stratified]
    return dict(by_size=totals.tolist(),total=totals.sum(0).tolist(),spread=max(x['spread'] for x in margin['rows']))


def retrieval(data,slates,old):
    outcomes=data['support']
    groups=read(HERE/'chain_groups.json')
    d.require(d.digest(groups)=='ce70d5b2154c9ed0f3358bb94d91ee2d49690dc00622d87703e34f914276115d','cluster archive')
    d.require(outcomes['frozen']==se.ROUTES,'scoring provenance')
    rows=outcomes['rows']
    for uid,row,base,group,aux in zip(slates,rows,old['support']['rows'],groups,old['comparisons']['rows'],strict=True):
        d.require(uid==row['uid']==base['uid']==group['uid']==aux['uid'],'outcome order')
        d.require(row['size']==base['size'] and row['scores']['chain']==base['scores']['chain'],'baseline scores')
        check_grade(slates[uid],row)
    sizes=np.array([r['size'] for r in rows])
    novel=np.array([not x['repeat'] for x in old['comparisons']['rows']])
    scores={a:np.array([r['scores'][a] for r in rows]) for a in ARMS}
    means={a:[x.mean(0).tolist() for x in (v,v[sizes==2],v[sizes==3],v[sizes==4],v[novel])] for a,v in scores.items()}
    stats=dict(means=means,counts={},correct={},changed_sets={},diffs={},
               candidates=sum(comb(r['n'],k) for r in data['routes']['rows'] for k in (2,3,4)))
    for a in ARMS:
        n=np.array([len(x[a]) for x in slates.values()])
        stats['counts'][a]=np.bincount(3*(sizes-2)+n-2,minlength=9).reshape(3,3).tolist()
        stats['correct'][a]=[int(scores[a][sizes==k,0].sum()) for k in (2,3,4)]
        stats['changed_sets'][a]=sum(x[a]!=x['set'] for x in slates.values())
    def compare(key,values):
        stats['diffs'][key]=[difference(v) for v in values.T]
    for a,b in [('size','chain'),('rank','chain'),('no_path','pure_rank'),*(('set',a) for a in ARMS if a!='set')]:
        compare(a+'-'+b,scores[a]-scores[b])
    delta=scores['set']-scores['chain']
    for k in (2,3,4):
        compare('size'+str(k),delta[sizes==k])
    compare('novel',delta[novel])
    stats['root']=intervals(delta,[g['root_group'] for g in groups])
    count=scores['size']-scores['chain']
    rank=scores['rank']-scores['chain']
    interaction=delta-count-rank
    compare('interaction',interaction)
    compare('count',count+interaction/2)
    compare('ranking',rank+interaction/2)
    return stats


def reader_stats(tag,trial,slates,old):
    inputs,policy,_=se.panel(slates,tag)
    d.require(trial['policy']==policy,'reader plan')
    if tag=='answers':
        previous=old['answers']
    else:
        previous=read(HERE/'chain_effect.json')
    prior={r['uid']:r['scores'] for r in previous['rows']}
    chain={r['uid']:r['paths'] for r in old['routes']['rows']}
    uniform={r['uid']:r['paths']['uniform'] for r in old['controls']['rows']}
    bridge={r['uid']:r['ranked']['bridge'][:r['k']] for r in read(HERE/'length_results.json')}
    calls={}
    values={a:[] for a in policy['readers']}
    for (uid,slates_i),r in zip(inputs.items(),trial['rows'],strict=True):
        d.require(r['uid']==uid and r['scores'].keys()==slates_i.keys(),'answer panel alignment')
        paths=dict(chain[uid],bridge=bridge[uid],uniform=uniform[uid])
        for a,slate in slates_i.items():
            row=r['scores'][a]
            d.require(row.keys()==e.MODELS.keys(),'reader coverage')
            values[a].append([[row[m][k] for k in ('em','f1','invalid')] for m in e.MODELS])
            matches=[b for b in prior.get(uid,{}) if sorted(paths[b])==slate]
            for m,z in row.items():
                d.require(z['em'] in (0,1) and 0<=z['f1']<=1 and (not z['invalid'] or z['em']==z['f1']==0),'answer grade')
                d.require(calls.setdefault((uid,m,tuple(slate)),z)==z,'shared reader response')
                d.require(z['reused']==bool(matches),'prior reuse')
                for b in matches:
                    d.require(all(z[k]==prior[uid][b][m][k] for k in ('em','f1','invalid','prompt','generated')),'prior response')
    d.require({z['call'] for z in calls.values()}==set(range(len(calls))),'call indices')
    stats=dict(calls={},means={},diffs={},n=len(inputs),changed=sum(v['chain']!=v['set'] for v in inputs.values()))
    for m in e.MODELS:
        all_calls=[z for key,z in calls.items() if key[1]==m]
        fresh=[z for z in all_calls if not z['reused']]
        stats['calls'][m]=dict(total=len(all_calls),new=len(fresh),**{k:sum(z[k] for z in fresh) for k in ('prompt','generated','invalid')})
    arrays={a:np.array(v) for a,v in values.items()}
    for a,v in arrays.items():
        stats['means'][a]=dict(average=v[:,:,:2].mean((0,1)).tolist(),per_model=v.mean(0).tolist())
        if a=='set':
            continue
        x=arrays['set']
        keep=~np.any(x[:,:,2]+v[:,:,2],axis=1)
        left,right=x.mean(1),v.mean(1)
        stats['diffs'][a]=dict(em=contrast(left[:,0],right[:,0]),f1=contrast(left[:,1],right[:,1]),n_valid=int(keep.sum()),
                               valid=contrast(left[keep,1],right[keep,1]),per_model=[contrast(u,w) for u,w in zip(x[:,:,1].T,v[:,:,1].T)])
    if tag=='answers':
        delta=(arrays['set']-arrays['chain']).mean(1)[:,1]
        sums=np.zeros(1)
        for v in delta[abs(delta)>1e-10]:
            sums=np.concatenate((sums+v,sums-v))
        stats['flips']=[int((abs(sums)>=abs(delta.sum())-1e-10).sum()),len(sums)]
    return stats


def summary():
    data=archive()
    old=files()
    slates=se.align(data['plan'],data['routes'])
    stats=retrieval(data,slates,old)
    stats['stability']=stability(data['margin'],slates)
    for tag in se.PANELS:
        stats[tag]=reader_stats(tag,data[tag],slates,old)
    return stats


def render(stats):
    lines=[]
    for arm,name in NAMES.items():
        if arm in ('joint','uniform','set'):
            lines.append(r'\midrule')
        row=[name]+[pair(val) for val in stats['means'][arm][:4]]
        obs=stats['answers']['means'][arm]
        row.extend(f'{100*x:.2f}' for x in (obs['average'][0],*(v[1] for v in obs['per_model']),obs['average'][1]))
        lines.append(' & '.join(row)+r' \\')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--summary',type=Path)
    args=cli.parse_args()
    stats=summary()
    if args.summary:
        e.save(args.summary,stats)
    print(render(stats),end='')
