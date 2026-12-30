"""Rebuild the MuSiQue Chain comparisons from anonymous outcomes without model dependencies."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from chain_controls import SOURCE,CONTROLS
from chain_eval import ARMS,READ,BASE,FROZEN,N,d,e,read
from analyze import contrast

DIGESTS={'plan':'846d1e4ba1427b8b2c365546e0aee96daad6052f90ba7e8249c07c8ffae8cdb1',
         'routes':SOURCE,'support':'884f7efe043a5f06799137b23ab2d63f4c306e20372689100f1b9eb8a5fcf260',
         'controls':'126101b909db849e8339bfb7581ec8f628c891623ecd970a8f536f6fbfbf9ea9',
         'comparisons':'aa52fe9f8d6a50a8a71626a25663ba9a746ab57b3875d0bbd5b5e0d43e4fb220',
         'answers':'64ae51953bb08eeddd917243d95466930ef6387dc672a6be00af6fdf14028de4'}
NAMES={'bge':'BGE','independent':'Independent','first':'First sender','bridge':'Bridge',
       'local':'Local head','standalone':'No BGE','fixed':'First in path','recent':'Most recent',
       'uniform':'Uniform','greedy':'Greedy','beam':'Beam, text count','chain':r'\textbf{Chain}'}


def files():
    inputs={}
    for name,expected in DIGESTS.items():
        rec=read(HERE/('chain_'+name+'.json'))
        d.require(d.digest(rec)==expected,'archive drift: '+name)
        inputs[name]=rec
    return inputs


def check_scores(paths,scores,n,size,k):
    same={}
    for a,v in paths.items():
        d.require(len(set(v))==len(v) and 2<=len(v)<=4 and 0<=min(v)<=max(v)<n,'invalid path')
        d.require(a=='chain' or len(v)==k,'common count')
        em,f1=scores[a]
        hits=f1*(size+len(v))/2
        d.require(abs(hits-round(hits))<1e-10 and 0<=round(hits)<=min(size,len(v)),'passage F1')
        d.require(em==int(size==len(v)==round(hits)),'passage EM')
        d.require(same.setdefault(tuple(sorted(v)),scores[a])==scores[a],'identical evidence')
    if k==2:
        d.require(all(paths[a]==paths['beam'] for a in (*CONTROLS,'fixed')),'single possible sender')
    if len(paths['chain'])==k:
        d.require(paths['beam']==paths['chain'],'stopping changed path')


def support_stats(records,learned):
    plan,base,s,c,t=(records[k] for k in ('plan','routes','support','controls','comparisons'))
    d.require(base['plan']==d.digest(plan) and s['frozen']==c['original']==SOURCE and t['frozen']==d.digest(c),'control drift')
    d.require(d.digest(learned)=='d80f9a0470a23f62bed5511423f70aefdbd926943fef676614eda04d8c0d7dd4','reference')
    def objective(v):
        em,f1,ans=v['metrics']
        return (em+f1+.25*ans,em,f1,-sum(v['weights']),-v['stop'])
    d.require(len(plan['tuning'])==128 and plan['choice']==max(plan['tuning'],key=objective),'selection rule')
    d.require(plan['code']==d.sha(HERE/'chain_search.py') and plan['train']['code']==d.sha(HERE/'chain_model.py') and
              plan['length']==d.sha(HERE/'length_policy.py') and c['code']==d.sha(HERE/'chain_controls.py'),'source drift')
    slates={}
    results=[]
    for x,y,u,v,z in zip(base['rows'],s['rows'],c['rows'],t['rows'],learned,strict=True):
        uid=x['uid']
        d.require(uid==y['uid']==u['uid']==v['uid']==z['uid'] and x['k']==z['k'],'UID alignment')
        d.require(uid not in slates and y['scores']['bridge']==z['scores']['bridge'],'prior mismatch')
        d.require(set(x['paths'])==set(ARMS) and set(u['paths'])==set(CONTROLS),'missing arms')
        paths={a:r[:x['k']] for a,r in z['ranked'].items()}|x['paths']|u['paths']
        values=z['scores']|y['scores']|v['scores']
        d.require(set(values)==set(paths)==set(NAMES),'methods')
        check_scores(paths,values,x['n'],y['size'],x['k'])
        slates[uid]={a:sorted(p) for a,p in paths.items()}
        results.append([values[a] for a in NAMES])
    sizes=np.array([r['size'] for r in s['rows']])
    d.require(np.bincount(sizes).tolist()==[0,0,1252,760,405],'strata')
    new=np.array([not x['repeat'] for x in t['rows']])
    arrays=dict(zip(NAMES,np.moveaxis(np.array(results),1,0),strict=True))
    stats={'novel':int(new.sum()),'means':{},'diffs':{},'correct':{},'changed':{}}
    for a,y in arrays.items():
        stats['means'][a]=[g.mean(0).tolist() for g in (y,y[sizes==2],y[sizes==3],y[sizes==4],y[new])]
        stats['correct'][a]=sum(len(r[a])==int(n) for r,n in zip(slates.values(),sizes,strict=True))
        stats['changed'][a]=sum(x[a]!=x['beam'] for x in slates.values())
    def paired(x,y):
        return [contrast(u,v) for u,v in zip(x.T,y.T,strict=True)]
    for left,right in [('chain','bridge'),('chain','beam'),*(('beam',r) for r in ('fixed','recent','uniform','greedy','local','standalone','bridge'))]:
        stats['diffs'][left+'-'+right]=paired(arrays[left],arrays[right])
    stats['diffs']['novel']=paired(arrays['chain'][new],arrays['bridge'][new])
    for size in (2,3,4):
        stats['diffs']['beam-fixed-'+str(size)]=paired(arrays['beam'][sizes==size],arrays['fixed'][sizes==size])
    return stats,slates


def reader_stats(answers,slates):
    panel=read(HERE/'bridge_routes.json')
    old=read(HERE/'bridge_results.json')
    d.require(d.digest(panel)==FROZEN and d.digest(old)==BASE,'reader panel')
    rows=[r for r in panel['rows'] if r['dataset']=='mus' and r['i']<N]
    prior={r['uid']:r['scores'] for r in old['rows']}
    inputs={r['uid']:{a:slates[r['uid']][a] for a in READ} for r in rows}
    p=answers['policy']
    d.require(p['predictions']==SOURCE and p['prior']==BASE and p['inputs']==d.digest(inputs) and p['readers']==list(READ),'reader manifest')
    d.require(answers['models']==e.MODELS and answers['options']==e.OPTIONS,'reader versions')
    calls={}
    vals={a:[] for a in READ}
    for r,out in zip(rows,answers['rows'],strict=True):
        uid=r['uid']
        d.require(uid==out['uid'] and set(out['scores'])==set(READ),'reader coverage')
        for a,slate in inputs[uid].items():
            obs=out['scores'][a]
            d.require(set(obs)==set(e.MODELS),'reader models')
            vals[a].append([[obs[m][k] for k in ('em','f1','invalid')] for m in e.MODELS])
            for m,z in obs.items():
                d.require(z['em'] in (0,1) and 0<=z['f1']<=1 and (not z['invalid'] or z['em']==z['f1']==0),'invalid answer score')
                d.require(calls.setdefault((uid,m,tuple(slate)),z)==z,'different decodes for identical input')
                matches=[b for b,v in r['slates'].items() if v==slate]
                d.require(z['reused']==bool(matches),'cache reuse')
                for b in matches:
                    d.require(all(z[k]==prior[uid][b][m][k] for k in ('em','f1','invalid','prompt','generated')),'prior score')
    d.require(len(inputs)==64 and {z['call'] for z in calls.values()}==set(range(len(calls))),'physical requests')
    values={a:np.array(v) for a,v in vals.items()}
    stats={'calls':{},'means':{},'diffs':{}}
    for m in e.MODELS:
        group=[s for k,s in calls.items() if k[1]==m]
        fresh=[s for s in group if not s['reused']]
        stats['calls'][m]=dict(total=len(group),new=len(fresh),**{k:sum(s[k] for s in fresh) for k in ('prompt','generated','invalid')})
    for a,v in values.items():
        stats['means'][a]=dict(average=v[:,:,:2].mean((0,1)).tolist(),per_model=v.mean(0).tolist(),
                               changed=sum(x[a]!=x['bridge'] for x in inputs.values()),length=np.mean([len(x[a]) for x in inputs.values()]).item())
    for left,right in [('chain','bridge'),('beam','fixed'),('beam','greedy'),('chain','beam')]:
        x,y=values[left],values[right]
        ok=~np.any(x[:,:,2]+y[:,:,2],axis=1)
        l,r=x.mean(1),y.mean(1)
        stats['diffs'][left+'-'+right]=dict(em=contrast(l[:,0],r[:,0]),f1=contrast(l[:,1],r[:,1]),n_valid=int(ok.sum()),
                                           valid=contrast(l[ok,1],r[ok,1]),readers=[contrast(u,v) for u,v in zip(x[:,:,1].T,y[:,:,1].T)])
    change=values['chain'][:,:,1].mean(1)-values['bridge'][:,:,1].mean(1)
    sums=np.zeros(1)
    for value in change[abs(change)>1e-10]:
        sums=np.concatenate([sums+value,sums-value])
    stats['sign_flip']=dict(extreme=int((abs(sums)>=abs(change.sum())-1e-10).sum()),total=len(sums))
    return stats


def sender_contrast(result,answers,slates):
    policy=result['policy']
    arms=('beam','uniform')
    changes={uid:{a:row[a] for a in arms} for uid,row in slates.items() if row['beam']!=row['uniform']}
    d.require(d.digest(changes)==policy['inputs'] and d.digest(list(slates))==policy['questions'],'sender inputs')
    d.require(policy['models']==e.MODELS and policy['options']==e.OPTIONS and policy['prior']==d.digest(answers),'sender settings')
    active={r['uid']:r['scores'] for r in result['rows']}
    d.require(len(active)==len(result['rows'])==290 and list(active)==list(changes),'changed sets')
    origin={r['uid']:r['scores'] for r in answers['rows']}
    delta=np.zeros((len(slates),len(e.MODELS),2))
    invalid=np.zeros(len(slates),dtype=bool)
    inputs={}
    for i,(uid,row) in enumerate(slates.items()):
        if uid not in changes:
            continue
        for a in arms:
            for m,z in active[uid][a].items():
                d.require(z['em'] in (0,1) and 0<=z['f1']<=1 and (not z['invalid'] or z['em']==z['f1']==0),'contrast grading')
                matches=[b for b in origin.get(uid,{}) if row[b]==row[a]]
                d.require(bool(matches)==z['reused'],'reader reuse')
                for b in matches:
                    d.require(all(z[k]==origin[uid][b][m][k] for k in ('em','f1','invalid','prompt','generated')),'prior decode drift')
                inputs[uid,m,a]=z
                invalid[i]|=bool(z['invalid'])
        for j,m in enumerate(e.MODELS):
            delta[i,j]=[inputs[uid,m,'beam'][k]-inputs[uid,m,'uniform'][k] for k in ('em','f1')]
    d.require(len(inputs)==1160 and {s['call'] for s in inputs.values()}==set(range(1160)),'sender requests')
    stats={'active':len(changes),'calls':{},'n_valid':int((~invalid).sum())}
    def comparison(x):
        return contrast(x,np.zeros_like(x))
    for j,m in enumerate(e.MODELS):
        fresh=[s for k,s in inputs.items() if k[1]==m and not s['reused']]
        stats['calls'][m]=dict(new=len(fresh),**{k:sum(s[k] for s in fresh) for k in ('prompt','generated','invalid')})
        stats[m]=comparison(delta[:,j,1])
    avg=delta.mean(1)
    stats.update(em=comparison(avg[:,0]),f1=comparison(avg[:,1]),valid=comparison(avg[~invalid,1]))
    v=np.array([[[active.get(uid,row)['uniform' if uid in active else 'beam'][m][k]
                  for k in ('em','f1','invalid')] for m in e.MODELS] for uid,row in origin.items()])
    stats['panel']=dict(average=v[:,:,:2].mean((0,1)).tolist(),per_model=v.mean(0).tolist(),
                        changed=sum(slates[uid]['uniform']!=slates[uid]['bridge'] for uid in origin),
                        changed_vs_beam=sum(uid in active for uid in origin),
                        length=float(np.mean([len(slates[uid]['uniform']) for uid in origin])))
    return stats


def summary():
    records=files()
    stats,slates=support_stats(records,read(HERE/'length_results.json'))
    stats['answers']=reader_stats(records['answers'],slates)
    from chain_groups import sensitivity
    groups=read(HERE/'chain_groups.json')
    d.require(d.digest(groups)=='ce70d5b2154c9ed0f3358bb94d91ee2d49690dc00622d87703e34f914276115d','group IDs')
    stats['grouped']=sensitivity(groups,records['support']['rows'],records['comparisons']['rows'])
    trial=read(HERE/'chain_effect.json')
    d.require(d.digest(trial)=='e315c1f5085ea5ea6118ae2a227dc26946bcf78455ae85d208d3e8f751c3357a','sender trial')
    stats['sender']=sender_contrast(trial,records['answers'],slates)
    stats['answers']['means']['uniform']=stats['sender']['panel']
    return stats


def pair(v):
    return ' / '.join(f'{x*100:.2f}' for x in v)


def render(stats):
    lines=[]
    for a,name in NAMES.items():
        if a in ('local','chain'):
            lines.append(r'\midrule')
        row=[name]+[pair(v) for v in stats['means'][a][:4]]
        if a in stats['answers']['means']:
            rec=stats['answers']['means'][a]
            row.extend(f'{100*x:.2f}' for x in (rec['average'][0],*(v[1] for v in rec['per_model']),rec['average'][1]))
        else:
            row.extend(['--']*4)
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
