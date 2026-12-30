"""Audit the matched evidence and answer records for Tree and whole-set verification."""
import argparse
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import verify_eval as ve
from verify_eval import span,d,e,read,TREE
from chain_groups import intervals
from chain_hot_report import difference
from chain_report import pair,contrast

VERIFY={'plan':'e229f0944c4c1e321389dd23c3e59aa20a22ba2c00797861e40f0754f44184ae',
        'routes':'e19b06783d6315c53891705e90bb36e8c44efcfbce88900012e78951411b8daf',
        'support':'0328284f98808d862513a879d0c4f6dae0b6e61db05a973ea209891036f2cc79',
        'answers':'ab99fde1d12f33670b4fb0d678a1bf8727173a1e7215cccf23a1e6681e6fd8d9',
        'sample':'5c0104e91f4b555baae8ecc8a50bc35b7d10500168f23d93b18ce7e8b242b11b'}
TREE_NAMES={'set':'Set','no_path':'Set w/o path','local':'Local only','size':'Count only',
            'rank':'Tree, Set count','no_span':'No spans','title':'Title only','uniform':'Uniform graph','tree':r'\textbf{Tree}'}
VERIFY_NAMES={'set':'Set','tree':'Tree','rank':'Tree, Set count','count':'Count only','rerank':'Fixed Tree size',
              'old_size':'Fixed Set size','single':'Forward only','reverse':'Reverse only','verify':r'\textbf{Verify}'}


def archive(prefix,hashes):
    data={tag:read(HERE/f'{prefix}_{tag}.json') for tag in hashes}
    for tag,h in hashes.items():
        d.require(d.digest(data[tag])==h,prefix+' archive: '+tag)
    return data


def check_grid(p,grid):
    d.require([tuple(z['weights']) for z in p['trials']]==list(product(*grid)),'parameter grid')
    best=max(p['trials'],key=lambda z:(sum(z['metrics']),z['metrics'][0],-sum(z['weights'])))
    d.require(best==p['choice'],'parameter selection')


def check_score(sets,row):
    size=row['size']
    d.require(size in (2,3,4) and row['scores'].keys()==sets.keys(),'evidence coverage')
    shared={}
    for arm,seq in sets.items():
        em,f1=row['scores'][arm]
        hits=round(f1*(size+len(seq))/2)
        d.require(0<=hits<=min(size,len(seq)) and f1==2*hits/(size+len(seq)),'passage F1')
        d.require(em==int(len(seq)==hits==size),'passage EM')
        d.require(shared.setdefault(tuple(seq),[em,f1])==[em,f1],'different grades for same evidence')


def support(data,slates,prior,method):
    outcomes=data['support']
    d.require(outcomes['frozen']==d.digest(data['routes']),'frozen support')
    rows=outcomes['rows']
    groups=read(HERE/'chain_groups.json')
    comparisons=read(HERE/'chain_comparisons.json')
    d.require(d.digest(groups)=='ce70d5b2154c9ed0f3358bb94d91ee2d49690dc00622d87703e34f914276115d' and
              d.digest(comparisons)==span.prev.DIGESTS['comparisons'],'sensitivity records')
    for uid,y,old,group,aux in zip(slates,rows,prior['support']['rows'],groups,comparisons['rows'],strict=True):
        d.require(uid==y['uid']==old['uid']==group['uid']==aux['uid'] and y['size']==old['size'],'row order')
        check_score(slates[uid],y)
        for arm in (('set','no_path') if method=='tree' else ('set','tree','rank')):
            d.require(y['scores'][arm]==old['scores'][arm],'baseline grade')
    sizes=np.array([r['size'] for r in rows])
    novel=np.array([not r['repeat'] for r in comparisons['rows']])
    arrays={a:np.array([r['scores'][a] for r in rows]) for a in rows[0]['scores']}
    stats=dict(means={},counts={},hits={},changes={},diffs={},groups={})
    for a,v in arrays.items():
        stats['means'][a]=[x.mean(0).tolist() for x in (v,v[sizes==2],v[sizes==3],v[sizes==4],v[novel])]
        stats['hits'][a]=[int(v[sizes==k,0].sum()) for k in (2,3,4)]
        lengths=np.array([len(x[a]) for x in slates.values()])
        stats['counts'][a]=np.bincount(3*(sizes-2)+lengths-2,minlength=9).reshape(3,3).tolist()
        stats['changes'][a]=sum(x[a]!=x[method] for x in slates.values())
        if a!=method:
            stats['diffs'][a]=[difference(col) for col in (arrays[method]-v).T]
    for a in (('set',) if method=='tree' else ('tree','set','rank')):
        delta=arrays[method]-arrays[a]
        stats['groups'][a]=intervals(delta,[g['root_group'] for g in groups])
        for name,mask in [('two',sizes==2),('three',sizes==3),('four',sizes==4),('novel',novel)]:
            stats['diffs'][a+'-'+name]=[difference(col) for col in delta[mask].T]
    return stats


def reader(tag,trial,slates,prior,method,inputs,policy):
    d.require(trial['policy']==policy,'reader policy')
    prior_slates={r['uid']:r['sets'] for r in prior['routes']['rows']}
    old={r['uid']:r['scores'] for r in prior[tag]['rows']} if policy['prior'] else {}
    calls={}
    values={a:[] for a in policy['readers']}
    for (uid,choices),r in zip(inputs.items(),trial['rows'],strict=True):
        d.require(r['uid']==uid and r['scores'].keys()==choices.keys(),'panel coverage')
        for a,seq in choices.items():
            obs=r['scores'][a]
            d.require(obs.keys()==e.MODELS.keys() and seq==slates[uid][a],'reader input')
            values[a].append([[obs[m][k] for k in ('em','f1','invalid')] for m in e.MODELS])
            matches=[b for b in old.get(uid,{}) if prior_slates[uid][b]==seq]
            for m,z in obs.items():
                d.require(z['em'] in (0,1) and 0<=z['f1']<=1 and (not z['invalid'] or z['em']==z['f1']==0),'answer grade')
                d.require(calls.setdefault((uid,m,tuple(seq)),z)==z,'response sharing')
                d.require(z['reused']==bool(matches),'prior reuse')
                for b in matches:
                    d.require(all(z[k]==old[uid][b][m][k] for k in ('em','f1','invalid','prompt','generated')),'prior response')
    d.require({z['call'] for z in calls.values()}==set(range(len(calls))),'physical requests')
    arrays={a:np.array(v) for a,v in values.items()}
    stats=dict(calls={},means={},diffs={},n=len(inputs))
    for m in e.MODELS:
        group=[z for key,z in calls.items() if key[1]==m]
        fresh=[z for z in group if not z['reused']]
        stats['calls'][m]=dict(total=len(group),new=len(fresh),**{k:sum(z[k] for z in fresh) for k in ('prompt','generated','invalid')})
    for a,v in arrays.items():
        stats['means'][a]=dict(average=v[:,:,:2].mean((0,1)).tolist(),per_model=v.mean(0).tolist())
        if a==method:
            continue
        x=arrays[method]
        keep=~np.any(x[:,:,2]+v[:,:,2],axis=1)
        left,right=x.mean(1),v.mean(1)
        stats['diffs'][a]=dict(changed=sum(r[method]!=r[a] for r in inputs.values()),em=contrast(left[:,0],right[:,0]),
                               f1=contrast(left[:,1],right[:,1]),n_valid=int(keep.sum()),valid=contrast(left[keep,1],right[keep,1]),
                               per_model=[contrast(u,w) for u,w in zip(x[:,:,1].T,v[:,:,1].T)])
    return stats


def summarize(module,data,prior,method):
    slates=module.align(data['plan'],data['routes'])
    stats=support(data,slates,prior,method)
    for tag in ('answers','sample'):
        inputs,policy,_=module.panel(slates,tag,d.digest(data['routes']))
        stats[tag]=reader(tag,data[tag],slates,prior,method,inputs,policy)
    return stats


def tree_summary():
    data=archive('span',TREE)
    p=data['plan']
    check_grid(p,[(0.,.25,.5,1.,1.5),(0.,.25,.5,1.),(0.,.25,.5)])
    dims=dict(old=10,cross=18,question=12,both=20)
    chosen=max(dims,key=lambda a:(p['oof_correct'][a],-dims[a]))
    d.require(p['selected']==chosen and len(p['params']['mean'])==dims[chosen],'grouped count selection')
    for stage,meta,question,n in [('pilot',p['pilot'],p['question'],18615),('full',data['routes']['encoder'],data['routes']['question'],19938)]:
        d.require(meta['fit']['n']==question['n']==n and meta['fit']['stage']==question['stage']==stage,'training split')
        d.require(meta['fit']['split']==question['split']==p['pilot']['fit']['split'],'split provenance')
        d.require(meta['fit']['epochs']==2 and question['epochs']==4,'training settings')
    d.require(all(r['sets']['size']==r['sets']['no_tree'] for r in data['routes']['rows']),'duplicate control')
    prior=archive('set',{k:span.DIGESTS[k] for k in ('routes','support','answers')})
    return summarize(span,data,prior,'tree')


def paired(data,trial):
    from verify_trial import changes,ARMS
    remaining,policy=changes(data)
    d.require(trial['policy']==policy and [r['uid'] for r in trial['rows']]==list(remaining),'remaining reader inputs')
    records={r['uid']:r['scores'] for src in (data['answers'],data['sample'],trial) for r in src['rows']}
    calls={}
    priors={}
    historical=archive('set',{k:span.DIGESTS[k] for k in ('routes','changed')})
    old_sets={x['uid']:x['sets'] for x in historical['routes']['rows']}
    controls=read(HERE/'chain_controls.json')
    chain=read(HERE/'chain_routes.json')
    effect=read(HERE/'chain_effect.json')
    d.require(d.digest(effect)==span.prev.EFFECT and d.digest(controls)==span.prev.DIGESTS['controls'] and
              d.digest(chain)==span.prev.DIGESTS['routes'],'prior inputs')
    paths={x['uid']:dict(beam=sorted(x['paths']['beam']),uniform=sorted(y['paths']['uniform']))
           for x,y in zip(chain['rows'],controls['rows'],strict=True)}
    for past,sets in [(historical['changed'],old_sets),(effect,paths)]:
        for r in past['rows']:
            for a,obs in r['scores'].items():
                for m,z in obs.items():
                    priors[r['uid'],m,tuple(sets[r['uid']][a])]=z
    for uid,p in remaining.items():
        d.require(records[uid].keys()==p.keys(),'active arms')
        for a,seq in p.items():
            obs=records[uid][a]
            d.require(obs.keys()==e.MODELS.keys(),'active models')
            for m,z in obs.items():
                key=uid,m,tuple(seq)
                d.require(z['em'] in (0,1) and 0<=z['f1']<=1 and (not z['invalid'] or z['em']==z['f1']==0),'active grade')
                d.require(z['reused']==(key in priors),'paired reuse')
                if key in priors:
                    d.require(all(priors[key][k]==z[k] for k in ('em','f1','invalid','prompt','generated')),'prior response drift')
                calls[key]=z
    d.require({z['call'] for z in calls.values()}==set(range(620)),'remaining calls')
    delta=np.zeros((2417,len(e.MODELS),2))
    keep=np.ones(2417,dtype=bool)
    active=[]
    for i,r in enumerate(data['routes']['rows']):
        if r['sets']['tree']==r['sets']['verify']:
            continue
        active.append(i)
        obs=records[r['uid']]
        for j,m in enumerate(e.MODELS):
            old,new=[obs[a][m] for a in ARMS]
            delta[i,j]=[new[k]-old[k] for k in ('em','f1')]
            if old['invalid'] or new['invalid']:
                keep[i]=False
    def paired_difference(x):
        return contrast(x,np.zeros_like(x))
    mean=delta.mean(1)
    result=dict(n=len(active),em=paired_difference(mean[:,0]),f1=paired_difference(mean[:,1]),
                n_valid=int(keep.sum()),valid=paired_difference(mean[keep,1]),calls={},readers={})
    for j,m in enumerate(e.MODELS):
        fresh=[z for key,z in calls.items() if key[1]==m and not z['reused']]
        result['calls'][m]=dict(new=len(fresh),**{k:sum(z[k] for z in fresh) for k in ('prompt','generated','invalid')})
        result['readers'][m]=paired_difference(delta[:,j,1])
    return result


def verify_summary():
    data=archive('verify',VERIFY)
    plan=data['plan']
    choices=(0.,.25,.5,1.,2.,4.)
    check_grid(plan,[choices,(0.,.5,1.),(0.,.5,1.),choices])
    prior=archive('span',TREE)
    for meta,ref in [(plan['calibration'],prior['plan']['pilot']),(data['routes']['meta'],prior['routes']['encoder'])]:
        train=meta['train']
        d.require(meta['pool']['keys']==ref['keys'] and train['encoder']==ref['fit']['weights'],'verifier inputs')
        d.require(train['n']==ref['fit']['n'] and train['epochs']==2 and train['steps']==2*((train['n']+15)//16),'verifier fit')
    stats=summarize(ve,data,prior,'verify')
    trial=read(HERE/'verify_paired.json')
    d.require(d.digest(trial)=='d484bf48c6e28385e0c4d153524425989a5421c1f4441db9567216c97b891329','full contrast archive')
    stats['paired']=paired(data,trial)
    return stats


def render(stats,names):
    lines=[]
    separators=('local','no_span','tree') if names is TREE_NAMES else ('count','single','verify')
    for arm,name in names.items():
        if arm in separators:
            lines.append(r'\midrule')
        row=[name]+[pair(val) for val in stats['means'][arm][:4]]
        obs=stats['answers']['means'][arm]
        row.extend(f'{100*x:.2f}' for x in (obs['average'][0],*(v[1] for v in obs['per_model']),obs['average'][1]))
        lines.append(' & '.join(row)+r' \\')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('tree','verify'))
    cli.add_argument('--summary',type=Path)
    args=cli.parse_args()
    stats=tree_summary() if args.mode=='tree' else verify_summary()
    if args.summary:
        e.save(args.summary,stats)
    print(render(stats,TREE_NAMES if args.mode=='tree' else VERIFY_NAMES),end='')
