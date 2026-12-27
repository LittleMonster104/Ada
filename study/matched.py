"""Model-free matched reader, ranking and larger-pool analysis."""
import sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from panel import sha,digest,require
from analyze import contrast
import reader9 as b,experiment as e,validation as v,pools
from robustness import read,pp,line,ci,wlt


def larger():
    rep=read('pools');require(rep['code']==sha(HERE/'pools.py') and rep['plan']==sha(HERE/'pool_plan.md'),'pool protocol')
    ref=read('results')['rows'];out={};table=[];seal={}
    for n,count in zip(pools.SIZES,(3,15,105,945)):
        byname=rep['results'][str(n)];seal[str(n)]={};ids=pools.restricted(n)
        for name,tag in [('hot','H'),('mus','M')]:
            d=byname[name];seal[str(n)][name]={k:x for k,x in d.items() if k!='eval'}
            old=[x for x in ref if x['dataset']==name];require(d['ids']==[x['uid'] for x in old],'misaligned pool')
            fit=np.array(d['fit']);u=np.array(d['eval'])/12
            require(fit.shape==(96,count) and u.shape==(128,count) and 0<=u.min()<=u.max()<=1,'pool shape')
            z=out[f'{tag}{n}']={};scores={}
            for mode,ix in [('locked',ids),('full',list(range(count)))]:
                t=fit[:,ix];a=u[:,ix];policy=d[mode];f=policy['fixed'];act=policy['adaptive']
                require(f==int(t.sum(0).argmax()) and len(act)==len(a) and min(act)>=0 and max(act)<len(ix),'policy')
                fixed=a[:,f];auto=scores[mode]=a[np.arange(len(a)),act]
                oracle=a.max(1).mean();best=a.mean(0).max()
                z[mode]=dict(oracle=float(oracle),best=float(best),headroom=float(oracle-best),informative=int(sum(np.ptp(t,axis=1)>0)),
                    fixed=float(fixed.mean()),adaptive=float(auto.mean()),diff=contrast(auto,fixed),used=len(set(act)))
                if n==4:
                    for row,q,j in zip(old,a,act):
                        ref4=row['modes']['sentence'];require(all(q[i]==ref4['recall'][f'p{i}'] for i in range(3)),'four-role drift')
                        require((f,j)==(ref4['choices']['fixed'],ref4['choices']['adaptive']),'choice drift')
            full=z['full'];lock=z['locked'];gap=z['expansion']=contrast(scores['full'],scores['locked'])
            require(full['oracle']>=lock['oracle']-1e-12 and full['best']>=lock['best']-1e-12,'not nested')
            table.append(line(tag+' / '+str(n),count,pp(lock['headroom']),pp(full['headroom']),pp(full['fixed']),pp(full['adaptive']),
                pp(full['diff']['delta']),ci(full['diff']['ci']),pp(gap['delta']),ci(gap['ci'])))
    require(digest(seal)==rep['selection'],'pool decision seal')
    return out,table


def ranking():
    rep=read('crossing');require(rep['code']==sha(HERE/'crossing.py') and not rep['fresh'],'crossing file')
    out={};table=[];seen=set()
    for mode,title in [('lexical','Lexical'),('dense','MiniLM'),('llm','LLM')]:
        if mode=='llm':
            data=read('extension')['rows']+read('replication')['rows'];panels=['hot','mus','dev']
        else:data=[x for x in read('receivers')['rows'] if x['phase']=='eval'];panels=['hot','mus']
        for name,tag in zip(panels,['H','M','M-dev']):
            rows=[x for x in rep['rows'] if x['panel']==name and x['mode']==mode];expected={}
            for j,row in enumerate(data):
                if ('dev' if j>=256 else row['dataset'])!=name:continue
                cond=row if mode=='llm' else row[mode];ch=cond['choices']
                if ch['fixed']==ch['adaptive']:continue
                if mode=='llm':
                    a,f=[row['scores']['p'+str(ch[k])] for k in ('adaptive','fixed')];same=a['call']==f['call']
                else:same=not cond['changed']
                expected[row['uid']]=same
            require(len(rows)==len(expected) and {r['uid']:r['stable'] for r in rows}==expected,'switch alignment')
            for r in rows:
                require(r['old']<=r['tight']<=r['stable'] and r['direction']<=r['radius'],'certificate failure')
                require(r['stable']==(r['slack']>0) or (r['tie'] and r['slack']==0),'crossing test')
                seen.add((mode,r['uid']))
            z=out[title+' / '+tag]=dict(n=len(rows),**{k:sum(x[k] for x in rows) for k in ('old','tight','stable','tie')})
            table.append(line(title+' / '+tag,z['n'],z['old'],z['tight'],z['stable'],z['n']-z['stable'],z['tie']))
    require(len(seen)==len(rep['rows']),'unknown rows');return out,table


def signed_counts(diff,subset):
    values=diff[subset];return [int(sum(values>1e-10)),int(sum(values< -1e-10)),int(sum(abs(values)<=1e-10))]


def paired(rows):
    z={};values={};valid=np.ones(len(rows),dtype=bool);arms=v.ARMS+('adaptive','fixed')
    for idx,key in enumerate(('small','big')):
        rec=[x[idx] for x in rows];scores={}
        for arm in arms:
            scores[arm]=[x['scores'][arm if arm in v.ARMS else 'p'+str(x['choices'][arm])] for x in rec]
            valid &= np.array([not s['invalid'] for s in scores[arm]])
        means={};arr={}
        for k in ['f1','em','recall','call']:
            arr[k]={a:np.array([v[k] for v in seq]) for a,seq in scores.items()}
            if k!='call':means[k]={a:float(s.mean()) for a,s in arr[k].items()}
        diff=arr['f1']['adaptive']-arr['f1']['fixed'];values[key]=diff
        hit=arr['recall']['adaptive']>arr['recall']['fixed'];changed=arr['call']['adaptive']!=arr['call']['fixed']
        require(not np.any((diff!=0)&~changed),'unshared answer')
        conditional=float(diff[changed].mean()) if changed.any() else None
        require(abs(diff.mean()-changed.mean()*(conditional or 0.))<1e-12,'reader factorization')
        z[key]=dict(means=means,vs={a:contrast(arr['f1']['adaptive'],arr['f1'][a]) for a in arms if a!='adaptive'},
                    changed_f1=conditional,gain_f1=signed_counts(diff,hit),inputs=int(changed.sum()),gains=int(hit.sum()))
    z['interaction']=contrast(values['big'],values['small']);z['complete']=int(valid.sum())
    z['valid']={k:float(x[valid].mean()) for k,x in values.items()}
    z['valid_interaction']=float((values['big']-values['small'])[valid].mean())
    return z


def physical_costs():
    # Each physical reader call can appear on several logical paths.
    from collections import Counter
    bill=Counter()
    for run in ('results','extension','replication','reader9'):
        raw=read(run);calls={}
        for row in raw['rows']:
            for scores in ([row['scores']] if 'scores' in row else row['answers'].values()):
                for obs in scores.values():
                    require(calls.setdefault(obs['call'],obs)==obs,'reader call collision')
        for obs in calls.values():
            bill.update(calls=1,prompt=obs['prompt'],output=obs.get('generated',obs.get('output')),invalid=obs['invalid'])
        if run=='replication':
            sender=raw['cost']['sender']
            # The validation Counter omits outcomes with zero events.
            require(sum(sender.get(k,0) for k in ('selected','abstain','invalid'))==sender['calls'],'sender accounting')
            bill.update({k:sender[k] for k in ('calls','prompt','output')});bill.update(invalid=sender.get('invalid',0))
    raw=read('sender_results');bill.update(calls=4*(256+192))
    for entry in raw['cost'].values():bill.update(prompt=entry['prompt'],output=entry['generated'],invalid=entry['invalid'])
    return dict(bill)


def readers():
    t=read('reader9');config=t['config'];require(not config['fresh'] and config['base']==list(b.BASE) and config['reader']==e.MODELS[b.MODEL],'wrong model')
    require(config['code']==sha(HERE/'reader9.py') and config['plan']==sha(HERE/'reader9_plan.md'),'reader protocol')
    groups={'H':[],'M':[],'M-dev':[]};billing={};mapping={};reverse={};i=0
    for stage,h in zip(['extension','replication'],b.BASE):
        base=read(stage);require(digest(base)==h,'base drift')
        for x in base['rows']:
            y=t['rows'][i];i+=1
            require(y['stage']==stage and all(y[k]==x[k] for k in ['uid','choices','dataset','i']),'matched readers')
            require(set(y['scores'])==set(v.ARMS),'arm count')
            for key,a in y['scores'].items():
                old=x['scores'][key];require(a['recall']==old['recall'] and 0<=a['f1']<=1 and a['em'] in (0,1),'score')
                if a['invalid']:require(a['em']==a['f1']==0,'invalid output')
                k=(stage,old['call']);n=a['call']
                require(mapping.setdefault(k,n)==n and reverse.setdefault(n,k)==k,'call mapping')
                require(billing.setdefault(n,(x['uid'],a))==(x['uid'],a),'charge')
            groups['M-dev' if stage=='replication' else {'hot':'H','mus':'M'}[x['dataset']]].append((x,y))
    require(i==len(t['rows'])==384 and set(billing)==set(range(856)) and t['cost']['calls']==856,'size')
    for k in ['invalid','prompt','output']:require(sum(x[k] for _,x in billing.values())==t['cost'][k],'tokens')
    report={};big=[];effects=[]
    for name,rows in groups.items():
        require(len(rows)==128,'panel');z=report[name]=paired(rows);u=z['big'];v3=z['small'];diff=u['vs']['fixed'];inter=z['interaction']
        big.append(line(name,*[pp(u['means']['f1'][a]) for a in ('bm25','self','broadcast','fixed','adaptive')],pp(diff['delta']),ci(diff['ci']),wlt(diff),pp(u['means']['em']['adaptive'])))
        effects.append(line(name,u['inputs'],u['gains'],*['/'.join(map(str,x['gain_f1'])) for x in (v3,u)],pp(inter['delta']),ci(inter['ci']),z['complete'],pp(z['valid']['big']),pp(z['valid_interaction'])))
    return report,big,effects


def allresults():
    a,pa=larger();b,cb=ranking();c,rb,ri=readers()
    tables={'pools':pa,'boundary':cb,'reader9':rb,'interactions':ri}
    return dict(pools=a,boundary=b,readers=c,physical=physical_costs()),{k:'\n'.join(t)+'\n' for k,t in tables.items()}

if __name__=='__main__':
    report,tables=allresults()
    for k,t in tables.items():print(k,t,sep='\n')
    if len(sys.argv)>1:
        out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
        for k,t in tables.items():
            with (out/(k+'.tex')).open('x') as f:f.write(t)
        e.save(out/'matched.json',report)
