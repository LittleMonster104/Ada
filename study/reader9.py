"""Matched 9B reader. Local cached 3B runs required. Network only for --live (loopback)."""
import argparse,json,sys,time
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import panel as d,experiment as e,validation as v,controls,senders
from panel import require,digest,sha
MODEL='qwen3.5:9b'
BASE=('d2bfad57880742a9064d0c51c7d0148e96b4fc9eb1334b4f2c5aaa1b2eb72704',
      '3858938a0dbd45aa5cd6050a6ee9af4342d8bacccb7cff4586df226965767ced')


def load(f):return json.loads(f.read_bytes())


def frozen(paths,dev,sender,extension,replication,fresh=False):
    plan,items=d.allocate(paths);require(digest(plan)==e.PLAN,'panel')
    extra,_=v.dev_panel(paths,items,dev)
    prior=load(HERE/'sender_results.json');require(digest(prior)==v.PRIOR,'prior')
    if fresh:prior=senders.collect(paths,sender,False)
    orig=v.replay_senders(plan,items,sender,prior)
    jobs=[];rows=[];base=[]
    for stage,folder,groups,views,policies in [('extension',extension,plan['eval'],items,prior['policy']),
        ('replication',replication,{'mus':list(extra)},extra,load(HERE/'sender_results.json')['policy'])]:
        cfg=load(folder/'config.json');require(cfg['stage']==stage and cfg['model']==e.MODELS[senders.MODEL],'prior model')
        require(cfg['prior']==(digest(prior) if stage=='extension' else v.PRIOR),'wrong sender run')
        for file,h in cfg['source'].items():require(sha(HERE/file)==h,'prior source')
        trace=[];selections={};records={};queue=[];links=[]
        def read(tag,payload):
            z=load(folder/f'{len(trace):04}.json');require(z['sig']==digest([tag,payload]),'prior request')
            trace.append(digest(z));return z['response']
        for name,keys in groups.items():
            for i,k in enumerate(keys):
                q=e.Search(views[k]);policy=policies[name]
                if stage=='replication':
                    ss=[]
                    for role in range(4):
                        body,opts=senders.prompt(q,role);ss.append(v.decode(read([k,role],body),opts)[0])
                    q.local=ss;rec=q.variants('sentence')
                else:rec=orig[k]
                rec['slates']['bm25']=controls.controls(q)['bm25'];records[k]=rec
                choice=selections[k]=dict(fixed=policy['fixed'],adaptive=e.decide(rec['x'],policy))
                slates={a:tuple(rec['slates'][a]) for a in v.ARMS}
                queue.extend((k,slate) for slate in sorted(set(slates.values())))
                links.append((name,i,k,choice,slates))
        # validation.py includes fitting records in the original selection seal.
        e.seal(folder,'selection',digest([selections,orig if stage=='extension' else records,queue,trace]),False)
        lookup={};before=len(jobs)
        for k,slate in queue:
            small=e.prompt(senders.MODEL,views[k],slate);big=e.prompt(MODEL,views[k],slate)
            require(small['messages']==big['messages'],'changed evidence')
            lookup[k,slate]=(len(jobs),len(trace));e.parse(senders.MODEL,read([k,slate],small));jobs.append(big)
        e.seal(folder,'predictions',digest(trace),False)
        run=load(folder/'verified.json');base.append(run)
        if not fresh:
            ref=load(HERE/(stage+'.json'));require(run==digest(ref)==BASE[len(base)-1] and ref['raw']==digest(trace),'archived reference')
            require(len(jobs)-before==ref['cost']['reader']['calls'] and len(links)==len(ref['rows']),'size drift')
        for j,(name,i,k,choice,slates) in enumerate(links):
            calls={a:lookup[k,t][0] for a,t in slates.items()}
            if not fresh:
                x=ref['rows'][j];require((name,i,digest(k),choice)==(x['dataset'],x['i'],x['uid'],x['choices']),'choice drift')
                require(all(x['scores'][a]['call']==lookup[k,t][1] for a,t in slates.items()),'call drift')
            rows.append((stage,name,i,k,choice,slates,calls))
    require(len(rows)==384 and len(jobs)<=2304 and (fresh or len(jobs)==856),'job count')
    return jobs,rows,plan,base


def run(paths,dev,sender,extension,replication,cache,live=False,fresh=False,check=False):
    start=time.monotonic();jobs,links,plan,base=frozen(paths,dev,sender,extension,replication,fresh)
    keys=[digest(p) for p in jobs];config=dict(reader=e.MODELS[MODEL],base=base,fresh=fresh,requests=digest(keys),
        selection=digest(links),code=sha(__file__),plan=sha(HERE/'reader9_plan.md'))
    if check:
        print('verified',len(links),'questions',len(jobs),'requests',config['requests']);return
    if live:e.versions();cache.mkdir(mode=0o700,exist_ok=False)
    e.seal(cache,'config',config,live);trace=[];answers=[];cost=Counter()
    for j,body in enumerate(jobs):
        file=cache/f'{j:04}.json'
        if live:
            require(time.monotonic()-start<3600,'elapsed limit')
            t=time.monotonic();reply=e.local(body);z=dict(sig=keys[j],reply=reply,seconds=time.monotonic()-t);e.save(file,z)
        else:z=load(file)
        require(z['sig']==keys[j],'changed request');trace.append(digest(z))
        reply=z['reply'];ans=e.parse(MODEL,reply);p=reply['prompt_eval_count'];g=reply['eval_count']
        cost.update(calls=1,prompt=p,output=g,invalid=int(ans is None),seconds=z['seconds'])
        answers.append((ans,p,g))
        if live and (j+1)%100==0:print(j+1,'completed',flush=True)
    if live:e.versions()
    require(len(list(cache.glob('[0-9][0-9][0-9][0-9].json')))==len(jobs),'extra replies')
    e.seal(cache,'predictions',digest(trace),live)
    gold=d.references(paths,plan['eval']);devgold=v.dev_labels(dev,{k for stage,_,_,k,*_ in links if stage=='replication'})
    rows=[]
    for stage,name,i,k,choice,slates,calls in links:
        label=(gold if stage=='extension' else devgold)[k];scores={}
        for arm,idx in calls.items():
            ans,p,g=answers[idx];em,f1=e.grade(name,ans,label.refs)
            scores[arm]=dict(call=idx,prompt=p,output=g,invalid=int(ans is None),recall=e.hit(slates[arm],label),em=em,f1=f1)
        rows.append(dict(stage=stage,dataset=name,i=i,uid=digest(k),choices=choice,scores=scores))
    if live:e.save(cache/'wall.json',time.monotonic()-start)
    result=dict(config=config,rows=rows,cost=cost,wall=load(cache/'wall.json'),raw=digest(trace))
    e.seal(cache,'verified',digest(result),live);return result

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('hot','mus','dev','sender','extension','replication','cache'):cli.add_argument(k,type=Path)
    mode=cli.add_mutually_exclusive_group();mode.add_argument('--live',action='store_true');mode.add_argument('--check',action='store_true')
    cli.add_argument('--fresh',action='store_true');cli.add_argument('--output',type=Path);a=cli.parse_args()
    result=run(dict(hot=a.hot,mus=a.mus),a.dev,a.sender,a.extension,a.replication,a.cache,a.live,a.fresh,a.check)
    if result:
        if a.output:e.save(a.output,result)
        print(digest(result),result['cost'],result['wall'])
