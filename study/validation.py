"""Frozen extensions: MuSiQue-Ans dev replication and end-to-end evaluation.
No model access unless --live. Supply source files, then a NEW private cache.
"""
from pathlib import Path
import argparse, json, time, sys
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import experiment as e, panel as d, senders as s, controls
from panel import digest, require, sha
DEV='15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'
ORDER='a5d07ebc5400801df44c8774534a097e3d1d679e0204a5b298db5ff1c0d04d94'
PRIOR='05e82bb57d5b5e647c544b9feafea9a6581895c80626b72690da591ba58dad83'
ARMS=('p0','p1','p2','self','broadcast','bm25')


def dev_panel(paths,views,dev):
    require(sha(dev)==DEV,'wrong MuSiQue dev')
    used=set((HERE/'exclude.txt').read_text().splitlines())
    for item in views.values():used.update(d.identifiers(item,()))
    for uid,(_,roots) in d.rows('mus',paths['mus']):
        if 'mus:'+uid in views:used.update(digest(['id',i]) for i in roots)
    old=used.copy();pool={};seen=set()
    with dev.open(encoding='utf-8') as handle:
        for line in handle:
            r=json.loads(line);uid=r['id']; require(uid not in seen,'duplicate');seen.add(uid)
            item=d.Item(r['question'],tuple((p['title'],p['paragraph_text']) for p in r['paragraphs']))
            if d.eligible(item,False):
                pool[uid]=(item,tuple(str(q['id']) for q in r['question_decomposition']))
    require(len(seen)==2417,'source size')
    result={};overlap={}
    for strict in (True,False):
        for uid in sorted(pool,key=lambda u:digest(['replication-r2',u])):
            item,roots=pool[uid];keys=d.identifiers(item,roots)
            titles={digest(['t',d.norm(t)]) for t,_ in item.docs}
            if (keys if strict else keys-titles) & used:continue
            result[uid]=item;overlap[uid]=bool(titles&old);used.update(keys)
            if len(result)==128:break
        if strict:require(len(result)==24,'strict count')
    require(digest(list(result))==ORDER,'sample changed')
    return result,overlap


def dev_labels(dev,keys):
    require(sha(dev)==DEV,'dev drift')
    labels={}
    with dev.open(encoding='utf-8') as handle:
        for line in handle:
            r=json.loads(line)
            if r['id'] not in keys:continue
            g=d.Gold(frozenset(i for i,p in enumerate(r['paragraphs']) if p['is_supporting']),
                     (r['answer'],*r['answer_aliases']))
            require(g.support and g.refs[0].strip(),'gold');labels[r['id']]=g
    return labels


def decode(r,options):
    require(r['model']==s.MODEL and r['done'] is True and not r['message'].get('thinking'),'model')
    require(0<r['prompt_eval_count']<8100 and 0<r['eval_count']<=12 and r['done_reason'] in ('length','stop'),'budget')
    try:idx=json.loads(r['message']['content'])
    except ValueError:idx=None
    if r['done_reason']!='stop' or type(idx) is not int or not 0<=idx<=len(options):return '', 'invalid'
    return (options[idx-1],'selected') if idx else ('','abstain')


def replay_senders(plan,views,folder,prior):
    # Use the actual source sentences, not the stored recall, to construct reader prompts.
    trace=[];records={}
    for phase,groups in plan.items():
        for name,keys in groups.items():
            for k in keys:
                ix=e.Search(views[k]);sentences=[]
                for a in range(4):
                    payload,opts=s.prompt(ix,a);item=json.loads((folder/f'{len(trace):04}.json').read_bytes())
                    require(item['sig']==digest([k,a,payload]),'sender prompt drift')
                    sentences.append(decode(item['response'],opts)[0]);trace.append(digest(item))
                ix.local=sentences;records[k]=ix.variants('sentence')
    require(len(trace)==1792 and digest(trace)==prior['raw'],'old cache drift')
    return records


def run(paths,dev,cache,live,old=None):
    start=time.monotonic();plan,views=d.allocate(paths);require(digest(plan)==e.PLAN,'plan')
    prior=json.loads((HERE/'sender_results.json').read_bytes());require(digest(prior)==PRIOR,'policy source')
    policy=prior['policy'];stage='extension' if old else 'replication'
    if old:
        groups=plan['eval'];overlap={};records=replay_senders(plan,views,old,prior)
        labels=d.references(paths,plan['fit'])
        for n,ks in plan['fit'].items():require(e.fit({k:records[k] for k in ks},labels)==policy[n],'old fit')
    else:
        views,overlap=dev_panel(paths,views,dev);groups={'mus':list(views)};records={}
    cfg=dict(stage=stage,model=e.MODELS[s.MODEL],plan=e.PLAN,prior=PRIOR,dev=DEV,order=ORDER,arms=list(ARMS),
             source={n:sha(HERE/n) for n in ('panel.py','experiment.py','senders.py','controls.py','validation.py')})
    if live:e.versions();cache.mkdir(mode=0o700,exist_ok=False)
    e.seal(cache,'config',cfg,live);trace=[];cost={}
    def call(payload,tag,kind):
        num=len(trace);path=cache/f'{num:04}.json';sig=digest([tag,payload]);bill=cost.setdefault(kind,Counter())
        if live:
            require(time.monotonic()-start<3000 and num<(1536 if old else 1280),'budget exceeded')
            t=time.monotonic();response=e.local(payload)
            item=dict(sig=sig,response=response,elapsed=time.monotonic()-t);e.save(path,item)
        else:item=json.loads(path.read_bytes());response=item['response']
        require(item['sig']==sig,'signature mismatch');trace.append(digest(item))
        bill.update(dict(calls=1,prompt=response['prompt_eval_count'],output=response['eval_count'],seconds=item['elapsed']))
        return response,num
    choices={};jobs=[]
    for name,ks in groups.items():
        for k in ks:
            ix=e.Search(views[k])
            if not old:
                proposals=[]
                for a in range(4):
                    payload,opts=s.prompt(ix,a);r,_=call(payload,[k,a],'sender')
                    sentence,status=decode(r,opts);cost['sender'][status]+=1;proposals.append(sentence)
                ix.local=proposals;records[k]=ix.variants('sentence')
            record=records[k];record['slates']['bm25']=controls.controls(ix)['bm25']
            choices[k]=dict(fixed=policy[name]['fixed'],adaptive=e.decide(record['x'],policy[name]))
            for slate in sorted({tuple(record['slates'][a]) for a in ARMS}):
                e.prompt(s.MODEL,views[k],slate);jobs.append((k,slate))
    e.seal(cache,'selection',digest([choices,records,jobs,trace]),live)
    answers={}
    for k,slate in jobs:
        payload=e.prompt(s.MODEL,views[k],slate);r,num=call(payload,[k,slate],'reader')
        answer=e.parse(s.MODEL,r);cost['reader']['invalid']+=int(answer is None)
        answers[k,slate]=(answer,num,r['prompt_eval_count'],r['eval_count'])
    if live:e.versions()
    require(len(list(cache.glob('[0-9][0-9][0-9][0-9].json')))==len(trace),'count')
    e.seal(cache,'predictions',digest(trace),live)
    gold=d.references(paths,groups) if old else dev_labels(dev,views)
    known={row['uid']:row for row in prior['rows']};rows=[]
    for name,ks in groups.items():
        for i,k in enumerate(ks):
            scores={};slates=records[k]['slates'];uid=digest(k)
            for a in ARMS:
                slate=tuple(slates[a]);ans,num,pr,gen=answers[k,slate];em,f1=e.grade(name,ans,gold[k].refs)
                scores[a]=dict(recall=e.hit(slate,gold[k]),em=em,f1=f1,call=num,invalid=int(ans is None),prompt=pr,output=gen)
                if old and a!='bm25':require(scores[a]['recall']==known[uid]['scores'][a],'recall mismatch')
            if old:require(all(known[uid][a]==v for a,v in choices[k].items()),'decision mismatch')
            rows.append(dict(uid=uid,dataset=name,i=i,choices=choices[k],scores=scores,strict=(i<24 if not old else True),prior_title=overlap.get(k,False)))
    if live:e.save(cache/'wall.json',time.monotonic()-start)
    report=dict(config=cfg,rows=rows,cost=cost,raw=digest(trace),wall=json.loads((cache/'wall.json').read_bytes()))
    e.seal(cache,'verified',digest(report),live);return report

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('hot','mus','dev','cache'):cli.add_argument(key,type=Path)
    cli.add_argument('--old',type=Path);cli.add_argument('--live',action='store_true');cli.add_argument('--output',type=Path)
    a=cli.parse_args();t=run(dict(hot=a.hot,mus=a.mus),a.dev,a.cache,a.live,a.old)
    if a.output:e.save(a.output,t)
    print(digest(t),len(t['rows']),t['cost'],t['wall'])
