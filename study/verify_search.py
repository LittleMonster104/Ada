"""Score shortlists in two orders; select a joint count-and-ranking rule on training only."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import coalition_verify as cv
from coalition_verify import tree,si,d,e,read,load_file
from span_search import s,Space

TREE_PLAN='52a849d022ded7d7fe88145a735c2249dbeab1ef1e09d5d3970d757ec9f6ae69'
TREE_ROUTES='0cfb54f2aa8a787faba9b887e904865aa3831066ad2f57f1aee54ba52a65cd62'
ARMS=('set','tree','rank','count','rerank','old_size','single','reverse','verify')
DEPTH=4


def logits(x,params):
    z=(x.double().numpy()-params['mean'])/params['scale']
    return torch.from_numpy(np.column_stack([np.ones(len(z)),z.clip(-4,4)])@params['w'])


def heldout(x,sizes,folds):
    pred=torch.empty(len(sizes),3,dtype=torch.float64)
    for i in range(4):
        fit=folds!=i
        params=s.fit_size(x[fit],sizes[fit])
        pred[~fit]=logits(x[~fit],params)
    return pred


def shortlist(space,score):
    ids=torch.stack([ix[score[:,ix].argsort(dim=1,descending=True,stable=True)[:,:DEPTH]] for ix in space.ranges],1)
    values=score.gather(1,ids.flatten(1)).view_as(ids)
    d.require(torch.isfinite(values).all(),'shortlist coverage')
    return ids,values-values[:,:,:1]


def prepare(args):
    pilot=args.stage=='pilot'
    plan=read(HERE/'span_plan.json')
    paths=read(HERE/'span_routes.json')
    d.require(d.digest(plan)==TREE_PLAN and d.digest(paths)==TREE_ROUTES,'Tree inputs')
    d.require(all(h==d.sha(HERE/k) for k,h in plan['sources'].items()),'Tree sources')
    old=read(HERE/'set_plan.json')
    baseline=read(HERE/'set_routes.json')
    d.require(d.digest(old)==tree.old.PLAN and d.digest(baseline)==tree.old.ROUTES,'Set inputs')
    d.require(read(args.set_model/'fit.json')==(old['pilot'] if pilot else baseline['fit']),'Set models')
    d.require(d.sha(args.chain)==(old['chain'] if pilot else '740ff1fcf39fa282d33374e24b5e9d2e21f8b8451f1a6685ef726f0054dfdc02'),'Chain checkpoint')
    space=Space()
    keys,data=s.sm.tensors(args.features,args.tokens,pilot)
    d.require(d.sha(args.train)==d.SOURCES['mus'],'training split')
    if pilot:
        fit,v,split=s.partition(args.train)
        selected=set(v.tolist())
        gold,_,_,q=s.sm.targets(args.train,keys,space)
        gold=gold[v]
        rows=[r for i,(_,(_,r)) in enumerate(d.rows('mus',args.train)) if i in selected]
        folds,stats=tree.grouped_folds(rows,space.length[gold])
        d.require(stats==plan['groups'] and split==old['split'],'grouped calibration')
        items=[x for i,x in enumerate(si.items(args.train,True)) if i in selected]
        keys=[keys[i] for i in v]
        data=[x[v] for x in data]
        prior=s.cs.count_logits([q[i] for i in fit],[q[i][0] for i in v])
        bge=read(args.bge)
        d.require(d.digest(bge)==s.PANEL,'BGE pilot')
        ext=s.cs.advice(items,bge['raw'],bge['conditional'])
    else:
        items=list(si.items(args.dev,False))
        with args.train.open() as f:
            train=[(r['question'],sum(p['is_supporting'] for p in r['paragraphs'])) for r in map(json.loads,f)]
        prior=s.cs.count_logits(train,[x.question for _,x in items])
        ext=s.cs.dev_advice(items,args.bge)
        chain=read(HERE/'chain_routes.json')
        d.require(d.digest(chain)==tree.old.DIGESTS['routes'] and chain['advice']==d.digest([a.tolist() for a in ext]),'BGE full')
    d.require(keys==[uid for uid,_ in items],'input order')
    meta,z,m=tree.links.load(args.spans,args.stage,keys)
    question,ql=tree.span_count.load(args.question,keys,meta['fit'])
    d.require(meta==(plan['pilot'] if pilot else paths['encoder']) and question==(plan if pilot else paths)['question'],'span model drift')
    base=s.compute(space,args.set_model,args.chain,data,ext,prior)
    extra=tree.signals(space,base,z,m,tree.directed(args.set_model,data),data[2])
    d.require(plan['selected']=='both','count inputs')
    oldx=base['size_features']
    newx=torch.cat((extra['features'],ql[:,1:]-ql[:,:1]),1)
    score=tree.energy(base,extra,plan['choice']['weights'])
    ids,values=shortlist(space,score)
    a=logits(oldx,old['params'])
    b=logits(newx,plan['params'])
    sets=s.choose(s.top(s.energy(base,old['choice']['weights']),space),a.argmax(1))
    if pilot:
        d.require(s.metrics(space,s.choose(ids[:,:,0],b.argmax(1)),gold)==plan['calibration']['tree'],'pilot parity')
        a=heldout(oldx,space.length[gold],folds)
        b=heldout(newx,space.length[gold],folds)
        d.require(int((b.argmax(1)==space.length[gold]).sum())==plan['oof_correct']['both'],'group parity')
    else:
        for i,rec in enumerate(paths['rows']):
            d.require(rec['uid']==keys[i] and all(list(space.sets[int(j)])==rec['sets'][arm] for arm,j in
                      [('set',sets[i]),('tree',ids[i,b[i].argmax(),0]),('rank',ids[i,a[i].argmax(),0])]),'baseline parity')
    with args.out.open('xb') as f:
        np.savez(f,ids=ids.numpy(),values=values.numpy(),a=a.numpy(),b=b.numpy(),sets=sets.numpy())
    result=dict(stage=args.stage,keys=d.digest(keys),code=d.sha(__file__),sha=d.sha(args.out))
    e.save(args.out.with_suffix('.json'),result)
    print('shortlist',args.stage,result,flush=True)


@torch.inference_mode()
def verify(args):
    pilot=args.stage=='pilot'
    fit=read(args.weights/'fit.json')
    encoder=read(args.encoder/'fit.json')
    d.require(fit['stage']==args.stage and fit['code']==d.sha(cv.__file__) and fit['weights']==d.sha(args.weights/'verifier.safetensors'),'verifier provenance')
    d.require(encoder['weights']==fit['encoder']==d.sha(args.encoder/'encoder.safetensors') and encoder['n']==fit['n'],'encoder provenance')
    keys=[uid for uid,_ in si.items(args.source,pilot)]
    data=si.load(args.inputs,pilot,keys)
    if pilot:
        _,v,_=s.partition(args.source)
        keys=[keys[i] for i in v]
        data={k:data[k][v] for k in ('ids','sep')}
    meta=read(args.pool.with_suffix('.json'))
    d.require(meta==dict(stage=args.stage,keys=d.digest(keys),code=d.sha(__file__),sha=d.sha(args.pool)),'pool drift')
    net=cv.Verifier(args.model,args.encoder)
    net.load_state_dict(load_file(args.weights/'verifier.safetensors'))
    net.eval().to(args.device)
    space=Space()
    with np.load(args.pool,allow_pickle=False) as f:
        ids=f['ids']
    sets=[space.sets[j] for j in ids.ravel()]
    rows=np.repeat(np.arange(len(ids)),3*DEPTH)
    outputs=[]
    for slates in (sets,[x[::-1] for x in sets]):
        tokens,starts=cv.pack(data['ids'],data['sep'],rows,slates)
        scores=[]
        for j in range(0,len(tokens),64):
            x,y=[torch.as_tensor(t[j:j+64],dtype=torch.long,device=args.device) for t in (tokens,starts)]
            with torch.autocast(args.device,dtype=torch.float16,enabled=args.device=='mps'):
                scores.append(net(x,y)[0].cpu().numpy())
        outputs.append(np.concatenate(scores).reshape(ids.shape))
    result=np.stack(outputs)
    d.require(np.isfinite(result).all(),'nonfinite verification')
    with args.out.open('xb') as f:
        np.save(f,result,allow_pickle=False)
    record=dict(pool=meta,train=fit,device=args.device,sha=d.sha(args.out))
    e.save(args.out.with_suffix('.json'),record)
    print('verification',args.stage,record,flush=True)


def choose(ids,values,a,b,z,weights):
    rank,mix,confidence,verify_weight=weights
    joint=values+rank*z
    j=joint.argmax(2)
    winner=ids.gather(2,j.unsqueeze(2)).squeeze(2)
    count=(1-mix)*a+mix*b+confidence*values.log_softmax(2)[:,:,0]+verify_weight*z.amax(2)
    k=count.argmax(1)
    return s.choose(winner,k),winner,k


def select(args):
    meta=read(args.scores.with_suffix('.json'))
    d.require(meta['pool']['stage']==args.stage and meta['pool']['code']==d.sha(__file__) and
              meta['pool']['sha']==d.sha(args.pool) and meta['sha']==d.sha(args.scores),'scores drift')
    space=Space()
    with np.load(args.pool,allow_pickle=False) as f:
        ids,values,a,b,sets=[torch.from_numpy(f[k]) for k in ('ids','values','a','b','sets')]
    scores=torch.from_numpy(np.load(args.scores,allow_pickle=False))
    z=scores.mean(0)
    if args.stage=='pilot':
        _,v,_=s.partition(args.train)
        keys=[uid for uid,_ in si.items(args.train,True)]
        d.require(meta['pool']['keys']==d.digest([keys[i] for i in v]),'pilot alignment')
        gold=s.sm.targets(args.train,keys,space)[0][v]
        trials=[]
        for w in product((0.,.25,.5,1.,2.,4.),(0.,.5,1.),(0.,.5,1.),(0.,.25,.5,1.,2.,4.)):
            chosen=choose(ids,values,a,b,z,w)[0]
            trials.append(dict(weights=w,metrics=s.metrics(space,chosen,gold)))
        best=max(trials,key=lambda t:(sum(t['metrics']),t['metrics'][0],-sum(t['weights'])))
        print('best',best,'OOF Tree',s.metrics(space,s.choose(ids[:,:,0],b.argmax(1)),gold))
        return dict(tree=TREE_PLAN,calibration=meta,trials=trials,choice=best)
    plan=read(args.plan)
    d.require(plan['tree']==TREE_PLAN and plan['calibration']['pool']['code']==d.sha(__file__),'decision drift')
    weights=plan['choice']['weights']
    selected,best,count=choose(ids,values,a,b,z,weights)
    pred=dict(set=sets,tree=s.choose(ids[:,:,0],b.argmax(1)),rank=s.choose(ids[:,:,0],a.argmax(1)),
              count=s.choose(ids[:,:,0],count),rerank=s.choose(best,b.argmax(1)),old_size=s.choose(best,a.argmax(1)),
              single=choose(ids,values,a,b,scores[0],weights)[0],reverse=choose(ids,values,a,b,scores[1],weights)[0],verify=selected)
    old=read(HERE/'span_routes.json')
    d.require(d.digest(old)==TREE_ROUTES and meta['pool']['keys']==d.digest([x['uid'] for x in old['rows']]),'prediction order')
    rows=[]
    for i,r in enumerate(old['rows']):
        picks={arm:list(space.sets[int(j[i])]) for arm,j in pred.items()}
        d.require(all(picks[a]==r['sets'][a] for a in ('set','tree','rank')),'original controls')
        rows.append(dict(uid=r['uid'],n=r['n'],sets=picks,shortlist=ids[i].tolist()))
    return dict(plan=d.digest(plan),meta=meta,rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='action',required=True)
    for name,fields in [('prepare','train features tokens set_model chain bge spans question out'),
                        ('verify','source inputs model encoder weights pool out'),('select','pool scores out')]:
        parser=sub.add_parser(name)
        parser.add_argument('stage',choices=('pilot','full'))
        for field in fields.split():
            parser.add_argument(field,type=Path)
        if name=='prepare':
            parser.add_argument('--dev',type=Path)
        if name=='verify':
            parser.add_argument('--device',choices=('cpu','mps'),default='mps')
        if name=='select':
            parser.add_argument('--train',type=Path)
            parser.add_argument('--plan',type=Path)
    args=cli.parse_args()
    torch.set_num_threads(4)
    if args.action=='verify':
        verify(args)
    elif args.action=='prepare':
        torch.use_deterministic_algorithms(True)
        prepare(args)
    else:
        record=select(args)
        e.save(args.out,record)
        print(args.stage,d.digest(record))
