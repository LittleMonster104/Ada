"""Freeze two-hop retrieval over all ordered HotpotQA pairs, then verify against source annotations."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import chain_hot as hot
from chain_hot import d,e,read,hot_rows
import chain_search as cs


@torch.inference_mode()
def pairs(net,data,external,weights):
    x,a,n=data
    raw,links=external
    alpha,beta,gamma=weights
    h,local=net.start(x)
    b,m=x.shape[:2]
    mask=torch.arange(m)[None,:]>=n[:,None]
    base=alpha*raw+gamma*local[:,:,0]
    initial=net.step(h,a,torch.empty((b,0),dtype=torch.long))[0]+base
    first=initial.masked_fill(mask,-torch.inf).log_softmax(1)
    ids=torch.arange(b).repeat_interleave(m)
    roots=torch.arange(m).repeat(b)[:,None]
    after=net.step(h[ids],a[ids],roots)[0].reshape(b,m,m)
    second=after+base[:,None,:]+beta*links
    blocked=mask[:,None,:]|torch.eye(m,dtype=torch.bool)
    path=first[:,:,None]+second.masked_fill(blocked,-torch.inf).log_softmax(2)
    ordered=first.argsort(dim=1,descending=True,stable=True)
    predictions={}
    for name,width in [('greedy',1),('beam',4)]:
        heads=ordered[:,:width]
        restricted=path[torch.arange(b)[:,None],heads]
        pick=restricted.flatten(1).argmax(1)
        predictions[name]=torch.stack([heads[torch.arange(b),pick//m],pick%m],dim=1).sort(1).values
    scores=torch.logaddexp(path,path.transpose(1,2))
    best=scores.masked_fill(torch.ones(m,m,dtype=torch.bool).tril(),-torch.inf).flatten(1).argmax(1)
    predictions['chain']=torch.stack([best//m,best%m],dim=1)
    predictions['local']=(local[:,:,0]+alpha*raw).masked_fill(mask,-torch.inf).argsort(dim=1,descending=True,stable=True)[:,:2].sort(1).values
    return predictions


def freeze(args):
    plan=read(args.full_cache/'plan.json')
    d.require(d.digest(plan)=='03006c6a7facd8deb78626fdfb9a6ff38ec1c6552086390fd2391c3058d17679','benchmark drift')
    tuning=read(HERE/'chain_plan.json')
    d.require(d.digest(tuning)=='846d1e4ba1427b8b2c365546e0aee96daad6052f90ba7e8249c07c8ffae8cdb1','weights drift')
    weights=tuning['choice']['weights']
    fit=read(args.model/'fit.json')
    d.require(fit['n']==45224 and fit['model']==d.sha(args.model/'pair.safetensors') and fit['code']==d.sha(hot.__file__) and
              fit['features']==read(args.features/'train.json')['sha'],'training drift')
    net=hot.Network().eval()
    net.load_state_dict(hot.load_file(args.model/'pair.safetensors'))
    keys,data=hot.load(args.features,False)
    docs=list(hot.corpus(args.dev,False))
    d.require(keys==[uid for uid,item in docs] and len(set(keys))==7405,'source order')
    raw,cond={},{}
    for pos in range(0,len(keys),512):
        for tag,dest in [('raw',raw),('conditional',cond)]:
            cache=read(args.full_cache/f'hot-{pos:04d}-{tag}.json')
            d.require(d.digest(cache['data'])==cache['sha'] and set(cache['data'])==set(keys[pos:pos+512]),'cache drift')
            dest.update(cache['data'])
    external=[z[:,:10] if z.ndim==2 else z[:,:10,:10] for z in cs.advice(docs,raw,cond)]
    rows=[]
    for pos in range(0,len(keys),128):
        sl=slice(pos,pos+128)
        xs=[torch.from_numpy(v[sl]) for v in data]
        ex=[z[sl] for z in external]
        results=pairs(net,xs,ex,weights)
        results['standalone']=pairs(net,xs,ex,(0.,0.,0.))['chain']
        for i,uid in enumerate(keys[sl]):
            n=int(xs[2][i])
            pred={k:v[i].tolist() for k,v in results.items()}
            d.require(all(0<=a<b<n for a,b in pred.values()),'out of range')
            rows.append(dict(uid=uid,n=n,predictions=pred))
    return dict(fit=fit,code=d.sha(__file__),weights=weights,raw=d.digest(raw),conditional=d.digest(cond),
                inputs=read(args.features/'dev.json')['sha'],rows=rows)


def evaluate(args,paths):
    ref=read(args.full)
    d.require(d.digest(ref['plan'])=='03006c6a7facd8deb78626fdfb9a6ff38ec1c6552086390fd2391c3058d17679','benchmark drift')
    mus=read(HERE/'main_mus.json')
    d.require(d.digest(mus)=='ec710ef623c3ff244bc3097d359d0c292bc5e3c0f72e0611f63ff1e085671f8e','reference')
    d.require(len(ref['rows'])==9822 and all(x=={k:y[k] for k in x} for x,y in zip(ref['rows'][:2417],mus,strict=True)),'MuSiQue drift')
    rows=[]
    for (key,g),r,old in zip(hot_rows(args.dev,True),paths['rows'],ref['rows'][2417:],strict=True):
        d.require(len(g.support)==2 and old['dataset']=='hot' and old['uid']==r['uid']==d.digest('hotdev:'+key),'evaluation alignment')
        scores={a:cs.rating(v,g.support) for a,v in (r['predictions']|old['predictions']).items()}
        d.require(all(scores[a]==v for a,v in old['scores'].items()),'baseline grade')
        rows.append(dict(uid=r['uid'],scores=scores))
    for ds in ('hot','mus'):
        for a,v in ref['summary'][ds].items():
            d.require(np.array_equal(np.mean([r['scores'][a] for r in ref['rows'] if r['dataset']==ds],0),v),'summary')
    for a in rows[0]['scores']:
        print(a,np.mean([r['scores'][a] for r in rows],0)*100)
    return dict(frozen=d.digest(paths),baseline=d.digest(ref),rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('dev','features','model','full_cache','full','out'):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    paths=freeze(args)
    args.out.mkdir(mode=0o700,exist_ok=False)
    e.save(args.out/'routes.json',paths)
    print('locked',d.digest(paths),flush=True)
    scores=evaluate(args,read(args.out/'routes.json'))
    e.save(args.out/'scores.json',scores)
    print('scores',d.digest(scores),'baseline',scores['baseline'])
